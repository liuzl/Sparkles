/*
 * DFlash2 Block-8 Parallel Speculative Drafter + T<=8 Target Verify/Commit Kernels
 * for Qwen/Qwen4-35B-A3B on NVIDIA GB10 (sm_121a, CUDA 13.5).
 *
 * Implements RadixArk/Qwen4-35B-A3B-Dflash2 with exact mathematical fidelity to seppia:
 *   - 5-layer Qwen3-style transformer with dynamic grouped attention_conv & mlp_conv
 *   - Context KV ring (sliding_window=2048) populated via fc(5 target HC-mean taps) -> hidden_norm -> kv_proj
 *   - Causal block-8 attention with NeoX RoPE (theta=1e7, head_dim=128)
 *   - Fused 7-row shared lm_head top-16 candidate selection (FP8_ROW & BF16)
 *   - Rank-256 bilinear candidate_selector walk (pred_codebook * h_sel . succ_codebook)
 *   - Optional --dflash2-fp8 on-GPU FP8_ROW quantization for 2x faster draft passes
 *   - Full CUDA Graph capture for the 5-layer draft pass
 *   - Read-only T<=8 target verify helpers + single-launch GDN/conv/PLE commit kernels
 */

#include "dflash2.h"
#include "qwen4_common.cuh"
#include "sidecar_format.h"

#include <cuda_fp8.h>
#include <math_constants.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <algorithm>
#include <atomic>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace qwen4 {
namespace {

static constexpr uint32_t kCtxChunkRows = 256u;
static constexpr uint32_t kTopkBlocks   = 128u;
static constexpr uint32_t kMaxSelRank   = 512u;
static constexpr uint32_t kDfShortCTAs        = 96u; /* 2.00 exact waves on 48-SM GB10 */
static constexpr uint32_t kDfShortStage2S_c1  = 12u; /* 12 Stage-2 + 4 Supplement = 16 chunks (16*16 = 256 fast merge!) */
static constexpr uint32_t kDfShortStage2S_b   = 10u; /* 10 Stage-2 + 4 Supplement = 14 chunks (14*16 = 224 fast merge!) */
static constexpr uint32_t kDfSuppChunks       = 4u;  /* 4 CTAs x 4 warps = 16 warps for <=512 dynamic supplement rows */
static constexpr uint32_t DFLASH2_MAX_LAYERS  = 8u;  /* Max drafter layers for single-launch multi-layer KV ring write */

/* ============================================================================
 * Programmatic Dependent Launch (PDL) Helpers
 * Disabled for DFlash2 kernels on SM121: ptxas 13.5 compiles `const T* __restrict__`
 * activation/state loads (vst->n_acc, stage_vals/stage_ids, cand_ids, h_sel) as
 * non-coherent LDG.E.CONSTANT (.nc), which can observe stale cache lines across
 * cudaLaunchAttributeProgrammaticStreamSerialization overlap (see sm121_primitives.cuh).
 * Keeping standard serialized launches preserves 100% deterministic parity.
 * ============================================================================ */

static __device__ __forceinline__ void df2_pdl_wait() {}

static __device__ __forceinline__ void df2_pdl_trigger() {}

template <class... Params, class... Args>
static inline void df2_pdl_launch(
    void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem_bytes,
    cudaStream_t stream, Args&&... args)
{
    kernel<<<grid, block, smem_bytes, stream>>>(std::forward<Args>(args)...);
}

/* ============================================================================
 * 128-Bit BF16 State I/O & Bit-Exact Half-Warp Reduction Helpers (c1 Lazy GDN)
 * ============================================================================ */

union Df2Bf16x2Bits {
    uint32_t       u32;
    __nv_bfloat162 b2;
};

static __device__ __forceinline__ uint4 df2_load_raw_bf16_x8(const __nv_bfloat16* ptr) {
    return __ldcs(reinterpret_cast<const uint4*>(ptr));
}

/* Non-.nc 256B L2::evict_first load safe for read-write GDN state across rounds. */
static __device__ __forceinline__ uint4 df2_load_state_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = __ldcs(reinterpret_cast<const uint4*>(ptr));
#endif
    return v;
}

static __device__ __forceinline__ void df2_store_state_evict_first_u4(void* ptr, const uint4 v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::evict_first.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol));
#else
    (void)pol;
    __stcs(reinterpret_cast<uint4*>(ptr), v);
#endif
}

static __device__ __forceinline__ uint4 df2_pack_bf16_x8(const float st[8]) {
    Df2Bf16x2Bits u0, u1, u2, u3;
    u0.b2 = __float22bfloat162_rn(make_float2(st[0], st[1]));
    u1.b2 = __float22bfloat162_rn(make_float2(st[2], st[3]));
    u2.b2 = __float22bfloat162_rn(make_float2(st[4], st[5]));
    u3.b2 = __float22bfloat162_rn(make_float2(st[6], st[7]));
    return make_uint4(u0.u32, u1.u32, u2.u32, u3.u32);
}

static __device__ __forceinline__ void df2_unpack_bf16_x8(float st[8], const uint4 raw) {
    const Df2Bf16x2Bits u0{raw.x}, u1{raw.y}, u2{raw.z}, u3{raw.w};
    const float2 f0 = __bfloat1622float2(u0.b2);
    const float2 f1 = __bfloat1622float2(u1.b2);
    const float2 f2 = __bfloat1622float2(u2.b2);
    const float2 f3 = __bfloat1622float2(u3.b2);
    st[0] = f0.x; st[1] = f0.y; st[2] = f1.x; st[3] = f1.y;
    st[4] = f2.x; st[5] = f2.y; st[6] = f3.x; st[7] = f3.y;
}

static __device__ __forceinline__ void df2_round_bf16_x8(float st[8]) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(st[0], st[1]));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(st[2], st[3]));
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(st[4], st[5]));
    const __nv_bfloat162 b3 = __float22bfloat162_rn(make_float2(st[6], st[7]));
    const float2 f0 = __bfloat1622float2(b0);
    const float2 f1 = __bfloat1622float2(b1);
    const float2 f2 = __bfloat1622float2(b2);
    const float2 f3 = __bfloat1622float2(b3);
    st[0] = f0.x; st[1] = f0.y; st[2] = f1.x; st[3] = f1.y;
    st[4] = f2.x; st[5] = f2.y; st[6] = f3.x; st[7] = f3.y;
}

static __device__ __forceinline__ void df2_store_bf16_x8(__nv_bfloat16* ptr, float st[8], bool round_regs) {
    Df2Bf16x2Bits u0, u1, u2, u3;
    u0.b2 = __float22bfloat162_rn(make_float2(st[0], st[1]));
    u1.b2 = __float22bfloat162_rn(make_float2(st[2], st[3]));
    u2.b2 = __float22bfloat162_rn(make_float2(st[4], st[5]));
    u3.b2 = __float22bfloat162_rn(make_float2(st[6], st[7]));
    __stcs(reinterpret_cast<uint4*>(ptr), make_uint4(u0.u32, u1.u32, u2.u32, u3.u32));
    if (round_regs) {
        const float2 f0 = __bfloat1622float2(u0.b2);
        const float2 f1 = __bfloat1622float2(u1.b2);
        const float2 f2 = __bfloat1622float2(u2.b2);
        const float2 f3 = __bfloat1622float2(u3.b2);
        st[0] = f0.x; st[1] = f0.y; st[2] = f1.x; st[3] = f1.y;
        st[4] = f2.x; st[5] = f2.y; st[6] = f3.x; st[7] = f3.y;
    }
}

/* Exact IEEE-754 bit-for-bit match to 32-lane warp_sum over (lane*4..lane*4+3)
 * when each of 16 half-warp lanes holds lo=(8*hlane..8*hlane+3) and hi=(8*hlane+4..8*hlane+7). */
static __device__ __forceinline__ float df2_halfwarp_sum_bitexact(float lo, float hi) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        lo += __shfl_xor_sync(0xffffffffu, lo, off, 16);
        hi += __shfl_xor_sync(0xffffffffu, hi, off, 16);
    }
    return lo + hi;
}

static __device__ __forceinline__ uint32_t df2_short_cta_k(uint32_t V) {
    /* 96 CTAs x cta_k: 288 cands @32K (0.88%), 384 @64K (0.59%), 768 @248K escalation (exact full recall!) */
    return (V <= 32768u) ? 3u : ((V <= 65536u) ? 4u : 8u);
}

static std::atomic<uint32_t> g_df2_default_shortlist_vocab{DFLASH2_DEFAULT_SHORTLIST};

/* ============================================================================
 * Lossless Leviathan Sampled DFlash2 Env Config + Domain-Separated RNG + Shaping
 * ============================================================================ */

static bool df2_cost_model_post24b_cached() {
    static std::once_flag once;
    static bool enabled = true; /* Sprint 26B: exact nsys-measured GB10 VerBusy(T) curve default ON; opt-out via =0 */
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_COST_MODEL")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_single_damp_env_cached() {
    static std::once_flag once;
    static bool enabled = true; /* Sprint 26B: eliminate double exponential damping (0.95^d * pcal^d); opt-out via =0 */
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_SINGLE_DAMP")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_sampled_chain_env_cached() {
    static std::once_flag once;
    static bool enabled = true;
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_SAMPLED_CHAIN")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_suffix_bigjump_env_cached() {
    static std::once_flag once;
    static bool enabled = true; /* Sprint 29C: T=64 suffix big-jump strictly gated on ml>=16 && cons>=48 */
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_SUFFIX_BIGJUMP")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_cal8_env_cached() {
    static std::once_flag once;
    static bool enabled = false; /* Sprint 29C: 8-bin EMA calibration opt-in (default 0 until 29E A/B) */
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_CAL8")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_cal_sqrt_env_cached() {
    static std::once_flag once;
    static bool enabled = false; /* Sprint 34A: sqrt(pcal) per-token damping opt-in via SPARKLES_DF2_CAL_SQRT=1 */
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_CAL_SQRT")) {
            enabled = (atoi(ev) != 0);
        }
    });
    return enabled;
}

static bool df2_attn_splitk_env_cached() {
    if (const char* ev = getenv("SPARKLES_DF2_ATTN_SPLITK")) {
        return atoi(ev) != 0;
    }
    return false; /* Sprint 34E Pareto lock: 1-pass TC attention wins code/struct/C1/C2; 4-split-K opt-in via =1 */
}

static bool df2_attn_fast_env_cached() {
    if (const char* ev = getenv("SPARKLES_DF2_ATTN_FAST")) {
        return atoi(ev) != 0;
    }
    return true; /* Track 35B: 8-token shared-KV + adaptive split-K single-kernel SM121 BF16-TC attention */
}

static int df2_env_int(const char* name, int def_val) {
    if (const char* ev = getenv(name)) {
        return atoi(ev);
    }
    return def_val;
}

static const DFlash2LeviathanEnvConfig& df2_leviathan_env_cached() {
    static std::once_flag once;
    static DFlash2LeviathanEnvConfig cfg{};
    std::call_once(once, []() {
        if (const char* ev = getenv("SPARKLES_DF2_LEVIATHAN_SHAPE")) {
            cfg.enabled = (atoi(ev) != 0);
        }
        if (const char* ev = getenv("SPARKLES_DF2_DRAFT_TAU")) {
            const float v = (float)atof(ev);
            if (isfinite(v) && v > 0.0f) {
                cfg.draft_tau = fminf(fmaxf(v, 0.05f), 4.0f);
            }
        }
        if (const char* ev = getenv("SPARKLES_DF2_SLOT_TAU_SLOPE")) {
            const float v = (float)atof(ev);
            if (isfinite(v)) {
                cfg.slot_tau_slope = fminf(fmaxf(v, -0.5f), 0.5f);
            }
        }
        if (const char* ev = getenv("SPARKLES_DF2_DRAFT_TOPK")) {
            const long v = strtol(ev, nullptr, 10);
            if (v > 0) {
                cfg.draft_topk = (v > (long)DFLASH2_LEVIATHAN_MAX_K) ? DFLASH2_LEVIATHAN_MAX_K : (uint32_t)v;
            }
        }
        if (const char* ev = getenv("SPARKLES_DF2_DRAFT_PRESENCE")) {
            cfg.apply_presence = (atoi(ev) != 0);
        }
    });
    return cfg;
}

static __host__ __device__ __forceinline__ bool df2_sampling_is_greedy(const SamplingRowParams& p) {
    return !(p.temperature > 0.0f) || !isfinite(p.temperature) || (p.top_k == 1u);
}

static __device__ __forceinline__ uint64_t df2_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Matches kernels_sampler.cu dev_gumbel_noise bit-for-bit */
static __device__ __forceinline__ float df2_gumbel_noise(uint64_t seed, uint64_t counter, uint32_t token_idx) {
    const uint64_t k0 = df2_splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    const uint64_t k  = df2_splitmix64(k0 ^ (uint64_t)token_idx);
    const int z = min(__clzll((long long)k), 40);
    const float m = (float)((uint32_t)(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
    const float v = m * __int_as_float((127 - 24 - z) << 23);
    const float e = (v < 0.5f) ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

/* Matches kernels_sampler.cu dev_uniform_accept_f64 bit-for-bit */
static __device__ __forceinline__ double df2_uniform_accept_f64(uint64_t seed, uint64_t counter) {
    const uint64_t k0 = df2_splitmix64(seed ^ 0xA5A5A5A55A5A5A5AULL ^ (counter * 0x94D049BB133111EBULL));
    const uint64_t k  = df2_splitmix64(k0 ^ 0xBF58476D1CE4E5B9ULL);
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

/* Domain-separated 53-bit Uniform[0, 1) for stochastic draft proposal sampling */
static __device__ __forceinline__ double df2_uniform_draft_f64(uint64_t seed, uint64_t counter, uint32_t slot) {
    const uint64_t k0 = df2_splitmix64(seed ^ 0x5A5A5A5AA5A5A5A5ULL ^ (counter * 0xBF58476D1CE4E5B9ULL));
    const uint64_t k  = df2_splitmix64(k0 ^ ((uint64_t)slot * 0x9E3779B97F4A7C15ULL) ^ 0xD1B54A32D192ED03ULL);
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

/* Domain-separated 53-bit Uniform[0, 1) for Top-20 inverse-CDF residual sampling */
static __device__ __forceinline__ double df2_uniform_residual_f64(uint64_t seed, uint64_t counter) {
    const uint64_t k0 = df2_splitmix64(seed ^ 0xC3C3C3C33C3C3C3CULL ^ (counter * 0x6A09E667F3BCC909ULL));
    const uint64_t k  = df2_splitmix64(k0 ^ 0xBB67AE8584CAA73BULL);
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

/* Thread-0 shared-memory-only per-slot shaped Top-Kd Leviathan draft sampler (STACK:0 LOCAL:0).
 * Deduplicates candidates, applies target presence_penalty (history + overlapped emissions + earlier slots),
 * shapes per-slot temperature tau_j = target_temp * clamp(draft_tau + slot * slot_tau_slope, 0.05, 4.0),
 * aligns min_p & top_p truncation, normalizes q_j exactly, and draws x_j ~ q_j deterministically. */
static __device__ __forceinline__ int32_t df2_shape_and_sample_slot_t0(
    const int32_t* __restrict__ cand_ids_slot,
    const float* __restrict__ sm_scores,
    uint32_t top_k,
    uint32_t slot,
    const DFlash2DraftSampleCfg& lcfg,
    const int32_t* __restrict__ prev_drafts,
    float* __restrict__ sm_s,
    int32_t* __restrict__ sm_id,
    double* __restrict__ sm_w,
    DFlash2DraftDist* __restrict__ out_dist,
    float* __restrict__ out_slot_p)
{
    const uint32_t lim_c = (top_k <= DFLASH2_MAX_TOPK) ? top_k : DFLASH2_MAX_TOPK;
    const bool use_pres = (lcfg.apply_presence != 0u) && isfinite(lcfg.presence_penalty) && (lcfg.presence_penalty != 0.0f);
    const uint32_t* pbits = (use_pres && lcfg.d_presence_bits != nullptr &&
                             lcfg.presence_slot < MAX_BATCH_SESSIONS && lcfg.presence_words > 0u)
                            ? (lcfg.d_presence_bits + (size_t)lcfg.presence_slot * lcfg.presence_words)
                            : nullptr;
    const uint32_t n_extra = (lcfg.extra_pres_cnt <= DFLASH2_MAX_BATCH_W) ? lcfg.extra_pres_cnt : DFLASH2_MAX_BATCH_W;

    uint32_t n_valid = 0u;
    for (uint32_t c = 0u; c < lim_c; ++c) {
        const int32_t id = cand_ids_slot[c];
        float v = sm_scores[c];
        if (id < 0 || !isfinite(v)) continue;
        bool dup = false;
        for (uint32_t j = 0u; j < n_valid; ++j) {
            if (sm_id[j] == id) { dup = true; break; }
        }
        if (dup) continue;

        if (use_pres) {
            bool seen = false;
            if (pbits != nullptr && (((uint32_t)id) >> 5) < lcfg.presence_words) {
                seen = ((pbits[((uint32_t)id) >> 5] >> (((uint32_t)id) & 31u)) & 1u) != 0u;
            }
            if (!seen) {
                for (uint32_t e = 0u; e < n_extra; ++e) {
                    if (lcfg.extra_pres_tok[e] == id) { seen = true; break; }
                }
            }
            if (!seen && prev_drafts != nullptr) {
                for (uint32_t d = 0u; d < slot; ++d) {
                    if (prev_drafts[d] == id) { seen = true; break; }
                }
            }
            if (seen) v -= lcfg.presence_penalty;
        }

        int pos = (int)n_valid;
        while (pos > 0 && (v > sm_s[pos - 1] || (v == sm_s[pos - 1] && id < sm_id[pos - 1]))) {
            sm_s[pos]  = sm_s[pos - 1];
            sm_id[pos] = sm_id[pos - 1];
            --pos;
        }
        sm_s[pos]  = v;
        sm_id[pos] = id;
        ++n_valid;
    }

    if (n_valid == 0u) {
        const int32_t fb = cand_ids_slot[0];
        if (out_dist != nullptr) {
            out_dist->k_eff       = 0u;
            out_dist->chosen_tok  = fb;
            out_dist->chosen_prob = 1.0f;
        }
        if (out_slot_p != nullptr) *out_slot_p = 0.0f;
        return fb;
    }

    uint32_t kd_cap = lcfg.draft_topk;
    if (kd_cap == 0u) {
        kd_cap = (lcfg.target_top_k > 0u) ? min(lcfg.target_top_k, 16u) : 16u;
    }
    if (kd_cap > DFLASH2_LEVIATHAN_MAX_K) kd_cap = DFLASH2_LEVIATHAN_MAX_K;
    if (kd_cap > n_valid) kd_cap = n_valid;
    if (kd_cap < 1u) kd_cap = 1u;

    float mult = lcfg.draft_tau + (float)slot * lcfg.slot_tau_slope;
    mult = fminf(fmaxf(mult, 0.05f), 4.0f);
    const float tau_j = fmaxf(lcfg.target_temp * mult, 1e-4f);
    const float best_s = sm_s[0];

    double sum_t1 = 0.0;
    for (uint32_t m = 0u; m < n_valid; ++m) {
        const float z1 = sm_s[m] - best_s;
        const float z = z1 / tau_j;
        const double w = (z >= -40.0f) ? exp((double)z) : 0.0;
        sm_w[m] = w;
        if (z1 >= -40.0f) sum_t1 += exp((double)z1);
    }
    const float z_min1 = sm_s[n_valid - 1u] - best_s;
    const double tail_t1 = (z_min1 >= -40.0f) ? (16.0 * exp((double)z_min1)) : 0.0;
    const float slot_p_t1 = (float)fmin(fmax(1.0 / fmax(sum_t1 + tail_t1, 1e-30), 0.0), 0.98);

    uint32_t k_eff = kd_cap;
    if (isfinite(lcfg.target_min_p) && lcfg.target_min_p > 0.0f && lcfg.target_min_p < 1.0f) {
        const double minp_thr = (double)lcfg.target_min_p;
        for (uint32_t m = 1u; m < k_eff; ++m) {
            if (sm_w[m] < minp_thr) {
                k_eff = m;
                break;
            }
        }
    }

    double sum_k = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) sum_k += sm_w[m];
    if (isfinite(lcfg.target_top_p) && lcfg.target_top_p > 0.0f && lcfg.target_top_p < 1.0f && sum_k > 0.0) {
        const double lim = (double)lcfg.target_top_p * sum_k;
        double acc = 0.0;
        for (uint32_t m = 0u; m < k_eff; ++m) {
            acc += sm_w[m];
            if (acc >= lim) {
                k_eff = m + 1u;
                break;
            }
        }
    }

    double sum_eff = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) sum_eff += sm_w[m];
    if (!(sum_eff > 0.0)) sum_eff = 1.0;

    uint32_t pos_cnt = 0u;
    double sum_f32 = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        const float pm = (float)(sm_w[m] / sum_eff);
        if (m == 0u || pm > 0.0f) {
            const float pv = (pm > 0.0f) ? pm : 1.0f;
            if (out_dist != nullptr) {
                out_dist->cand_id[pos_cnt]   = sm_id[m];
                out_dist->cand_prob[pos_cnt] = pv;
            }
            sm_s[pos_cnt]  = pv;
            sm_id[pos_cnt] = sm_id[m];
            sum_f32 += (double)pv;
            ++pos_cnt;
        }
    }
    k_eff = (pos_cnt > 0u) ? pos_cnt : 1u;
    if (!(sum_f32 > 0.0)) sum_f32 = 1.0;

    double q_sum_final = 0.0;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        const float pn = fmaxf((float)((double)sm_s[m] / sum_f32), 1e-30f);
        sm_s[m] = pn;
        if (out_dist != nullptr) out_dist->cand_prob[m] = pn;
        q_sum_final += (double)pn;
    }

    const double u = df2_uniform_draft_f64(lcfg.seed, lcfg.counter + (uint64_t)slot, slot);
    const double target_u = u * q_sum_final;
    double cdf = 0.0;
    uint32_t chosen_idx = k_eff - 1u;
    for (uint32_t m = 0u; m < k_eff; ++m) {
        cdf += (double)sm_s[m];
        if (target_u < cdf) {
            chosen_idx = m;
            break;
        }
    }

    const int32_t chosen = sm_id[chosen_idx];
    if (out_dist != nullptr) {
        out_dist->k_eff       = k_eff;
        out_dist->chosen_tok  = chosen;
        out_dist->chosen_prob = sm_s[chosen_idx];
    }

    if (out_slot_p != nullptr) {
        *out_slot_p = slot_p_t1;
    }
    return chosen;
}

/* ============================================================================
 * Minimal Self-Contained JSON & Safetensors Parsing Helpers
 * ============================================================================ */

static bool read_text_file(const std::string& path, std::string& out) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

static size_t skip_ws(const std::string& s, size_t p) {
    while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\r' || s[p] == '\n')) ++p;
    return p;
}

static bool find_json_key_in_range(const std::string& s, size_t start, size_t end,
                                   const char* key, size_t& val_pos) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = start;
    int depth = 0;
    bool in_str = false;
    while (p < end) {
        const char c = s[p];
        if (in_str) {
            if (c == '\\' && p + 1 < end) { p += 2; continue; }
            if (c == '"') in_str = false;
            ++p;
            continue;
        }
        if (c == '"') {
            if (depth == 1 && p + needle.size() <= end && s.compare(p, needle.size(), needle) == 0) {
                size_t q = skip_ws(s, p + needle.size());
                if (q < end && s[q] == ':') {
                    val_pos = skip_ws(s, q + 1);
                    return true;
                }
            }
            in_str = true;
            ++p;
            continue;
        }
        if (c == '{' || c == '[') ++depth;
        else if (c == '}' || c == ']') --depth;
        ++p;
    }
    return false;
}

static bool find_matching_delim(const std::string& s, size_t open_pos, size_t& close_pos) {
    if (open_pos >= s.size()) return false;
    const char open_c = s[open_pos];
    const char close_c = (open_c == '{') ? '}' : ']';
    int depth = 0;
    bool in_str = false;
    for (size_t p = open_pos; p < s.size(); ++p) {
        const char c = s[p];
        if (in_str) {
            if (c == '\\' && p + 1 < s.size()) { ++p; continue; }
            if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') { in_str = true; continue; }
        if (c == open_c) ++depth;
        else if (c == close_c) {
            --depth;
            if (depth == 0) { close_pos = p; return true; }
        }
    }
    return false;
}

static bool json_get_int(const std::string& s, size_t a, size_t b, const char* key, int64_t& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    long long v = strtoll(s.c_str() + vp, &ep, 10);
    if (ep == s.c_str() + vp) return false;
    out = (int64_t)v;
    return true;
}

static bool json_get_float(const std::string& s, size_t a, size_t b, const char* key, float& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s.compare(vp, 4, "null") == 0) return false;
    char* ep = nullptr;
    float v = strtof(s.c_str() + vp, &ep);
    if (ep == s.c_str() + vp) return false;
    out = v;
    return true;
}

static bool json_get_bool(const std::string& s, size_t a, size_t b, const char* key, bool& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp + 4 <= b && s.compare(vp, 4, "true") == 0)  { out = true;  return true; }
    if (vp + 5 <= b && s.compare(vp, 5, "false") == 0) { out = false; return true; }
    return false;
}

static bool json_get_u32_array(const std::string& s, size_t a, size_t b, const char* key,
                               std::vector<uint32_t>& out) {
    size_t vp = 0;
    if (!find_json_key_in_range(s, a, b, key, vp)) return false;
    if (vp >= b || s[vp] != '[') return false;
    size_t end_arr = 0;
    if (!find_matching_delim(s, vp, end_arr)) return false;
    out.clear();
    size_t p = vp + 1;
    while (p < end_arr) {
        p = skip_ws(s, p);
        if (p >= end_arr) break;
        if (s[p] == ',') { ++p; continue; }
        char* ep = nullptr;
        unsigned long v = strtoul(s.c_str() + p, &ep, 10);
        if (ep == s.c_str() + p) break;
        out.push_back((uint32_t)v);
        p = (size_t)(ep - s.c_str());
    }
    return !out.empty();
}

static bool parse_dflash2_config(const std::string& cfg_path, DFlash2Config& cfg) {
    std::string js;
    if (!read_text_file(cfg_path, js)) {
        fprintf(stderr, "dflash2: failed to read %s\n", cfg_path.c_str());
        return false;
    }
    const size_t n = js.size();
    int64_t iv = 0;
    float fv = 0.0f;
    bool bv = false;

    if (json_get_int(js, 0, n, "hidden_size", iv))         cfg.hidden_size = (uint32_t)iv;
    if (json_get_int(js, 0, n, "intermediate_size", iv))   cfg.intermediate_size = (uint32_t)iv;
    if (json_get_int(js, 0, n, "num_hidden_layers", iv))   cfg.num_layers = (uint32_t)iv;
    if (json_get_int(js, 0, n, "num_attention_heads", iv)) cfg.num_attention_heads = (uint32_t)iv;
    if (json_get_int(js, 0, n, "num_key_value_heads", iv)) cfg.num_kv_heads = (uint32_t)iv;
    if (json_get_int(js, 0, n, "head_dim", iv))            cfg.head_dim = (uint32_t)iv;
    if (json_get_int(js, 0, n, "vocab_size", iv))          cfg.vocab_size = (uint32_t)iv;
    if (json_get_int(js, 0, n, "sliding_window", iv))      cfg.sliding_window = (uint32_t)iv;
    if (json_get_bool(js, 0, n, "use_sliding_window", bv)) cfg.use_sliding_window = bv;
    if (json_get_bool(js, 0, n, "is_causal", bv))          cfg.is_causal = bv;
    if (json_get_float(js, 0, n, "rms_norm_eps", fv))      cfg.rms_norm_eps = fv;
    if (json_get_float(js, 0, n, "rope_theta", fv))        cfg.rope_theta = fv;
    if (json_get_int(js, 0, n, "block_size", iv))          cfg.block_size = (uint32_t)iv;

    size_t dc_pos = 0;
    if (find_json_key_in_range(js, 0, n, "dflash_config", dc_pos) && dc_pos < n && js[dc_pos] == '{') {
        size_t dc_end = 0;
        if (find_matching_delim(js, dc_pos, dc_end)) {
            if (json_get_int(js, dc_pos, dc_end + 1, "block_size", iv))          cfg.block_size = (uint32_t)iv;
            if (json_get_int(js, dc_pos, dc_end + 1, "mask_token_id", iv))       cfg.mask_token_id = (int32_t)iv;
            if (json_get_int(js, dc_pos, dc_end + 1, "conv_kernel_size", iv))    cfg.conv_kernel_size = (uint32_t)iv;
            if (json_get_int(js, dc_pos, dc_end + 1, "conv_group_size", iv))     cfg.conv_group_size = (uint32_t)iv;
            if (json_get_int(js, dc_pos, dc_end + 1, "selector_rank", iv))       cfg.selector_rank = (uint32_t)iv;
            if (json_get_int(js, dc_pos, dc_end + 1, "selector_top_k", iv))      cfg.selector_top_k = (uint32_t)iv;
            if (json_get_float(js, dc_pos, dc_end + 1, "output_multiplier", fv)) cfg.output_multiplier = fv;
            if (json_get_float(js, dc_pos, dc_end + 1, "final_logit_softcapping", fv)) cfg.final_logit_softcap = fv;
            if (json_get_bool(js, dc_pos, dc_end + 1, "shift_label", bv))        cfg.shift_label = bv;
            json_get_u32_array(js, dc_pos, dc_end + 1, "target_layer_ids", cfg.target_layer_ids);
        }
    }

    if (cfg.target_layer_ids.empty()) {
        fprintf(stderr, "dflash2: config.json missing target_layer_ids\n");
        return false;
    }
    if (cfg.block_size < 2u || cfg.block_size > DFLASH2_MAX_BLOCK) {
        fprintf(stderr, "dflash2: unsupported block_size=%u\n", cfg.block_size);
        return false;
    }
    if (cfg.head_dim != 128u || cfg.selector_rank > kMaxSelRank || cfg.selector_top_k > DFLASH2_MAX_TOPK) {
        fprintf(stderr, "dflash2: unsupported head_dim=%u / selector_rank=%u / top_k=%u\n",
                cfg.head_dim, cfg.selector_rank, cfg.selector_top_k);
        return false;
    }
    return true;
}

struct STTensorInfo {
    std::string dtype;
    std::vector<uint64_t> shape;
    uint64_t off0 = 0;
    uint64_t off1 = 0;
};

static bool parse_safetensors_header(int fd, uint64_t& data_base,
                                     std::unordered_map<std::string, STTensorInfo>& out) {
    uint64_t hdr_len = 0;
    if (pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0 || hdr_len > (64ull << 20)) return false;
    std::string hdr(hdr_len, '\0');
    if (pread(fd, &hdr[0], hdr_len, 8) != (ssize_t)hdr_len) return false;
    data_base = 8ull + hdr_len;

    size_t p = skip_ws(hdr, 0);
    if (p >= hdr.size() || hdr[p] != '{') return false;
    ++p;
    while (p < hdr.size()) {
        p = skip_ws(hdr, p);
        if (p >= hdr.size() || hdr[p] == '}') break;
        if (hdr[p] == ',') { ++p; continue; }
        if (hdr[p] != '"') return false;
        size_t k0 = p + 1;
        size_t k1 = hdr.find('"', k0);
        if (k1 == std::string::npos) return false;
        std::string key = hdr.substr(k0, k1 - k0);
        p = skip_ws(hdr, k1 + 1);
        if (p >= hdr.size() || hdr[p] != ':') return false;
        p = skip_ws(hdr, p + 1);
        if (p >= hdr.size() || hdr[p] != '{') return false;
        size_t obj_end = 0;
        if (!find_matching_delim(hdr, p, obj_end)) return false;

        if (key != "__metadata__") {
            STTensorInfo info{};
            size_t vp = 0;
            if (find_json_key_in_range(hdr, p, obj_end + 1, "dtype", vp) && hdr[vp] == '"') {
                size_t e = hdr.find('"', vp + 1);
                if (e != std::string::npos) info.dtype = hdr.substr(vp + 1, e - vp - 1);
            }
            if (find_json_key_in_range(hdr, p, obj_end + 1, "shape", vp) && hdr[vp] == '[') {
                size_t ea = 0;
                if (find_matching_delim(hdr, vp, ea)) {
                    size_t q = vp + 1;
                    while (q < ea) {
                        q = skip_ws(hdr, q);
                        if (q >= ea) break;
                        if (hdr[q] == ',') { ++q; continue; }
                        char* ep = nullptr;
                        unsigned long long v = strtoull(hdr.c_str() + q, &ep, 10);
                        if (ep == hdr.c_str() + q) break;
                        info.shape.push_back((uint64_t)v);
                        q = (size_t)(ep - hdr.c_str());
                    }
                }
            }
            if (find_json_key_in_range(hdr, p, obj_end + 1, "data_offsets", vp) && hdr[vp] == '[') {
                size_t ea = 0;
                if (find_matching_delim(hdr, vp, ea)) {
                    char* ep = nullptr;
                    info.off0 = strtoull(hdr.c_str() + vp + 1, &ep, 10);
                    while (ep && *ep && (*ep == ' ' || *ep == ',')) ++ep;
                    info.off1 = strtoull(ep, nullptr, 10);
                }
            }
            out[key] = std::move(info);
        }
        p = obj_end + 1;
    }
    return !out.empty();
}

static bool pread_exact(int fd, void* dst, size_t nbytes, uint64_t offset) {
    uint8_t* p = (uint8_t*)dst;
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = pread(fd, p + done, nbytes - done, (off_t)(offset + done));
        if (r <= 0) return false;
        done += (size_t)r;
    }
    return true;
}

/* ============================================================================
 * DFlash2 Internal Structures
 * ============================================================================ */

enum DFlash2QuantMode : uint32_t {
    DF2_QUANT_BF16  = 0u,
    DF2_QUANT_FP8   = 1u,
    DF2_QUANT_NVFP4 = 2u
};

struct DFlash2Linear {
    void*    data    = nullptr; /* BF16 [N, K], FP8 E4M3 [N, K], or NVFP4 E2M1 [N, K/2] */
    uint8_t* bscales = nullptr; /* NVFP4 row-major UE4M3 block-16 scales [N, K/16] */
    float*   scales  = nullptr; /* FP32 [N] per-row scale (FP8_ROW or NVFP4 row global scale) */
    uint32_t N       = 0;
    uint32_t K       = 0;
    uint32_t qmode   = DF2_QUANT_BF16;
};

struct DFlash2LayerWeights {
    const __nv_bfloat16* input_norm     = nullptr; /* [E] */
    const __nv_bfloat16* post_attn_norm = nullptr; /* [E] */
    const __nv_bfloat16* q_norm         = nullptr; /* [head_dim] */
    const __nv_bfloat16* k_norm         = nullptr; /* [head_dim] */
    DFlash2Linear qkv_proj{};                      /* [q_dim + 2*kv_dim, E] */
    DFlash2Linear kv_proj{};                       /* row-slice of qkv_proj: [2*kv_dim, E] */
    DFlash2Linear o_proj{};                        /* [E, q_dim] */
    DFlash2Linear gate_up_proj{};                  /* [2*inter, E] */
    DFlash2Linear down_proj{};                     /* [E, inter] */
    DFlash2Linear attn_conv_proj{};                /* [conv_proj_out, E] */
    DFlash2Linear mlp_conv_proj{};                 /* [conv_proj_out, E] */
    const __nv_bfloat16* attn_conv_base = nullptr; /* [2, taps, E] */
    const __nv_bfloat16* mlp_conv_base  = nullptr; /* [2, taps, E] */
    __nv_bfloat16* k_ring               = nullptr; /* [ring_slots, kv_dim] */
    __nv_bfloat16* v_ring               = nullptr; /* [ring_slots, kv_dim] */
};

struct DFlash2RopeArgs {
    double freq[64]; /* FP64 inv_freq for <1e-6 RoPE phase accuracy through 512K..1M+ context */
};

static DFlash2RopeArgs make_dflash2_rope_args(uint32_t head_dim, float theta) {
    DFlash2RopeArgs r{};
    const double log_theta = log((double)theta);
    const uint32_t half = head_dim >> 1;
    for (uint32_t i = 0; i < half && i < 64u; ++i) {
        r.freq[i] = exp(-2.0 * log_theta * (double)i / (double)head_dim);
    }
    return r;
}

static __device__ __forceinline__ void df2_rope_sincos(int64_t pos, double freq, float& sn, float& cs) {
    const double angle = (double)pos * freq;
    const double turns = rint(angle * 0.159154943091895335768883763372514362);
    const double rem   = fma(-turns, 6.283185307179586476925286766559005768, angle);
    __sincosf((float)rem, &sn, &cs);
}

/* ============================================================================
 * DFlash2 CUDA Kernels (Zero Warnings, Zero Local-Memory Spills)
 * ============================================================================ */

__global__ void __launch_bounds__(256)
dflash2_bf16_to_fp8_rows_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)row * K;
    uint8_t* y = dst_fp8 + (uint64_t)row * K;

    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[c])));
    }
    __shared__ float sm[8];
    const float wmax = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5] = wmax;
    __syncthreads();
    float amax = 0.0f;
    if (threadIdx.x < 8u) amax = sm[threadIdx.x];
    amax = warp_max(amax);
    if (threadIdx.x == 0u) sm[0] = amax;
    __syncthreads();
    amax = sm[0];

    const float scale = fmaxf(amax / 448.0f, 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0u) dst_scales[row] = scale;

    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        const float v = __bfloat162float(x[c]) * inv_scale;
        y[c] = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    }
}

__global__ void __launch_bounds__(256)
dflash2_dequant_fp8_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ src,
    const float* __restrict__ scales,
    uint32_t row0, uint32_t nr, uint32_t K)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)nr * K;
    if (idx >= total) return;
    const uint32_t r = (uint32_t)(idx / K);
    const float sc = scales[row0 + r];
    dst[idx] = __float2bfloat16_rn(e4m3_to_f32(src[(uint64_t)(row0 + r) * K + (idx % K)]) * sc);
}

/* On-GPU BF16 -> NVFP4 (adjacent-nibble E2M1 + row-major UE4M3 block-16 scales + per-row FP32 scale) */
__global__ void __launch_bounds__(256)
dflash2_bf16_to_nvfp4_rows_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_bscales,
    float* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const __nv_bfloat16* x = src_bf16 + (uint64_t)row * K;

    float local_max = 0.0f;
    for (uint32_t c = threadIdx.x; c < K; c += blockDim.x) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(x[c])));
    }
    __shared__ float sm[8];
    const float wmax = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) sm[threadIdx.x >> 5] = wmax;
    __syncthreads();
    float amax = (threadIdx.x < 8u) ? sm[threadIdx.x] : 0.0f;
    amax = warp_max(amax);
    if (threadIdx.x == 0u) sm[0] = amax;
    __syncthreads();
    amax = sm[0];

    const float g_row = fmaxf(amax / (6.0f * 448.0f), 1e-12f);
    if (threadIdx.x == 0u) dst_scales[row] = g_row;

    const uint32_t J = K >> 4;
    const uint4* x_u4 = (const uint4*)x;
    uint2* q_u2 = (uint2*)(dst_q + (uint64_t)row * (K >> 1));
    uint8_t* bs_row = dst_bscales + (uint64_t)row * J;

    for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
        const uint4 xa = x_u4[2u * j + 0u];
        const uint4 xb = x_u4[2u * j + 1u];
        const float v0  = bf16x2_lo_f32(xa.x), v1  = bf16x2_hi_f32(xa.x);
        const float v2  = bf16x2_lo_f32(xa.y), v3  = bf16x2_hi_f32(xa.y);
        const float v4  = bf16x2_lo_f32(xa.z), v5  = bf16x2_hi_f32(xa.z);
        const float v6  = bf16x2_lo_f32(xa.w), v7  = bf16x2_hi_f32(xa.w);
        const float v8  = bf16x2_lo_f32(xb.x), v9  = bf16x2_hi_f32(xb.x);
        const float v10 = bf16x2_lo_f32(xb.y), v11 = bf16x2_hi_f32(xb.y);
        const float v12 = bf16x2_lo_f32(xb.z), v13 = bf16x2_hi_f32(xb.z);
        const float v14 = bf16x2_lo_f32(xb.w), v15 = bf16x2_hi_f32(xb.w);

        float bmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                 fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));

        const uint8_t sc_code = dev_float_to_ue4m3_rn(bmax / (6.0f * g_row));
        bs_row[j] = sc_code;
        const float gs = g_row * e4m3_to_f32(sc_code);
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;

        const uint32_t b0 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v0  * inv, v1  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v2  * inv, v3  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v4  * inv, v5  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v6  * inv, v7  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v8  * inv, v9  * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v10 * inv, v11 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v12 * inv, v13 * inv), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint32_t)__nv_cvt_float2_to_fp4x2(make_float2(v14 * inv, v15 * inv), __NV_E2M1, cudaRoundNearest);

        const uint32_t w_lo = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const uint32_t w_hi = b4 | (b5 << 8) | (b6 << 16) | (b7 << 24);
        q_u2[j] = make_uint2(w_lo, w_hi);
    }
}

__global__ void __launch_bounds__(256)
dflash2_dequant_nvfp4_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ src_q,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ scales,
    uint32_t row0, uint32_t nr, uint32_t K)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t K2 = K >> 1;
    const uint64_t total = (uint64_t)nr * K2;
    if (idx >= total) return;
    const uint32_t r = (uint32_t)(idx / K2);
    const uint32_t c2 = (uint32_t)(idx % K2);
    const uint32_t rr = row0 + r;
    const float sc = scales[rr] * e4m3_to_f32(bscales[(uint64_t)rr * (K >> 4) + (c2 >> 3)]);
    const float2 f2 = fp4x2_to_f32x2(src_q[(uint64_t)rr * K2 + c2]);
    dst[(uint64_t)r * K + 2u * c2 + 0u] = __float2bfloat16_rn(f2.x * sc);
    dst[(uint64_t)r * K + 2u * c2 + 1u] = __float2bfloat16_rn(f2.y * sc);
}

/* ============================================================================
 * Per-Sequence 512-Token Dynamic Supplement Helpers (1-warp, zero SMEM, graph-safe)
 * ============================================================================ */

static __device__ __forceinline__ uint32_t df2_supp_pinned_count(uint32_t shortlist_vocab, uint32_t full_vocab) {
    if (shortlist_vocab == 0u || shortlist_vocab >= full_vocab) return 0u;
    const uint32_t lo = max(shortlist_vocab, DFLASH2_SPECIAL_START);
    const uint32_t hi = min(full_vocab, DFLASH2_SPECIAL_END);
    return (hi > lo) ? min(hi - lo, DFLASH2_MAX_SUPP) : 0u;
}

__global__ void __launch_bounds__(32)
dflash2_supp_reset_session_kernel(
    int32_t* __restrict__ supp_ids_all,
    uint32_t* __restrict__ supp_meta_all,
    DFlash2DeviceParams* __restrict__ params,
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t sess,
    uint32_t shortlist_vocab,
    uint32_t full_vocab)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    int32_t*  s_ids  = supp_ids_all  + (uint64_t)sess * DFLASH2_MAX_SUPP;
    uint32_t* s_meta = supp_meta_all + (uint64_t)sess * 4u;
    const bool use_short = (shortlist_vocab > 0u && shortlist_vocab < full_vocab);
    uint32_t n_pin = 0u;
    if (use_short) {
        const uint32_t lo = max(shortlist_vocab, DFLASH2_SPECIAL_START);
        const uint32_t hi = min(full_vocab, DFLASH2_SPECIAL_END);
        for (uint32_t t = lo; t < hi && n_pin < DFLASH2_MAX_SUPP; ++t) {
            s_ids[n_pin++] = (int32_t)t;
        }
    }
    const uint32_t init_v = use_short ? shortlist_vocab : full_vocab;
    s_meta[0] = n_pin;
    s_meta[1] = n_pin;
    s_meta[2] = init_v;
    s_meta[3] = 0u; /* float 0.0f miss_ewma */
    if (sess == 0u && params != nullptr) {
        params->active_vocab = init_v;
    }
    if (bparams != nullptr) {
        bparams->active_vocab = init_v;
    }
}

/* 1-warp (32-lane) cooperative token observer into per-sequence 512-token dynamic supplement. */
static __device__ __forceinline__ void df2_supp_observe_one_warp(
    int32_t tok,
    int32_t* __restrict__ s_ids,
    uint32_t* __restrict__ s_meta,
    uint32_t shortlist_vocab,
    uint32_t full_vocab,
    bool update_ewma)
{
    if (shortlist_vocab == 0u || shortlist_vocab >= full_vocab) return;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t n_pin = df2_supp_pinned_count(shortlist_vocab, full_vocab);
    uint32_t count = (lane == 0u) ? s_meta[0] : 0u;
    count = __shfl_sync(0xFFFFFFFFu, count, 0);
    if (count > DFLASH2_MAX_SUPP) count = DFLASH2_MAX_SUPP;

    bool is_oov_miss = false;
    bool is_oov_non_special = false;
    if (tok >= 0 && (uint32_t)tok >= shortlist_vocab && (uint32_t)tok < full_vocab) {
        const uint32_t ut = (uint32_t)tok;
        is_oov_non_special = !(ut >= DFLASH2_SPECIAL_START && ut < DFLASH2_SPECIAL_END);
        bool hit = false;
        for (uint32_t i = lane; i < count; i += 32u) {
            if (s_ids[i] == tok) {
                hit = true;
                break;
            }
        }
        const bool found = (__ballot_sync(0xFFFFFFFFu, hit) != 0u);
        if (!found) {
            is_oov_miss = is_oov_non_special;
            if (lane == 0u) {
                uint32_t wpos = s_meta[1];
                if (wpos < n_pin || wpos >= DFLASH2_MAX_SUPP) wpos = n_pin;
                if (wpos < DFLASH2_MAX_SUPP) {
                    s_ids[wpos] = tok;
                    uint32_t next_w = wpos + 1u;
                    if (next_w >= DFLASH2_MAX_SUPP) next_w = n_pin;
                    s_meta[1] = next_w;
                    if (count < DFLASH2_MAX_SUPP) s_meta[0] = count + 1u;
                }
            }
            __syncwarp();
        }
    }

    if (update_ewma && lane == 0u) {
        float ewma = __uint_as_float(s_meta[3]);
        uint32_t av = s_meta[2];
        if (av >= full_vocab) {
            /* Escalated: slow decay & count ANY non-special OOV token (even if cached in supplement)
             * so multilingual responses with ASCII formatting/headers never oscillate back to shortlist! */
            ewma = fmaf(0.975f, ewma, is_oov_non_special ? 0.025f : 0.0f);
            if (ewma < 0.025f) av = shortlist_vocab;
        } else {
            /* Shortlist mode: fast escalation on sustained unseen OOV misses (3+ misses in ~6 tokens -> 248K!) */
            ewma = fmaf(0.82f, ewma, is_oov_miss ? 0.18f : 0.0f);
            if (ewma > 0.28f) {
                av = full_vocab;
                ewma = fmaxf(ewma, 0.35f);
            }
        }
        s_meta[2] = av;
        s_meta[3] = __float_as_uint(ewma);
    }
    __syncwarp();
}

__global__ void __launch_bounds__(32)
dflash2_supp_observe_tokens_kernel(
    int32_t* __restrict__ supp_ids_all,
    uint32_t* __restrict__ supp_meta_all,
    const int32_t* __restrict__ tokens,
    uint32_t n_tokens,
    uint32_t sess,
    uint32_t shortlist_vocab,
    uint32_t full_vocab)
{
    if (shortlist_vocab == 0u || shortlist_vocab >= full_vocab || n_tokens == 0u) return;
    int32_t*  s_ids  = supp_ids_all  + (uint64_t)sess * DFLASH2_MAX_SUPP;
    uint32_t* s_meta = supp_meta_all + (uint64_t)sess * 4u;
    uint32_t n_non_special = 0u;
    uint32_t n_oov = 0u;
    for (uint32_t i = 0u; i < n_tokens; ++i) {
        const int32_t tok = tokens[i];
        if (tok >= 0 && (uint32_t)tok < full_vocab) {
            const uint32_t ut = (uint32_t)tok;
            const bool is_spec = (ut >= DFLASH2_SPECIAL_START && ut < DFLASH2_SPECIAL_END);
            if (!is_spec) {
                ++n_non_special;
                if (ut >= shortlist_vocab) ++n_oov;
            }
            if (ut >= shortlist_vocab) {
                df2_supp_observe_one_warp(tok, s_ids, s_meta, shortlist_vocab, full_vocab, false);
            }
        }
    }
    if (threadIdx.x == 0u && n_non_special >= 16u) {
        const float oov_frac = (float)n_oov / (float)n_non_special;
        if (oov_frac >= 0.20f) {
            s_meta[2] = full_vocab;
            s_meta[3] = __float_as_uint(fmaxf(0.28f, oov_frac));
        }
    }
}

__global__ void __launch_bounds__(32)
dflash2_set_params_from_vst_kernel(
    DFlash2DeviceParams* __restrict__ params,
    const DFlash2VerifyState* __restrict__ vst,
    int32_t mask_token_id,
    uint32_t block_size,
    int32_t* __restrict__ supp_ids0,
    uint32_t* __restrict__ supp_meta0,
    uint32_t shortlist_vocab,
    uint32_t full_vocab,
    DFlash2DraftSampleCfg* __restrict__ lev_cfg = nullptr,
    uint32_t sampled_chain_ok = 0u)
{
    const uint32_t tid = threadIdx.x;
    df2_pdl_wait();
    if (tid < block_size) {
        params->block_ids[tid] = (tid == 0u) ? vst->bonus_tok : mask_token_id;
    }
    if (tid == 0u) {
        const uint32_t n_commit = min(vst->n_acc + 1u, DFLASH2_MAX_BATCH_W);
        params->prefix_len     = (int64_t)vst->pos0 + (int64_t)n_commit;
        params->draft_count    = (int32_t)(block_size - 1u);
        const bool is_lev = (lev_cfg != nullptr && lev_cfg->active != 0u);
        params->chain_allowed  = (is_lev && sampled_chain_ok != 0u) ? 1u : 0u;
        params->chain3_allowed = 0u;
        if (is_lev) {
            lev_cfg->counter += (uint64_t)n_commit;
            lev_cfg->extra_pres_cnt = n_commit;
            for (uint32_t i = 0u; i < n_commit; ++i) {
                lev_cfg->extra_pres_tok[i] = vst->ver_argmax[i];
            }
        }
    }
    if (supp_ids0 != nullptr && supp_meta0 != nullptr &&
        shortlist_vocab > 0u && shortlist_vocab < full_vocab) {
        const uint32_t n_commit = min(vst->n_acc + 1u, DFLASH2_MAX_BATCH_W);
        for (uint32_t i = 0u; i < n_commit; ++i) {
            df2_supp_observe_one_warp(
                vst->ver_argmax[i], supp_ids0, supp_meta0, shortlist_vocab, full_vocab, true);
        }
        if (tid == 0u) params->active_vocab = supp_meta0[2];
    } else if (tid == 0u) {
        params->active_vocab = full_vocab;
    }
    df2_pdl_trigger();
}

__global__ void __launch_bounds__(128)
dflash2_neox_rope_devpos_kernel(
    __nv_bfloat16* __restrict__ k,
    uint32_t kv_heads, uint32_t head_dim,
    const DFlash2VerifyState* __restrict__ vst,
    DFlash2RopeArgs rope)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= vst->n_acc + 1u) return;
    const uint32_t kh = blockIdx.y;
    if (kh >= kv_heads) return;
    const uint32_t half = head_dim >> 1;
    const uint32_t i = threadIdx.x;
    if (i >= half) return;

    const int64_t pos = (int64_t)vst->pos0 + (int64_t)tok;
    float s, c;
    df2_rope_sincos(pos, rope.freq[i], s, c);

    __nv_bfloat16* ptr = k + ((uint64_t)tok * kv_heads + kh) * head_dim;
    const float x0 = __bfloat162float(ptr[i]);
    const float x1 = __bfloat162float(ptr[i + half]);
    ptr[i]        = __float2bfloat16_rn(x0 * c - x1 * s);
    ptr[i + half] = __float2bfloat16_rn(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256)
dflash2_store_ring_kv_devpos_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const DFlash2VerifyState* __restrict__ vst,
    uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    if (row >= vst->n_acc + 1u) return;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const int64_t slot = ((int64_t)vst->pos0 + (int64_t)row) % (int64_t)ring_slots;
    const uint64_t src = (uint64_t)row * kv_dim + col;
    const uint64_t dst = (uint64_t)slot * kv_dim + col;
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_switch_select_prep_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* __restrict__ vst,
    const DFlash2DeviceParams* __restrict__ params,
    const DFlash2SwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl)
{
    const uint32_t tid = threadIdx.x;
    uint32_t kd = params->recommended_kd;
    if (kd < sw_in->kd_min) kd = sw_in->kd_min;
    if (kd > sw_in->kd_max) kd = sw_in->kd_max;
    if (kd >= DFLASH2_MAX_BATCH_W) kd = DFLASH2_MAX_BATCH_W - 1u;
    if (tid == 0u) {
        vst->vtoks[0]    = sw_in->anchor_token;
        vst->pos0        = sw_in->pos0;
        vst->kd          = kd;
        vst->n_acc       = 0u;
        vst->bonus_tok   = 0;
        vst->rope_delta    = sw_in->rope_delta;
        vst->ignore_eos    = sw_in->ignore_eos;
        vst->spec_stop_tok = sw_in->spec_stop_tok;
        ctrl->token_id   = sw_in->anchor_token;
        ctrl->pos        = sw_in->pos0;
        ctrl->rope_delta = sw_in->rope_delta;
        cudaGraphSetConditional(cond_handle, kd);
    } else if (tid <= kd) {
        vst->vtoks[tid] = params->draft_tokens[tid - 1u];
    }
}

/* Track 37C: Zero-sync SWITCH head kernel for external drafters (e.g. DSpark-24 kd in [0..23]).
 * Reads recommended_kd & draft_tokens directly from external device buffers without any CPU sync. */
__global__ void __launch_bounds__(32)
dflash2_switch_select_prep_external_draft_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* __restrict__ vst,
    const int32_t* __restrict__ d_draft_tokens,
    const uint32_t* __restrict__ d_recommended_kd,
    const DFlash2SwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl)
{
    const uint32_t tid = threadIdx.x;
    uint32_t kd = d_recommended_kd ? *d_recommended_kd : sw_in->kd_max;
    if (kd < sw_in->kd_min) kd = sw_in->kd_min;
    if (kd > sw_in->kd_max) kd = sw_in->kd_max;
    if (kd >= DFLASH2_MAX_LINEAR_W) kd = DFLASH2_MAX_LINEAR_W - 1u;
    if (tid == 0u) {
        vst->vtoks[0]    = sw_in->anchor_token;
        vst->pos0        = sw_in->pos0;
        vst->kd          = kd;
        vst->n_acc       = 0u;
        vst->bonus_tok   = 0;
        vst->rope_delta    = sw_in->rope_delta;
        vst->ignore_eos    = sw_in->ignore_eos;
        vst->spec_stop_tok = sw_in->spec_stop_tok;
        ctrl->token_id   = sw_in->anchor_token;
        ctrl->pos        = sw_in->pos0;
        ctrl->rope_delta = sw_in->rope_delta;
        cudaGraphSetConditional(cond_handle, kd);
    } else if (tid <= kd && d_draft_tokens != nullptr) {
        vst->vtoks[tid] = d_draft_tokens[tid - 1u];
    }
}

/* Stage 3C: Zero-sync sampled B=1 DFlash2 SWITCH head kernel with kd_cap clamp, chain_triggered
 * guard, and use_draft=0 suffix-hit passthrough (eliminates dflash2_read_recommended_kd() sync!). */
__global__ void __launch_bounds__(32)
dflash2_sampled_switch_select_prep_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* __restrict__ vst,
    const DFlash2DeviceParams* __restrict__ params,
    const DFlash2SampledSwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl,
    uint32_t kd_cap)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t hard_cap = min(kd_cap, DFLASH2_MAX_BATCH_W - 1u);
    if (sw_in->use_draft != 0u && params != nullptr) {
        uint32_t kd_hi = min(sw_in->kd_max, hard_cap);
        if (params->chain_triggered == 0u && kd_hi > DFLASH2_MAX_DRAFT) {
            kd_hi = DFLASH2_MAX_DRAFT;
        }
        const uint32_t kd_lo = min(sw_in->kd_min, kd_hi);
        uint32_t kd = params->recommended_kd;
        if (kd < kd_lo) kd = kd_lo;
        if (kd > kd_hi) kd = kd_hi;
        if (tid == 0u) {
            vst->vtoks[0]      = sw_in->anchor_token;
            vst->pos0          = sw_in->pos0;
            vst->kd            = kd;
            vst->n_acc         = 0u;
            vst->bonus_tok     = 0;
            vst->rope_delta    = sw_in->rope_delta;
            vst->ignore_eos    = sw_in->ignore_eos;
            vst->spec_stop_tok = sw_in->spec_stop_tok;
            if (ctrl != nullptr) {
                ctrl->token_id   = sw_in->anchor_token;
                ctrl->pos        = sw_in->pos0;
                ctrl->rope_delta = sw_in->rope_delta;
            }
            cudaGraphSetConditional(cond_handle, kd);
        } else if (tid <= kd) {
            vst->vtoks[tid] = params->draft_tokens[tid - 1u];
        }
    } else if (tid == 0u) {
        uint32_t kd = vst->kd;
        if (kd > hard_cap) kd = hard_cap;
        vst->kd        = kd;
        vst->n_acc     = 0u;
        vst->bonus_tok = 0;
        if (ctrl != nullptr) {
            ctrl->token_id   = vst->vtoks[0];
            ctrl->pos        = vst->pos0;
            ctrl->rope_delta = vst->rope_delta;
        }
        cudaGraphSetConditional(cond_handle, kd);
    }
}

/* Stage 3C: Zero-sync sampled B=1 external-drafter (e.g. DSpark-24) SWITCH head kernel with kd_cap
 * clamp and use_draft=0 suffix-hit passthrough (eliminates dspark16_read_recommended_kd() sync!). */
__global__ void __launch_bounds__(32)
dflash2_sampled_switch_select_prep_external_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* __restrict__ vst,
    const int32_t* __restrict__ d_draft_tokens,
    const uint32_t* __restrict__ d_recommended_kd,
    const DFlash2SampledSwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl,
    uint32_t kd_cap)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t hard_cap = min(kd_cap, DFLASH2_MAX_LINEAR_W - 1u);
    if (sw_in->use_draft != 0u) {
        const uint32_t kd_hi = min(sw_in->kd_max, hard_cap);
        const uint32_t kd_lo = min(sw_in->kd_min, kd_hi);
        uint32_t kd = d_recommended_kd ? *d_recommended_kd : kd_hi;
        if (kd < kd_lo) kd = kd_lo;
        if (kd > kd_hi) kd = kd_hi;
        if (tid == 0u) {
            vst->vtoks[0]      = sw_in->anchor_token;
            vst->pos0          = sw_in->pos0;
            vst->kd            = kd;
            vst->n_acc         = 0u;
            vst->bonus_tok     = 0;
            vst->rope_delta    = sw_in->rope_delta;
            vst->ignore_eos    = sw_in->ignore_eos;
            vst->spec_stop_tok = sw_in->spec_stop_tok;
            if (ctrl != nullptr) {
                ctrl->token_id   = sw_in->anchor_token;
                ctrl->pos        = sw_in->pos0;
                ctrl->rope_delta = sw_in->rope_delta;
            }
            cudaGraphSetConditional(cond_handle, kd);
        } else if (tid <= kd && d_draft_tokens != nullptr) {
            vst->vtoks[tid] = d_draft_tokens[tid - 1u];
        }
    } else if (tid == 0u) {
        uint32_t kd = vst->kd;
        if (kd > hard_cap) kd = hard_cap;
        vst->kd        = kd;
        vst->n_acc     = 0u;
        vst->bonus_tok = 0;
        if (ctrl != nullptr) {
            ctrl->token_id   = vst->vtoks[0];
            ctrl->pos        = vst->pos0;
            ctrl->rope_delta = vst->rope_delta;
        }
        cudaGraphSetConditional(cond_handle, kd);
    }
}
#endif

/* Constant-memory calibrated GB10 cost tables (0 bytes local/stack memory in all kernels!). */
static __device__ __constant__ float kDf2BatchCostPost24B_Bf16[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.40f, 16.80f, 18.50f, 20.40f, 22.10f, 23.70f, 25.10f, 26.40f, 27.30f, 28.15f, 28.95f, 29.75f, 30.55f, 31.35f, 32.15f},
    {14.80f, 18.40f, 20.40f, 22.60f, 24.70f, 26.70f, 28.40f, 30.00f, 31.30f, 32.55f, 33.80f, 35.05f, 36.30f, 37.55f, 38.80f},
    {16.20f, 20.10f, 22.30f, 25.10f, 27.60f, 29.90f, 31.90f, 33.80f, 35.40f, 37.00f, 38.60f, 40.20f, 41.80f, 43.40f, 45.00f}
};
static __device__ __constant__ float kDf2BatchCostPost24B_Fp32[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.95f, 17.45f, 19.25f, 21.25f, 23.05f, 24.75f, 26.25f, 27.65f, 28.60f, 29.50f, 30.35f, 31.20f, 32.05f, 32.90f, 33.75f},
    {15.55f, 19.35f, 21.50f, 23.85f, 26.10f, 28.25f, 30.10f, 31.85f, 33.25f, 34.60f, 35.95f, 37.30f, 38.65f, 40.00f, 41.35f},
    {17.20f, 21.40f, 23.80f, 26.85f, 29.60f, 32.15f, 34.35f, 36.45f, 38.20f, 39.95f, 41.70f, 43.45f, 45.20f, 46.95f, 48.70f}
};
static __device__ __constant__ float kDf2BatchCostLeg_Bf16[2][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {14.50f, 19.60f, 21.80f, 24.80f, 27.60f, 30.20f, 32.60f, 34.90f, 35.80f, 36.70f, 37.55f, 38.40f, 39.25f, 40.10f, 40.95f},
    {18.00f, 23.15f, 24.81f, 29.19f, 31.90f, 34.73f, 36.55f, 38.89f, 40.20f, 41.50f, 42.80f, 44.10f, 45.40f, 46.70f, 48.00f}
};
static __device__ __constant__ float kDf2BatchCostLeg_Fp32[2][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {15.10f, 20.40f, 22.70f, 25.80f, 28.70f, 31.40f, 33.90f, 36.30f, 37.25f, 38.20f, 39.15f, 40.10f, 41.05f, 42.00f, 42.95f},
    {19.20f, 25.20f, 27.10f, 31.80f, 34.80f, 37.90f, 40.00f, 42.60f, 44.00f, 45.40f, 46.80f, 48.20f, 49.60f, 51.00f, 52.40f}
};
static constexpr float kDf2TreeCostPost24BDefaults[2][DFLASH2_MAX_TREE] = {
    /* [0]=FP32-GDN, [1]=BF16-GDN: Sprint 26B/27C exact nsys-measured GB10 VerBusy(T) curve:
     * BF16: T=1: 12.2, T=5: 19.3, T=8: 22.5, T=14: 30.7, T=16: 34.7, T=18: 38.0, T=20: 41.3, T=24: 47.9, T=28: 54.5, T=32: 61.0 ms */
    {12.65f, 15.90f, 17.75f, 18.90f, 19.95f, 21.10f, 22.20f, 23.30f,
     24.70f, 26.10f, 27.50f, 28.95f, 30.35f, 31.80f, 33.85f, 35.90f,
     37.60f, 39.30f, 41.00f, 42.70f, 44.40f, 46.10f, 47.80f, 49.50f,
     51.20f, 52.90f, 54.60f, 56.30f, 57.98f, 59.65f, 61.33f, 63.00f},
    {12.20f, 15.40f, 17.20f, 18.30f, 19.30f, 20.40f, 21.45f, 22.50f,
     23.85f, 25.20f, 26.55f, 27.95f, 29.30f, 30.70f, 32.70f, 34.70f,
     36.35f, 38.00f, 39.65f, 41.30f, 42.95f, 44.60f, 46.25f, 47.90f,
     49.55f, 51.20f, 52.85f, 54.50f, 56.12f, 57.75f, 59.38f, 61.00f}
};
static constexpr float kDf2TreeCostT64Defaults[2] = {116.00f, 112.00f};
/* Sprint 32C: Realistic expert-dispersed GB10 VerBusy(T) for v3.9.0+S32C (MOEI3GU1+MOEI3DN1+31C+S32C).
 * Anchored to nsys v3.9.0 c1 decode (T1=11.93, T4=16.40, T8=20.10) + measured INT3 MoE scaling at T12..32
 * (T12=24.80, T16=29.80, T20=35.15, T24=40.50, T32=51.00, T64=92.00 ms; avoids identical-token probe under-estimation!). */
static constexpr float kDf2TreeCostV39Defaults[2][DFLASH2_MAX_TREE] = {
    {12.38f, 14.30f, 15.65f, 16.90f, 17.85f, 18.80f, 19.75f, 20.75f,
     21.95f, 23.15f, 24.35f, 25.60f, 26.85f, 28.15f, 29.45f, 30.80f,
     32.15f, 33.55f, 34.95f, 36.35f, 37.75f, 39.15f, 40.55f, 41.95f,
     43.30f, 44.65f, 46.00f, 47.35f, 48.70f, 50.05f, 51.40f, 52.75f},
    {11.93f, 13.85f, 15.15f, 16.40f, 17.30f, 18.25f, 19.15f, 20.10f,
     21.25f, 22.45f, 23.60f, 24.80f, 26.05f, 27.30f, 28.55f, 29.80f,
     31.15f, 32.48f, 33.82f, 35.15f, 36.49f, 37.83f, 39.16f, 40.50f,
     41.81f, 43.13f, 44.44f, 45.75f, 47.06f, 48.38f, 49.69f, 51.00f}
};
static constexpr float kDf2TreeCostV39T64Defaults[2] = {95.50f, 92.00f};
static constexpr float kDf2BatchCostV39Defaults_Bf16[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.00f, 15.80f, 17.40f, 19.10f, 20.60f, 22.00f, 23.30f, 24.50f, 25.40f, 26.25f, 27.05f, 27.85f, 28.65f, 29.45f, 30.25f},
    {14.20f, 17.25f, 19.10f, 21.10f, 23.00f, 24.80f, 26.40f, 27.85f, 29.10f, 30.30f, 31.50f, 32.70f, 33.90f, 35.10f, 36.30f},
    {15.40f, 18.80f, 20.85f, 23.30f, 25.60f, 27.70f, 29.55f, 31.30f, 32.85f, 34.40f, 35.95f, 37.50f, 39.05f, 40.60f, 42.15f}
};
static constexpr float kDf2BatchCostV39Defaults_Fp32[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.50f, 16.40f, 18.10f, 19.90f, 21.50f, 23.00f, 24.40f, 25.70f, 26.65f, 27.55f, 28.40f, 29.25f, 30.10f, 30.95f, 31.80f},
    {14.90f, 18.15f, 20.15f, 22.30f, 24.35f, 26.30f, 28.05f, 29.65f, 31.00f, 32.30f, 33.60f, 34.90f, 36.20f, 37.50f, 38.80f},
    {16.35f, 20.05f, 22.30f, 25.00f, 27.55f, 29.90f, 31.95f, 33.90f, 35.60f, 37.30f, 39.00f, 40.70f, 42.40f, 44.10f, 45.80f}
};
/* Sprint 33C+33E: Post-MOEI3-T64 calibrated GB10 batched round cost VerBusy(T=B*(kd+1)) + draft + commit (ms).
 * Smooth slope across kd=0..14 (T<=64 stays on 220 GB/s INT3 MoE -> no T>32 cliff!); opt-in via
 * SPARKLES_DF2_BATCH_COST_V311=1 (default uses V39 batch cost table for optimal C2/C4/C8 balance). */
static constexpr float kDf2BatchCostV311Defaults_Bf16[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.40f, 17.30f, 19.00f, 20.80f, 22.65f, 24.45f, 26.20f, 27.90f, 29.40f, 30.85f, 32.30f, 33.75f, 35.20f, 36.65f, 38.10f},
    {14.70f, 19.00f, 21.40f, 24.10f, 26.80f, 29.45f, 32.00f, 34.50f, 37.00f, 39.50f, 42.00f, 44.50f, 47.00f, 49.50f, 52.00f},
    {16.00f, 21.10f, 24.30f, 27.90f, 31.40f, 34.80f, 38.05f, 41.25f, 44.45f, 47.65f, 50.85f, 54.05f, 57.25f, 60.45f, 63.65f}
};
static constexpr float kDf2BatchCostV311Defaults_Fp32[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.95f, 18.00f, 19.80f, 21.70f, 23.65f, 25.55f, 27.40f, 29.20f, 30.80f, 32.35f, 33.90f, 35.45f, 37.00f, 38.55f, 40.10f},
    {15.40f, 19.90f, 22.45f, 25.30f, 28.15f, 30.95f, 33.65f, 36.30f, 38.95f, 41.60f, 44.25f, 46.90f, 49.55f, 52.20f, 54.85f},
    {16.90f, 22.30f, 25.70f, 29.50f, 33.20f, 36.80f, 40.25f, 43.65f, 47.05f, 50.45f, 53.85f, 57.25f, 60.65f, 64.05f, 67.45f}
};
/* Sprint 34A: Exact GB10 measured VerBusy(T) on v3.11.0 (DENSEW4R1 + MOEI3 T<=64 + S33B/C)
 * Anchored directly to measured code tree verify:
 *   BF16: T1=10.45, T2=14.44, T4=16.99, T6=19.21, T8=20.71, T12=23.90, T16=27.70, T20=30.90, T24=33.90, T32=39.75 ms.
 * Opt-in via SPARKLES_DF2_COST_V312=1 for clean Track 34E A/B. */
static constexpr float kDf2TreeCostV312Defaults[2][DFLASH2_MAX_TREE] = {
    {10.90f, 14.90f, 16.20f, 17.50f, 18.62f, 19.74f, 20.51f, 21.28f,
     22.14f, 23.00f, 23.76f, 24.52f, 25.49f, 26.46f, 27.43f, 28.40f,
     29.22f, 30.04f, 30.86f, 31.68f, 32.45f, 33.22f, 33.99f, 34.76f,
     35.51f, 36.26f, 37.01f, 37.76f, 38.51f, 39.26f, 40.01f, 40.76f},
    {10.45f, 14.44f, 15.72f, 16.99f, 18.10f, 19.21f, 19.96f, 20.71f,
     21.55f, 22.40f, 23.15f, 23.90f, 24.85f, 25.80f, 26.75f, 27.70f,
     28.50f, 29.30f, 30.10f, 30.90f, 31.65f, 32.40f, 33.15f, 33.90f,
     34.63f, 35.36f, 36.09f, 36.82f, 37.55f, 38.28f, 39.01f, 39.75f}
};
static constexpr float kDf2TreeCostV312T64Defaults[2] = {67.00f, 63.50f};
/* Track 35B: Exact v3.12.0 + Fast-DFlash2 GB10 VerBusy(T) cost curve (T<=16 exact + T=16->18 tile cliff!).
 * Anchored to measured v3.12.0 code tree verify + Track 35B fast draft (-0.44 ms 1-step, -0.71 ms 2-step):
 *   BF16: T1=10.59, T4=16.45, T8=20.20, T12=23.55, T16=25.60 | cliff -> T17=29.60, T18=30.80, T24=37.80, T32=51.00 ms.
 * Opt-in via SPARKLES_DF2_COST_V313=1 for clean A/B validation. */
static constexpr float kDf2TreeCostV313Defaults[2][DFLASH2_MAX_TREE] = {
    {11.04f, 14.40f, 15.65f, 16.95f, 17.95f, 18.95f, 19.85f, 20.80f,
     21.80f, 22.80f, 23.55f, 24.30f, 25.00f, 25.65f, 26.10f, 26.50f,
     30.60f, 31.85f, 33.00f, 34.15f, 35.40f, 36.65f, 37.90f, 39.15f,
     40.85f, 42.55f, 44.25f, 45.95f, 47.65f, 49.35f, 51.05f, 52.75f},
    {10.59f, 13.95f, 15.20f, 16.45f, 17.45f, 18.40f, 19.30f, 20.20f,
     21.15f, 22.10f, 22.85f, 23.55f, 24.20f, 24.85f, 25.25f, 25.60f,
     29.60f, 30.80f, 31.90f, 33.00f, 34.20f, 35.40f, 36.60f, 37.80f,
     39.45f, 41.10f, 42.75f, 44.40f, 46.05f, 47.70f, 49.35f, 51.00f}
};
static constexpr float kDf2TreeCostV313T64Defaults[2] = {74.00f, 70.00f};
static constexpr float kDf2BatchCostV312Defaults_Bf16[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {12.38f, 15.18f, 16.78f, 18.48f, 19.98f, 21.38f, 22.68f, 23.88f, 24.78f, 25.63f, 26.43f, 27.23f, 28.03f, 28.83f, 29.63f},
    {13.26f, 16.31f, 18.16f, 20.16f, 22.06f, 23.86f, 25.46f, 26.91f, 28.16f, 29.36f, 30.56f, 31.76f, 32.96f, 34.16f, 35.36f},
    {14.14f, 17.54f, 19.59f, 22.04f, 24.34f, 26.44f, 28.29f, 30.04f, 31.59f, 33.14f, 34.69f, 36.24f, 37.79f, 39.34f, 40.89f}
};
static constexpr float kDf2BatchCostV312Defaults_Fp32[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {12.88f, 15.78f, 17.48f, 19.28f, 20.88f, 22.38f, 23.78f, 25.08f, 26.03f, 26.93f, 27.78f, 28.63f, 29.48f, 30.33f, 31.18f},
    {13.96f, 17.21f, 19.21f, 21.36f, 23.41f, 25.36f, 27.11f, 28.71f, 30.06f, 31.36f, 32.66f, 33.96f, 35.26f, 36.56f, 37.86f},
    {15.09f, 18.79f, 21.04f, 23.74f, 26.29f, 28.64f, 30.69f, 32.64f, 34.34f, 36.04f, 37.74f, 39.44f, 41.14f, 42.84f, 44.54f}
};
/* Track 37C: Exact GB10 MOETRL1 (2.675 bpw) + Batched Lazy GDN measured B=2..4 round cost (ms).
 * Opt-in via SPARKLES_DF2_BATCH_COST_TRELLIS=1 for clean Track 37E Staggered C4 / C4 A/B. */
static constexpr float kDf2BatchCostTrellisDefaults_Bf16[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {12.68f, 16.56f, 18.34f, 19.58f, 21.52f, 23.45f, 24.46f, 25.46f, 26.75f, 28.04f, 29.33f, 30.62f, 31.91f, 33.20f, 34.49f},
    {14.84f, 19.19f, 21.62f, 24.18f, 26.20f, 28.23f, 29.83f, 31.43f, 32.60f, 33.70f, 34.80f, 35.90f, 37.00f, 38.05f, 39.05f},
    {16.87f, 22.03f, 25.67f, 28.05f, 30.55f, 33.03f, 35.27f, 37.50f, 39.70f, 41.90f, 44.10f, 46.30f, 48.50f, 50.70f, 52.90f}
};
static constexpr float kDf2BatchCostTrellisDefaults_Fp32[3][DFLASH2_MAX_BATCH_DRAFT + 1u] = {
    {13.18f, 17.16f, 19.04f, 20.38f, 22.42f, 24.45f, 25.56f, 26.66f, 28.00f, 29.34f, 30.68f, 32.02f, 33.36f, 34.70f, 36.04f},
    {15.54f, 20.09f, 22.67f, 25.38f, 27.55f, 29.73f, 31.48f, 33.23f, 34.50f, 35.70f, 36.90f, 38.10f, 39.30f, 40.45f, 41.55f},
    {17.82f, 23.28f, 27.12f, 29.75f, 32.50f, 35.23f, 37.67f, 40.10f, 42.45f, 44.80f, 47.15f, 49.50f, 51.85f, 54.20f, 56.55f}
};
static __device__ __constant__ float kDf2Cal8MultDev[DFLASH2_CAL8_BINS] = {
    1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f
};
/* Track 40D: Confidence-squared calibration alpha for B>=2 batched kd selection:
 * sp_cal = sp * ((1 - alpha) + alpha * sp). High-conf code (sp=0.98) stays ~0.97;
 * overconfident prose (sp=0.72) damps to 0.62, trimming wasted kd=5..6 on Staggered C4! */
static __device__ __constant__ float    kDf2BatchConfAlphaDev = 0.0f;
static __device__ __constant__ uint32_t kDf2BatchB4KdCapDev   = DFLASH2_MAX_BATCH_DRAFT;
static __device__ __constant__ float kDf2TreeCostPost24B[2][DFLASH2_MAX_TREE] = {
    /* [0]=FP32-GDN, [1]=BF16-GDN: Sprint 26B/27C exact nsys-measured GB10 VerBusy(T) curve:
     * BF16: T=1: 12.2, T=5: 19.3, T=8: 22.5, T=14: 30.7, T=16: 34.7, T=18: 38.0, T=20: 41.3, T=24: 47.9, T=28: 54.5, T=32: 61.0 ms */
    {12.65f, 15.90f, 17.75f, 18.90f, 19.95f, 21.10f, 22.20f, 23.30f,
     24.70f, 26.10f, 27.50f, 28.95f, 30.35f, 31.80f, 33.85f, 35.90f,
     37.60f, 39.30f, 41.00f, 42.70f, 44.40f, 46.10f, 47.80f, 49.50f,
     51.20f, 52.90f, 54.60f, 56.30f, 57.98f, 59.65f, 61.33f, 63.00f},
    {12.20f, 15.40f, 17.20f, 18.30f, 19.30f, 20.40f, 21.45f, 22.50f,
     23.85f, 25.20f, 26.55f, 27.95f, 29.30f, 30.70f, 32.70f, 34.70f,
     36.35f, 38.00f, 39.65f, 41.30f, 42.95f, 44.60f, 46.25f, 47.90f,
     49.55f, 51.20f, 52.85f, 54.50f, 56.12f, 57.75f, 59.38f, 61.00f}
};
static __device__ __constant__ float kDf2TreeCostLeg[2][DFLASH2_MAX_TREE] = {
    {14.00f, 18.45f, 21.40f, 21.50f, 22.10f, 23.50f, 24.30f, 25.05f,
     26.40f, 27.20f, 27.90f, 28.60f, 29.25f, 29.90f, 30.55f, 31.20f,
     31.85f, 32.50f, 33.15f, 33.80f, 34.45f, 35.10f, 35.75f, 36.40f,
     37.05f, 37.70f, 38.35f, 39.00f, 39.65f, 40.30f, 40.95f, 41.60f},
    {13.55f, 17.87f, 20.82f, 20.87f, 21.40f, 22.77f, 23.55f, 24.25f,
     25.55f, 26.35f, 27.02f, 27.70f, 28.35f, 29.00f, 29.65f, 30.30f,
     30.95f, 31.60f, 32.25f, 32.90f, 33.55f, 34.20f, 34.85f, 35.50f,
     36.15f, 36.80f, 37.45f, 38.10f, 38.75f, 39.40f, 40.05f, 40.70f}
};

static __device__ __forceinline__ float df2_batch_cost_ms_dev(
    uint32_t B, uint32_t kd, bool gdn_bf16, bool post24b)
{
    if (B == 1u) {
        const uint32_t ti = (kd < DFLASH2_MAX_TREE) ? kd : (DFLASH2_MAX_TREE - 1u);
        return post24b ? kDf2TreeCostPost24B[gdn_bf16 ? 1u : 0u][ti]
                       : kDf2TreeCostLeg[gdn_bf16 ? 1u : 0u][ti];
    }
    const uint32_t idx = (kd <= DFLASH2_MAX_BATCH_DRAFT) ? kd : DFLASH2_MAX_BATCH_DRAFT;
    if (post24b) {
        const uint32_t bi = (B <= 2u) ? 0u : ((B == 3u) ? 1u : 2u);
        return gdn_bf16 ? kDf2BatchCostPost24B_Bf16[bi][idx] : kDf2BatchCostPost24B_Fp32[bi][idx];
    }
    const uint32_t bi = (B <= 2u) ? 0u : 1u;
    return gdn_bf16 ? kDf2BatchCostLeg_Bf16[bi][idx] : kDf2BatchCostLeg_Fp32[bi][idx];
}

static __device__ __forceinline__ uint32_t dflash2_batch_select_prep_common(
    DFlash2BatchVerifyState* __restrict__ bvst,
    const DFlash2BatchParams* __restrict__ bparams,
    const DFlash2BatchSwitchInput* __restrict__ sw_in,
    uint32_t cost_model,
    uint32_t kd_cap = DFLASH2_MAX_BATCH_DRAFT,
    DFlash2DraftDist* __restrict__ batch_draft_dists = nullptr)
{
    const uint32_t B      = min(sw_in->B, DFLASH2_MAX_BATCH);
    const uint32_t kd_hi  = min(min(sw_in->kd_max, kd_cap), DFLASH2_MAX_BATCH_DRAFT);
    const uint32_t kd_lo  = max(1u, min(sw_in->kd_min, kd_hi));
    const uint32_t amask  = sw_in->active_mask;
    const float    pcal   = (sw_in->prob_cal > 0.25f) ? sw_in->prob_cal : 1.0f;
    const bool     gdn_bf16 = (sw_in->gdn_state_bf16 != 0u);
    const bool     post24b  = (cost_model != 0u);

    const uint32_t eff_kd_hi_raw =
        (sw_in->use_dflash2 != 0u && bparams != nullptr && bparams->chain_triggered == 0u)
        ? min(kd_hi, DFLASH2_MAX_DRAFT) : kd_hi;
    const uint32_t eff_kd_hi = (B >= 4u) ? min(eff_kd_hi_raw, kDf2BatchB4KdCapDev) : eff_kd_hi_raw;
    const uint32_t eff_kd_lo = min(kd_lo, eff_kd_hi);
    const float    conf_alpha = (B >= 2u) ? kDf2BatchConfAlphaDev : 0.0f;

    uint32_t best_k = eff_kd_hi;
    float best_raw_acc = 0.0f;
    if (eff_kd_lo < eff_kd_hi && sw_in->use_dflash2 != 0u && bparams != nullptr) {
        float best_rate = -1.0f;
        best_k = eff_kd_lo;
        for (uint32_t k = eff_kd_lo; k <= eff_kd_hi; ++k) {
            float total_cal_acc = 0.0f;
            float total_raw_acc = 0.0f;
            float total_base    = 0.0f;
            for (uint32_t s = 0u; s < B; ++s) {
                if ((amask & (1u << s)) == 0u) continue;
                total_base += 1.0f;
                float cum_raw = 1.0f;
                float cum_cal = 1.0f;
                for (uint32_t j = 0u; j < k; ++j) {
                    const bool is_suf = (sw_in->has_suffix[s] && j < sw_in->suffix_cnt[s]);
                    const float sp = bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + j];
                    const float sp_c = (conf_alpha > 0.0f) ? (sp * ((1.0f - conf_alpha) + conf_alpha * sp)) : sp;
                    const float damp = (j < DFLASH2_MAX_DRAFT) ? 0.95f : (0.85f + 0.12f * sp);
                    const float pj = is_suf ? 0.96f : (damp * sp);
                    /* Sprint 33C + Track 40D: single_damp + confidence calibration on B>=2 */
                    const float cal_d = (j < DFLASH2_MAX_DRAFT) ? fminf(0.95f, pcal) : (pcal * (0.85f + 0.12f * sp));
                    const float pjc = is_suf ? 0.96f : (cal_d * sp_c);
                    cum_raw *= pj;
                    cum_cal *= pjc;
                    total_raw_acc += cum_raw;
                    total_cal_acc += cum_cal;
                }
            }
            const float ck = df2_batch_cost_ms_dev(B, k, gdn_bf16, post24b);
            const float rate = __fdividef(total_base + total_cal_acc, ck);
            if (rate > best_rate) {
                best_rate    = rate;
                best_k       = k;
                best_raw_acc = total_raw_acc;
            }
        }
    } else if (sw_in->use_dflash2 != 0u && bparams != nullptr) {
        for (uint32_t s = 0u; s < B; ++s) {
            if ((amask & (1u << s)) == 0u) continue;
            float cum_p = 1.0f;
            for (uint32_t j = 0u; j < best_k; ++j) {
                const float pj = (sw_in->has_suffix[s] && j < sw_in->suffix_cnt[s])
                                 ? 0.96f
                                 : bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + j];
                cum_p *= pj;
                best_raw_acc += cum_p;
            }
        }
    }

    bvst->B               = B;
    bvst->kd              = best_k;
    bvst->pred_exp_acc    = best_raw_acc;
    bvst->ignore_eos_mask = sw_in->ignore_eos_mask;
    bvst->spec_stop_tok   = sw_in->spec_stop_tok;
    for (uint32_t s = 0u; s < B; ++s) {
        bvst->pos0[s]       = sw_in->pos0[s];
        bvst->rope_delta[s] = sw_in->rope_delta[s];
        bvst->n_acc[s]      = 0u;
        bvst->vtoks[s]      = sw_in->anchor_toks[s];
        for (uint32_t d = 0u; d < best_k; ++d) {
            int32_t dt = sw_in->anchor_toks[s];
            const bool is_suf = (sw_in->has_suffix[s] && d < sw_in->suffix_cnt[s]);
            if (is_suf) {
                dt = sw_in->suffix_toks[s][d];
            } else if (sw_in->use_dflash2 != 0u && bparams != nullptr) {
                dt = bparams->draft_tokens[s * DFLASH2_MAX_BATCH_W + d];
            }
            bvst->vtoks[(d + 1u) * B + s] = dt;
            if (batch_draft_dists != nullptr && (is_suf || sw_in->use_dflash2 == 0u) && d < DFLASH2_MAX_DRAFT_DISTS) {
                batch_draft_dists[(size_t)s * DFLASH2_MAX_DRAFT_DISTS + d].k_eff = 0u;
            }
        }
    }
    return best_k;
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_batch_switch_select_prep_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchVerifyState* __restrict__ bvst,
    const DFlash2BatchParams* __restrict__ bparams,
    const DFlash2BatchSwitchInput* __restrict__ sw_in,
    uint32_t cost_model)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t best_k = dflash2_batch_select_prep_common(bvst, bparams, sw_in, cost_model);
    cudaGraphSetConditional(cond_handle, best_k - 1u);
}

/* Stage 3C: Zero-sync sampled B=1..4 SWITCH head kernel (clamps kd <= kd_cap and clears k_eff=0
 * for any suffix-overridden slot so mixed suffix + Leviathan DFlash2 stays 0.000000 KL lossless!). */
__global__ void __launch_bounds__(32)
dflash2_batch_switch_select_prep_sampled_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchVerifyState* __restrict__ bvst,
    const DFlash2BatchParams* __restrict__ bparams,
    DFlash2DraftDist* __restrict__ batch_draft_dists,
    const DFlash2BatchSwitchInput* __restrict__ sw_in,
    uint32_t cost_model,
    uint32_t kd_cap)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t best_k = dflash2_batch_select_prep_common(
        bvst, bparams, sw_in, cost_model, kd_cap, batch_draft_dists);
    cudaGraphSetConditional(cond_handle, best_k - 1u);
}
#endif

__global__ void __launch_bounds__(32)
dflash2_batch_prep_eager_kernel(
    DFlash2BatchVerifyState* __restrict__ bvst,
    const DFlash2BatchParams* __restrict__ bparams,
    const DFlash2BatchSwitchInput* __restrict__ sw_in,
    uint32_t cost_model)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    (void)dflash2_batch_select_prep_common(bvst, bparams, sw_in, cost_model);
}

__global__ void __launch_bounds__(32)
dflash2_set_batch_params_from_bvst_kernel(
    DFlash2BatchParams* __restrict__ bparams,
    const DFlash2BatchVerifyState* __restrict__ bvst,
    const uint32_t* __restrict__ supp_meta_all,
    uint32_t B, uint32_t blk, int32_t mask_token,
    uint32_t shortlist_vocab, uint32_t full_vocab,
    uint32_t chain_allowed = 0u,
    DFlash2DraftSampleCfg* __restrict__ lev_cfgs = nullptr,
    uint32_t preserve_lev = 0u)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    uint32_t av = (shortlist_vocab > 0u && shortlist_vocab < full_vocab && supp_meta_all != nullptr)
                  ? shortlist_vocab : full_vocab;
    uint32_t any_lev = 0u;
    for (uint32_t s = 0u; s < B; ++s) {
        const uint32_t acc = bvst->n_acc[s];
        const uint32_t n_commit = min(acc + 1u, DFLASH2_MAX_BATCH_W);
        bparams->block_ids[s * blk] = bvst->ver_argmax[acc * B + s];
        for (uint32_t d = 1u; d < blk; ++d) {
            bparams->block_ids[s * blk + d] = mask_token;
        }
        bparams->prefix_len[s] = (int64_t)bvst->pos0[s] + (int64_t)n_commit;
        if (supp_meta_all != nullptr && shortlist_vocab > 0u && shortlist_vocab < full_vocab) {
            const uint32_t sav = supp_meta_all[(uint64_t)s * 4u + 2u];
            if (sav > av) av = sav;
        }
        if (lev_cfgs != nullptr) {
            if (preserve_lev != 0u && lev_cfgs[s].active != 0u) {
                any_lev = 1u;
                lev_cfgs[s].counter += (uint64_t)n_commit;
                lev_cfgs[s].extra_pres_cnt = n_commit;
                for (uint32_t i = 0u; i < n_commit; ++i) {
                    lev_cfgs[s].extra_pres_tok[i] = bvst->ver_argmax[i * B + s];
                }
            } else {
                lev_cfgs[s].active = 0u;
                lev_cfgs[s].extra_pres_cnt = 0u;
            }
        }
    }
    bparams->active_vocab  = av;
    bparams->chain_allowed = (any_lev == 0u) ? chain_allowed : 0u;
}

__global__ void __launch_bounds__(32)
dflash2_set_params_kernel(
    DFlash2DeviceParams* __restrict__ params,
    int32_t anchor_token,
    int32_t mask_token_id,
    uint32_t block_size,
    int64_t prefix_len,
    int32_t* __restrict__ supp_ids0,
    uint32_t* __restrict__ supp_meta0,
    uint32_t shortlist_vocab,
    uint32_t full_vocab,
    uint32_t chain_allowed = 0u,
    DFlash2DraftSampleCfg* __restrict__ lev_cfg = nullptr,
    uint32_t clear_lev = 1u,
    uint32_t chain3_allowed = 0u)
{
    const uint32_t tid = threadIdx.x;
    if (tid < block_size) {
        params->block_ids[tid] = (tid == 0u) ? anchor_token : mask_token_id;
    }
    if (tid == 0u) {
        params->prefix_len     = prefix_len;
        params->draft_count    = (int32_t)(block_size - 1u);
        params->chain_allowed  = chain_allowed;
        params->chain3_allowed = chain3_allowed;
        if (clear_lev != 0u && lev_cfg != nullptr) {
            lev_cfg->active = 0u;
        }
    }
    if (supp_ids0 != nullptr && supp_meta0 != nullptr &&
        shortlist_vocab > 0u && shortlist_vocab < full_vocab) {
        df2_supp_observe_one_warp(anchor_token, supp_ids0, supp_meta0, shortlist_vocab, full_vocab, false);
        if (tid == 0u) params->active_vocab = supp_meta0[2];
    } else if (tid == 0u) {
        params->active_vocab = full_vocab;
    }
}

__global__ void __launch_bounds__(32)
dflash2_clear_lev_session_kernel(
    DFlash2DraftSampleCfg* __restrict__ lev_cfgs,
    DFlash2DraftDist* __restrict__ draft_dists,
    DFlash2DraftDist* __restrict__ batch_draft_dists,
    uint32_t sess)
{
    const uint32_t tid = threadIdx.x;
    if (tid == 0u && lev_cfgs != nullptr) {
        lev_cfgs[sess].active         = 0u;
        lev_cfgs[sess].extra_pres_cnt = 0u;
    }
    if (tid < DFLASH2_MAX_DRAFT_DISTS) {
        if (sess == 0u && draft_dists != nullptr) draft_dists[tid].k_eff = 0u;
        if (batch_draft_dists != nullptr) batch_draft_dists[(size_t)sess * DFLASH2_MAX_DRAFT_DISTS + tid].k_eff = 0u;
    }
}

__global__ void __launch_bounds__(32)
dflash2_batch_prep_supp_kernel(
    DFlash2BatchParams* __restrict__ bparams,
    int32_t* __restrict__ supp_ids_all,
    uint32_t* __restrict__ supp_meta_all,
    uint32_t B,
    uint32_t blk,
    uint32_t shortlist_vocab,
    uint32_t full_vocab)
{
    const uint32_t tid = threadIdx.x;
    if (supp_ids_all != nullptr && supp_meta_all != nullptr &&
        shortlist_vocab > 0u && shortlist_vocab < full_vocab) {
        uint32_t max_av = shortlist_vocab;
        for (uint32_t s = 0u; s < B; ++s) {
            int32_t*  s_ids  = supp_ids_all  + (uint64_t)s * DFLASH2_MAX_SUPP;
            uint32_t* s_meta = supp_meta_all + (uint64_t)s * 4u;
            df2_supp_observe_one_warp(bparams->block_ids[s * blk], s_ids, s_meta, shortlist_vocab, full_vocab, false);
            if (tid == 0u && s_meta[2] > max_av) max_av = s_meta[2];
        }
        if (tid == 0u) bparams->active_vocab = max_av;
    } else if (tid == 0u) {
        bparams->active_vocab = full_vocab;
    }
}

__global__ void __launch_bounds__(32)
dflash2_batch_observe_from_vst_kernel(
    const DFlash2BatchVerifyState* __restrict__ bvst,
    int32_t* __restrict__ supp_ids_all,
    uint32_t* __restrict__ supp_meta_all,
    uint32_t B,
    uint32_t shortlist_vocab,
    uint32_t full_vocab)
{
    if (supp_ids_all == nullptr || supp_meta_all == nullptr ||
        shortlist_vocab == 0u || shortlist_vocab >= full_vocab) return;
    for (uint32_t s = 0u; s < B; ++s) {
        int32_t*  s_ids  = supp_ids_all  + (uint64_t)s * DFLASH2_MAX_SUPP;
        uint32_t* s_meta = supp_meta_all + (uint64_t)s * 4u;
        const uint32_t n_commit = min(bvst->n_acc[s] + 1u, DFLASH2_MAX_BATCH_W);
        for (uint32_t d = 0u; d < n_commit; ++d) {
            df2_supp_observe_one_warp(
                bvst->ver_argmax[d * B + s], s_ids, s_meta, shortlist_vocab, full_vocab, true);
        }
    }
}

__global__ void __launch_bounds__(128)
dflash2_gather_pred_h_batch_kernel(
    __nv_bfloat16* __restrict__ pred_h,
    const __nv_bfloat16* __restrict__ d_h,
    uint32_t B, uint32_t blk, uint32_t num_pred, uint32_t E, bool shift_label,
    uint32_t row_base = 0u)
{
    const uint32_t idx = blockIdx.x; /* 0 .. B * num_pred - 1 */
    const uint32_t s = idx / num_pred;
    const uint32_t slot = idx % num_pred;
    if (s >= B) return;
    const uint32_t src_row = s * blk + row_base + (shift_label ? slot : (slot + 1u));
    const uint32_t n_u4 = E >> 3;
    for (uint32_t c = threadIdx.x; c < n_u4; c += blockDim.x) {
        ((uint4*)pred_h)[(uint64_t)idx * n_u4 + c] = ((const uint4*)d_h)[(uint64_t)src_row * n_u4 + c];
    }
}

__global__ void __launch_bounds__(64)
dflash2_qk_norm_rope_d128_batch_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint32_t blk, uint32_t q_heads, uint32_t kv_heads, float eps,
    const int64_t* __restrict__ prefix_len_arr, DFlash2RopeArgs rope)
{
    const uint32_t tok_in_blk = blockIdx.x;
    const uint32_t h_idx      = blockIdx.y;
    const uint32_t s          = blockIdx.z;
    const uint32_t i          = threadIdx.x; /* 0..63 */
    const uint32_t warp       = i >> 5;
    const uint32_t lane       = i & 31u;
    const uint32_t row        = s * blk + tok_in_blk;

    __nv_bfloat16* ptr = nullptr;
    const __nv_bfloat16* nw = nullptr;
    if (h_idx < q_heads) {
        ptr = q + ((uint64_t)row * q_heads + h_idx) * 128u;
        nw  = q_norm_w;
    } else {
        const uint32_t kh = h_idx - q_heads;
        if (kh >= kv_heads || k == nullptr) return;
        ptr = k + ((uint64_t)row * kv_heads + kh) * 128u;
        nw  = k_norm_w;
    }

    const float v0 = __bfloat162float(ptr[i]);
    const float v1 = __bfloat162float(ptr[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * __bfloat162float(nw[i])));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * __bfloat162float(nw[i + 64u])));

    const int64_t pos   = prefix_len_arr[s] + (int64_t)tok_in_blk;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);
    ptr[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

__global__ void __launch_bounds__(128)
dflash2_neox_rope_batch_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    uint32_t blk, uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    const int64_t* __restrict__ prefix_len_arr, DFlash2RopeArgs rope)
{
    const uint32_t tok_in_blk = blockIdx.x;
    const uint32_t h_idx      = blockIdx.y;
    const uint32_t s          = blockIdx.z;
    const uint32_t half       = head_dim >> 1;
    const uint32_t i          = threadIdx.x;
    if (i >= half) return;

    const uint32_t row = s * blk + tok_in_blk;
    const int64_t pos  = prefix_len_arr[s] + (int64_t)tok_in_blk;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);

    __nv_bfloat16* ptr = nullptr;
    if (h_idx < q_heads) {
        ptr = q + ((uint64_t)row * q_heads + h_idx) * head_dim;
    } else {
        const uint32_t kh = h_idx - q_heads;
        if (kh >= kv_heads || k == nullptr) return;
        ptr = k + ((uint64_t)row * kv_heads + kh) * head_dim;
    }
    const float x0 = __bfloat162float(ptr[i]);
    const float x1 = __bfloat162float(ptr[i + half]);
    ptr[i]        = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + half] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

__global__ void __launch_bounds__(128)
dflash2_neox_rope_batch_devpos_kernel(
    __nv_bfloat16* __restrict__ k,
    uint32_t B, uint32_t kv_heads, uint32_t head_dim,
    const DFlash2BatchVerifyState* __restrict__ bvst, DFlash2RopeArgs rope)
{
    const uint32_t row   = blockIdx.x; /* d * B + s */
    const uint32_t kh    = blockIdx.y;
    const uint32_t half  = head_dim >> 1;
    const uint32_t i     = threadIdx.x;
    if (i >= half || kh >= kv_heads) return;

    const uint32_t d = row / B;
    const uint32_t s = row % B;
    if (d > bvst->n_acc[s]) return;

    const int64_t pos = (int64_t)bvst->pos0[s] + (int64_t)d;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);

    __nv_bfloat16* ptr = k + ((uint64_t)row * kv_heads + kh) * head_dim;
    const float x0 = __bfloat162float(ptr[i]);
    const float x1 = __bfloat162float(ptr[i + half]);
    ptr[i]        = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + half] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

__global__ void __launch_bounds__(256)
dflash2_store_ring_kv_batch_devpos_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_ring_layer0,
    __nv_bfloat16* __restrict__ v_ring_layer0,
    size_t session_kv_ring_elems,
    const DFlash2BatchVerifyState* __restrict__ bvst,
    uint32_t B, uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x; /* d * B + s */
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const uint32_t d = row / B;
    const uint32_t s = row % B;
    if (d > bvst->n_acc[s]) return;

    const int64_t slot = ((int64_t)bvst->pos0[s] + (int64_t)d) % (int64_t)ring_slots;
    const uint64_t src = (uint64_t)row * kv_dim + col;
    const uint64_t dst = (uint64_t)s * session_kv_ring_elems + (uint64_t)slot * kv_dim + col;
    k_ring_layer0[dst] = k[src];
    v_ring_layer0[dst] = v[src];
}

__global__ void __launch_bounds__(256)
dflash2_embed_lookup_kernel(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    uint32_t hidden, uint32_t vocab_size)
{
    const uint32_t row = blockIdx.x;
    const uint32_t c4 = blockIdx.y * blockDim.x + threadIdx.x;
    const uint32_t n_u4 = hidden >> 3;
    if (c4 >= n_u4) return;
    int32_t tok = token_ids[row];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const uint4 v = ((const uint4*)embed_table)[(uint64_t)tok * n_u4 + c4];
    ((uint4*)dst)[(uint64_t)row * n_u4 + c4] = v;
}

/* Fused Embed Lookup + Layer-0 RMSNorm (128-bit uint4, 8 BF16s/thread for hidden <= 2048):
 * eliminates 1 kernel launch + 1 DRAM roundtrip of d_residual on every c1 & c4 draft! */
__global__ void __launch_bounds__(256)
dflash2_embed_norm_kernel(
    __nv_bfloat16* __restrict__ residual_out,
    __nv_bfloat16* __restrict__ norm_out,
    const __nv_bfloat16* __restrict__ embed_table,
    const __nv_bfloat16* __restrict__ norm_w,
    const int32_t* __restrict__ token_ids,
    uint32_t hidden, uint32_t vocab_size, float eps)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t n_u4 = hidden >> 3;
    __shared__ float sm[8];

    int32_t tok = token_ids[row];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;

    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
    float ss = 0.0f;
    if (tid < n_u4) {
        const uint4 v = ((const uint4*)embed_table)[(uint64_t)tok * n_u4 + tid];
        ((uint4*)residual_out)[(uint64_t)row * n_u4 + tid] = v;
        r0 = bf16x2_lo_f32(v.x); r1 = bf16x2_hi_f32(v.x);
        r2 = bf16x2_lo_f32(v.y); r3 = bf16x2_hi_f32(v.y);
        r4 = bf16x2_lo_f32(v.z); r5 = bf16x2_hi_f32(v.z);
        r6 = bf16x2_lo_f32(v.w); r7 = bf16x2_hi_f32(v.w);
        ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
             fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
    }
    const float inv = rsqrtf(block_sum(ss, sm) / (float)hidden + eps);
    df2_pdl_trigger();
    if (tid < n_u4) {
        const uint4 nw = ((const uint4*)norm_w)[tid];
        auto pack2f = [](float lo, float hi) -> uint32_t {
            return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
                   ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
        };
        ((uint4*)norm_out)[(uint64_t)row * n_u4 + tid] = make_uint4(
            pack2f(r0 * inv * bf16x2_lo_f32(nw.x), r1 * inv * bf16x2_hi_f32(nw.x)),
            pack2f(r2 * inv * bf16x2_lo_f32(nw.y), r3 * inv * bf16x2_hi_f32(nw.y)),
            pack2f(r4 * inv * bf16x2_lo_f32(nw.z), r5 * inv * bf16x2_hi_f32(nw.z)),
            pack2f(r6 * inv * bf16x2_lo_f32(nw.w), r7 * inv * bf16x2_hi_f32(nw.w)));
    }
}

/* Vectorized 128-bit pre-conv (8 contiguous BF16s/thread, all in same group when group_size % 8 == 0). */
__global__ void __launch_bounds__(256)
dflash2_grouped_conv_u4_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset,
    uint32_t reset_row = 0u)
{
    const uint32_t row = blockIdx.x;
    const uint32_t c0  = (blockIdx.y * 256u + threadIdx.x) << 3;
    if (c0 >= hidden) return;

    const uint32_t g = c0 / group_size;
    const uint32_t pos_in_block = (reset_row > 0u && row == reset_row) ? 0u : (row % block_size);
    const uint64_t row_off = (uint64_t)row * hidden;
    const __nv_bfloat16* d_row = delta + (uint64_t)row * delta_row_stride + delta_side_offset + g;
    const uint4 bv = *(const uint4*)(base + c0);
    df2_pdl_wait();

    const float d0 = __bfloat162float(d_row[0]);
    const uint4 xv = *(const uint4*)(x + row_off + c0);
    float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
    float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
    float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
    float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
    float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
    float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
    float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
    float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

    for (uint32_t tap = 1u; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float dt = __bfloat162float(d_row[tap * num_groups]);
            const uint4 bt = *(const uint4*)(base + (uint64_t)tap * hidden + c0);
            const uint4 xt = *(const uint4*)(x + (uint64_t)(row - tap) * hidden + c0);
            a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
            a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
            a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
            a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
            a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
            a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
            a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
            a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
        }
    }
    auto pack2f = [](float lo, float hi) -> uint32_t {
        return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
               ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
    };
    df2_pdl_trigger();
    *(uint4*)(out + row_off + c0) = make_uint4(
        pack2f(a0, a1), pack2f(a2, a3), pack2f(a4, a5), pack2f(a6, a7));
}

__global__ void __launch_bounds__(256)
dflash2_rms_norm_kernel(
    const __nv_bfloat16* x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* out,
    uint32_t cols, float eps)
{
    const uint32_t row = blockIdx.x;
    const __nv_bfloat16* xr = x + (uint64_t)row * cols;
    __nv_bfloat16* yr = out + (uint64_t)row * cols;
    __shared__ float sm[8];
    df2_pdl_wait();

    float ss = 0.0f;
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        const float v = __bfloat162float(xr[c]);
        ss = fmaf(v, v, ss);
    }
    const float inv = rsqrtf(block_sum(ss, sm) / (float)cols + eps);
    df2_pdl_trigger();
    for (uint32_t c = threadIdx.x; c < cols; c += blockDim.x) {
        yr[c] = __float2bfloat16_rn(__bfloat162float(xr[c]) * inv * __bfloat162float(w[c]));
    }
}

__global__ void __launch_bounds__(256)
dflash2_grouped_conv_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset, bool add_to_out,
    uint32_t reset_row = 0u)
{
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= hidden) return;

    const uint32_t g = col / group_size;
    const uint32_t pos_in_block = (reset_row > 0u && row == reset_row) ? 0u : (row % block_size);
    const uint64_t row_off = (uint64_t)row * hidden;
    const __nv_bfloat16* d_row =
        delta + (uint64_t)row * delta_row_stride + delta_side_offset + g;

    const float coef0 = __bfloat162float(base[col]) + __bfloat162float(d_row[0]);
    float acc = coef0 * __bfloat162float(x[row_off + col]);

    for (uint32_t tap = 1u; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float c_tap =
                __bfloat162float(base[(uint64_t)tap * hidden + col]) +
                __bfloat162float(d_row[tap * num_groups]);
            const uint64_t prev_off = (uint64_t)(row - tap) * hidden;
            acc = fmaf(c_tap, __bfloat162float(x[prev_off + col]), acc);
        }
    }

    const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
    if (add_to_out) {
        const float cur = __bfloat162float(out[row_off + col]);
        out[row_off + col] = __float2bfloat16_rn(cur + __bfloat162float(fin));
    } else {
        out[row_off + col] = fin;
    }
}

/* Fused post-conv residual add + next RMSNorm (128-bit uint4 vectorized, 8 BF16s/thread across 256 threads
 * for E=2048 -> 100% bit-exact with grouped_conv(add=true) + rms_norm, 5x faster than scalar!). */
__global__ void __launch_bounds__(256)
dflash2_grouped_conv_residual_norm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ norm_out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset, float eps,
    uint32_t reset_row = 0u)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t pos_in_block = (reset_row > 0u && row == reset_row) ? 0u : (row % block_size);
    const uint64_t row_off = (uint64_t)row * hidden;
    const __nv_bfloat16* d_base = delta + (uint64_t)row * delta_row_stride + delta_side_offset;
    __shared__ float sm[8];

    const uint32_t c0 = tid << 3; /* 8 contiguous BF16s/thread (group_size=16 -> all 8 in same group!) */
    df2_pdl_wait();
    if (hidden <= 2048u && (hidden & 7u) == 0u && (group_size & 7u) == 0u) {
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        float r4 = 0.0f, r5 = 0.0f, r6 = 0.0f, r7 = 0.0f;
        float ss = 0.0f;
        if (c0 < hidden) {
            const uint32_t g = c0 / group_size;
            const __nv_bfloat16* d_row = d_base + g;
            const float d0 = __bfloat162float(d_row[0]);
            const uint4 bv = *(const uint4*)(base + c0);
            const uint4 xv = *(const uint4*)(x + row_off + c0);
            float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
            float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
            float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
            float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
            float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
            float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
            float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
            float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const float dt = __bfloat162float(d_row[tap * num_groups]);
                    const uint4 bt = *(const uint4*)(base + (uint64_t)tap * hidden + c0);
                    const uint4 xt = *(const uint4*)(x + (uint64_t)(row - tap) * hidden + c0);
                    a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
                    a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
                    a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
                    a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
                    a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
                    a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
                    a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
                    a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
                }
            }

            const uint4 res_in = *(const uint4*)(residual + row_off + c0);
            auto upd_bf16 = [](float cur, float acc, float& out_f) -> __nv_bfloat16 {
                const float fin_f = __bfloat162float(__float2bfloat16_rn(acc));
                const __nv_bfloat16 rb = __float2bfloat16_rn(cur + fin_f);
                out_f = __bfloat162float(rb);
                return rb;
            };
            const __nv_bfloat16 b0 = upd_bf16(bf16x2_lo_f32(res_in.x), a0, r0);
            const __nv_bfloat16 b1 = upd_bf16(bf16x2_hi_f32(res_in.x), a1, r1);
            const __nv_bfloat16 b2 = upd_bf16(bf16x2_lo_f32(res_in.y), a2, r2);
            const __nv_bfloat16 b3 = upd_bf16(bf16x2_hi_f32(res_in.y), a3, r3);
            const __nv_bfloat16 b4 = upd_bf16(bf16x2_lo_f32(res_in.z), a4, r4);
            const __nv_bfloat16 b5 = upd_bf16(bf16x2_hi_f32(res_in.z), a5, r5);
            const __nv_bfloat16 b6 = upd_bf16(bf16x2_lo_f32(res_in.w), a6, r6);
            const __nv_bfloat16 b7 = upd_bf16(bf16x2_hi_f32(res_in.w), a7, r7);
            ss = fmaf(r0, r0, fmaf(r1, r1, fmaf(r2, r2, fmaf(r3, r3,
                 fmaf(r4, r4, fmaf(r5, r5, fmaf(r6, r6, r7 * r7)))))));
            auto pack2 = [](__nv_bfloat16 lo, __nv_bfloat16 hi) -> uint32_t {
                return (uint32_t)__bfloat16_as_ushort(lo) | ((uint32_t)__bfloat16_as_ushort(hi) << 16);
            };
            *(uint4*)(residual + row_off + c0) = make_uint4(
                pack2(b0, b1), pack2(b2, b3), pack2(b4, b5), pack2(b6, b7));
        }

        const float inv = rsqrtf(block_sum(ss, sm) / (float)hidden + eps);
        if (c0 < hidden) {
            const uint4 nw = *(const uint4*)(norm_w + c0);
            auto pack2f = [](float lo, float hi) -> uint32_t {
                return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(lo)) |
                       ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(hi)) << 16);
            };
            *(uint4*)(norm_out + row_off + c0) = make_uint4(
                pack2f(r0 * inv * bf16x2_lo_f32(nw.x), r1 * inv * bf16x2_hi_f32(nw.x)),
                pack2f(r2 * inv * bf16x2_lo_f32(nw.y), r3 * inv * bf16x2_hi_f32(nw.y)),
                pack2f(r4 * inv * bf16x2_lo_f32(nw.z), r5 * inv * bf16x2_hi_f32(nw.z)),
                pack2f(r6 * inv * bf16x2_lo_f32(nw.w), r7 * inv * bf16x2_hi_f32(nw.w)));
        }
    } else {
        float ss = 0.0f;
        for (uint32_t col = tid; col < hidden; col += 256u) {
            const uint32_t g = col / group_size;
            const __nv_bfloat16* d_row = d_base + g;
            const float coef0 = __bfloat162float(base[col]) + __bfloat162float(d_row[0]);
            float acc = coef0 * __bfloat162float(x[row_off + col]);
            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const float c_tap =
                        __bfloat162float(base[(uint64_t)tap * hidden + col]) +
                        __bfloat162float(d_row[tap * num_groups]);
                    acc = fmaf(c_tap, __bfloat162float(x[(uint64_t)(row - tap) * hidden + col]), acc);
                }
            }
            const __nv_bfloat16 fin = __float2bfloat16_rn(acc);
            const float cur = __bfloat162float(residual[row_off + col]);
            const __nv_bfloat16 res_bf = __float2bfloat16_rn(cur + __bfloat162float(fin));
            residual[row_off + col] = res_bf;
            const float rv = __bfloat162float(res_bf);
            ss = fmaf(rv, rv, ss);
        }
        const float inv = rsqrtf(block_sum(ss, sm) / (float)hidden + eps);
        for (uint32_t col = tid; col < hidden; col += 256u) {
            const float rv = __bfloat162float(residual[row_off + col]);
            norm_out[row_off + col] = __float2bfloat16_rn(rv * inv * __bfloat162float(norm_w[col]));
        }
    }
    df2_pdl_trigger();
}

/* Fused Q/K RMSNorm + NeoX RoPE (D=128, 64 threads/CTA: eliminates 10 launches & 20 DRAM roundtrips/draft!) */
__global__ void __launch_bounds__(64)
dflash2_qk_norm_rope_d128_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    uint32_t q_heads, uint32_t kv_heads, float eps,
    const int64_t* __restrict__ prefix_len_dev, int64_t pos_offset,
    DFlash2RopeArgs rope)
{
    const uint32_t tok   = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t i     = threadIdx.x; /* 0..63 */
    const uint32_t warp  = i >> 5;
    const uint32_t lane  = i & 31u;

    __nv_bfloat16* ptr = nullptr;
    const __nv_bfloat16* nw = nullptr;
    if (h_idx < q_heads) {
        ptr = q + ((uint64_t)tok * q_heads + h_idx) * 128u;
        nw  = q_norm_w;
    } else {
        const uint32_t kh = h_idx - q_heads;
        if (kh >= kv_heads || k == nullptr) return;
        ptr = k + ((uint64_t)tok * kv_heads + kh) * 128u;
        nw  = k_norm_w;
    }

    const int64_t pos   = (prefix_len_dev ? *prefix_len_dev : pos_offset) + (int64_t)tok;
    float s, c;
    df2_rope_sincos(pos, rope.freq[i], s, c);
    const float nw0 = __bfloat162float(nw[i]);
    const float nw1 = __bfloat162float(nw[i + 64u]);

    df2_pdl_wait();
    const float v0 = __bfloat162float(ptr[i]);
    const float v1 = __bfloat162float(ptr[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * nw0));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * nw1));

    df2_pdl_trigger();
    ptr[i]       = __float2bfloat16_rn(x0 * c - x1 * s);
    ptr[i + 64u] = __float2bfloat16_rn(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256)
dflash2_split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t total = q_dim + 2u * kv_dim;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= total) return;
    const __nv_bfloat16 val = qkv[(uint64_t)row * total + col];
    if (col < q_dim) {
        q[(uint64_t)row * q_dim + col] = val;
    } else if (col < q_dim + kv_dim) {
        k[(uint64_t)row * kv_dim + (col - q_dim)] = val;
    } else {
        v[(uint64_t)row * kv_dim + (col - q_dim - kv_dim)] = val;
    }
}

/* NeoX RoPE with Cody-Waite 2*pi reduction -> ZERO Payne-Hanek local-memory spills */
__global__ void __launch_bounds__(128)
dflash2_neox_rope_kernel(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    uint32_t q_heads, uint32_t kv_heads, uint32_t head_dim,
    const int64_t* __restrict__ prefix_len_dev, int64_t pos_offset,
    DFlash2RopeArgs rope)
{
    const uint32_t tok = blockIdx.x;
    const uint32_t h_idx = blockIdx.y;
    const uint32_t half = head_dim >> 1;
    const uint32_t i = threadIdx.x;
    if (i >= half) return;

    const int64_t pos = (prefix_len_dev ? *prefix_len_dev : pos_offset) + (int64_t)tok;
    float s, c;
    df2_rope_sincos(pos, rope.freq[i], s, c);

    __nv_bfloat16* ptr = nullptr;
    if (h_idx < q_heads) {
        ptr = q + ((uint64_t)tok * q_heads + h_idx) * head_dim;
    } else {
        const uint32_t kh = h_idx - q_heads;
        if (kh >= kv_heads || k == nullptr) return;
        ptr = k + ((uint64_t)tok * kv_heads + kh) * head_dim;
    }
    const float x0 = __bfloat162float(ptr[i]);
    const float x1 = __bfloat162float(ptr[i + half]);
    ptr[i]        = __float2bfloat16_rn(x0 * c - x1 * s);
    ptr[i + half] = __float2bfloat16_rn(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256)
dflash2_store_ring_kv_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    int64_t start_pos, uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const int64_t slot = (start_pos + (int64_t)row) % (int64_t)ring_slots;
    const uint64_t src = (uint64_t)row * kv_dim + col;
    const uint64_t dst = (uint64_t)slot * kv_dim + col;
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

__device__ __forceinline__ float4 load_bf16x4(const __nv_bfloat16* ptr) {
    const uint2 raw = *(const uint2*)ptr;
    const __nv_bfloat162 lo = *(const __nv_bfloat162*)&raw.x;
    const __nv_bfloat162 hi = *(const __nv_bfloat162*)&raw.y;
    const float2 f0 = __bfloat1622float2(lo);
    const float2 f1 = __bfloat1622float2(hi);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

__device__ __forceinline__ void store_bf16x4(__nv_bfloat16* ptr, float4 v) {
    const __nv_bfloat162 lo = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 hi = __floats2bfloat162_rn(v.z, v.w);
    uint2 raw;
    raw.x = *(const uint32_t*)&lo;
    raw.y = *(const uint32_t*)&hi;
    *(uint2*)ptr = raw;
}

/* SM121 BF16-TC FlashAttention for DFlash2 (gqa=8, block_size=8, head_dim=128, power-of-2 ring).
 * 1 CTA per (kv_head, qi_pair) = 8 CTAs x 8 warps (256 threads):
 *   - 16 query rows = 8 Q-heads x 2 block tokens (rows 0..7 = qi0, rows 8..15 = qi1 -> exact m16!)
 *   - Each warp processes 16 KV tokens/iter (128 KV tokens/step per CTA!) using mma.m16n8k16 + ldmatrix.x4[.trans]
 *   - Power-of-2 bitmask ring wrap (zero 64-bit modulo), exact FP32 score scaling & online softmax.
 *   - Cuts block attention from 140 us/draft -> ~20 us/draft (and ~30x faster at full 2K sliding window!). */
static __device__ __forceinline__ void df2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

static __device__ __forceinline__ void df2_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__global__ void __launch_bounds__(256)
dflash2_block_attention_d128_gqa8_tc_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal,
    size_t session_kv_ring_elems = 0u)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps   = 8u;

    __shared__ uint4 s_q[16][16];
    __shared__ union {
        uint4 kv[kWarps][16][16];  /* 32 KiB: per-warp 16x128 BF16 K/V tile */
        float out[kWarps][16][64]; /* 32 KiB: epilogue 64-col reduction slice (2 passes, 3 barriers!) */
    } sm;
    __shared__ float s_m[16][kWarps];
    __shared__ float s_l[16][kWarps];

    const uint32_t kvh     = blockIdx.x;
    const uint32_t qi_base = blockIdx.y * 2u;
    const uint32_t s_idx   = blockIdx.z;
    const uint32_t qh_base = kvh * 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t_lane  = lane & 3u;

    const uint32_t q_dim  = q_heads * kHeadDim;
    const uint32_t kv_dim = kv_heads * kHeadDim;
    const uint32_t ring_mask = ring_slots - 1u;

    if (s_idx > 0u) {
        q      += (uint64_t)s_idx * block_size * q_dim;
        k_blk  += (uint64_t)s_idx * block_size * kv_dim;
        v_blk  += (uint64_t)s_idx * block_size * kv_dim;
        out    += (uint64_t)s_idx * block_size * q_dim;
        k_ring += (size_t)s_idx * session_kv_ring_elems;
        v_ring += (size_t)s_idx * session_kv_ring_elems;
    }

    /* Load Q[16, 128] into XOR-swizzled s_q (256 threads x 1 uint4 each = 100% coalesced!) */
    df2_pdl_wait();
    {
        const uint32_t r   = tid >> 4;   /* 0..15: 0..7 = qi0, 8..15 = qi1 */
        const uint32_t c   = tid & 15u;  /* 0..15: 8 BF16s per chunk */
        const uint32_t qi  = qi_base + (r >> 3);
        const uint32_t qh  = qh_base + (r & 7u);
        s_q[r][c ^ (r & 7u)] = *(const uint4*)(q + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + c * 8u);
    }

    const int64_t prefix_len = prefix_len_dev[s_idx];
    const int64_t q_pos0 = prefix_len + (int64_t)qi_base;
    const int64_t q_pos1 = q_pos0 + 1;
    int64_t k_min0 = 0, k_min1 = 0;
    if (sliding_window > 0u) {
        const int64_t w0 = q_pos0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = q_pos1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min0) k_min0 = r_lo;
    if (r_lo > k_min1) k_min1 = r_lo;

    const int64_t ctx_count = (prefix_len > k_min0) ? (prefix_len - k_min0) : 0;
    const int64_t blk_k0    = is_causal ? (int64_t)(qi_base + 1u) : (int64_t)block_size;
    const int64_t blk_k1    = is_causal ? (int64_t)(qi_base + 2u) : (int64_t)block_size;
    const int64_t k_max0    = ctx_count + blk_k0;
    const int64_t total_k   = ctx_count + blk_k1;
    const int64_t ctx_skip1 = (k_min1 > k_min0) ? (k_min1 - k_min0) : 0;

    __syncthreads();

    const float inv_s = rsqrtf((float)kHeadDim);
    const uint64_t kvh_off = (uint64_t)kvh * kHeadDim;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f;
    }

    const uint32_t q_ld_r  = lane & 15u;
    const uint32_t q_ld_c1 = (lane >> 4) & 1u;
    const uint32_t k_ld_r  = ((lane >> 1) & 8u) | (lane & 7u);
    const uint32_t k_ld_c1 = (lane >> 3) & 1u;
    const uint32_t st_r0   = lane >> 4;  /* 0..1 */
    const uint32_t st_c    = lane & 15u; /* 0..15 */

    for (int64_t t_base = (int64_t)warp * 16; t_base < total_k; t_base += (int64_t)(kWarps * 16u)) {
        /* 1) Load 16 K rows into sm.kv[warp] (32 lanes x 8 uint4 loads = 16x128 BF16) */
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* k_row = (kt < ctx_count)
                    ? (k_ring + (uint64_t)((uint32_t)(k_min0 + kt) & ring_mask) * kv_dim + kvh_off)
                    : (k_blk  + (uint64_t)(kt - ctx_count) * kv_dim + kvh_off);
                kv_val = *(const uint4*)(k_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = kv_val;
        }
        __syncwarp();

        /* 2) Q[16, 128] @ K[16, 128]^T via 16x mma.m16n8k16 (2 tiles of n=8: S0 and S1) */
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t qa0, qa1, qa2, qa3;
            uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
            const uint32_t qc = (ks << 1) | q_ld_c1;
            const uint32_t kc = (ks << 1) | k_ld_c1;
            df2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                (uint32_t)__cvta_generic_to_shared(&s_q[q_ld_r][qc ^ (q_ld_r & 7u)]));
            df2_ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][k_ld_r][kc ^ (k_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, qa2, qa3, kb0_0, kb0_1);
            mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, qa2, qa3, kb1_0, kb1_1);
        }
        __syncwarp();

        /* 3) Load 16 V rows into sm.kv[warp] while scores are live in registers */
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* v_row = (kt < ctx_count)
                    ? (v_ring + (uint64_t)((uint32_t)(k_min0 + kt) & ring_mask) * kv_dim + kvh_off)
                    : (v_blk  + (uint64_t)(kt - ctx_count) * kv_dim + kvh_off);
                vv_val = *(const uint4*)(v_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = vv_val;
        }

        /* 4) Exact FP32 scale + causal/sliding mask + online softmax */
        const int64_t kt0 = t_base + (int64_t)(2u * t_lane);
        const int64_t kt1 = kt0 + 1;
        const int64_t kt2 = kt0 + 8;
        const int64_t kt3 = kt0 + 9;

        s0_0 = (kt0 < k_max0) ? (s0_0 * inv_s) : -INFINITY;
        s0_1 = (kt1 < k_max0) ? (s0_1 * inv_s) : -INFINITY;
        s1_0 = (kt2 < k_max0) ? (s1_0 * inv_s) : -INFINITY;
        s1_1 = (kt3 < k_max0) ? (s1_1 * inv_s) : -INFINITY;

        s0_2 = (kt0 >= ctx_skip1 && kt0 < total_k) ? (s0_2 * inv_s) : -INFINITY;
        s0_3 = (kt1 >= ctx_skip1 && kt1 < total_k) ? (s0_3 * inv_s) : -INFINITY;
        s1_2 = (kt2 >= ctx_skip1 && kt2 < total_k) ? (s1_2 * inv_s) : -INFINITY;
        s1_3 = (kt3 >= ctx_skip1 && kt3 < total_k) ? (s1_3 * inv_s) : -INFINITY;

        float m_tile0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (m_tile0 > -INFINITY) {
            const float m_new0 = fmaxf(m0, m_tile0);
            const float alpha0 = (l0 > 0.0f) ? expf(m0 - m_new0) : 0.0f;
            p00 = (s0_0 > -INFINITY) ? expf(s0_0 - m_new0) : 0.0f;
            p01 = (s0_1 > -INFINITY) ? expf(s0_1 - m_new0) : 0.0f;
            p10 = (s1_0 > -INFINITY) ? expf(s1_0 - m_new0) : 0.0f;
            p11 = (s1_1 > -INFINITY) ? expf(s1_1 - m_new0) : 0.0f;
            float lt0 = (p00 + p01) + (p10 + p11);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0);
            m0 = m_new0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o0[d] *= alpha0;
                o1[d] *= alpha0;
            }
        }

        float m_tile1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (m_tile1 > -INFINITY) {
            const float m_new1 = fmaxf(m1, m_tile1);
            const float alpha1 = (l1 > 0.0f) ? expf(m1 - m_new1) : 0.0f;
            p02 = (s0_2 > -INFINITY) ? expf(s0_2 - m_new1) : 0.0f;
            p03 = (s0_3 > -INFINITY) ? expf(s0_3 - m_new1) : 0.0f;
            p12 = (s1_2 > -INFINITY) ? expf(s1_2 - m_new1) : 0.0f;
            p13 = (s1_3 > -INFINITY) ? expf(s1_3 - m_new1) : 0.0f;
            float lt1 = (p02 + p03) + (p12 + p13);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1);
            m1 = m_new1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o2[d] *= alpha1;
                o3[d] *= alpha1;
            }
        }

        auto pack_p = [](float lo, float hi) -> uint32_t {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
            return *(const uint32_t*)&b2;
        };
        const uint32_t pa0 = pack_p(p00, p01);
        const uint32_t pa1 = pack_p(p02, p03);
        const uint32_t pa2 = pack_p(p10, p11);
        const uint32_t pa3 = pack_p(p12, p13);
        __syncwarp();

        /* 5) P[16, 16] @ V[16, 128] via 8x ldmatrix.x4.trans + 16x mma.m16n8k16 */
        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
            const uint32_t vc = ((uint32_t)ds << 1) | q_ld_c1;
            df2_ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][q_ld_r][vc ^ (q_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(o0[2 * ds],     o1[2 * ds],     o2[2 * ds],     o3[2 * ds],
                                  pa0, pa1, pa2, pa3, vb0_0, vb0_1);
            mma_m16n8k16_bf16_f32(o0[2 * ds + 1], o1[2 * ds + 1], o2[2 * ds + 1], o3[2 * ds + 1],
                                  pa0, pa1, pa2, pa3, vb1_0, vb1_1);
        }
        __syncwarp();
    }

    /* 6) Epilogue: merge 8 warps across 4 passes of 32 dims (reusing sm.out, zero extra SMEM!) */
    if (t_lane == 0u) {
        s_m[g][warp]      = m0; s_l[g][warp]      = l0;
        s_m[g + 8u][warp] = m1; s_l[g + 8u][warp] = l1;
    }
    __syncthreads();

    __shared__ float s_ws[16][kWarps];
    __shared__ float s_inv[16];
    if (tid < 16u) {
        float m_all = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) m_all = fmaxf(m_all, s_m[tid][w]);
        float l_all = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) {
            const float lw = s_l[tid][w];
            const float ws = (lw > 0.0f) ? __expf(s_m[tid][w] - m_all) : 0.0f;
            s_ws[tid][w] = ws;
            l_all = fmaf(lw, ws, l_all);
        }
        s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = pass * 8 + j;
            sm.out[warp][g][j * 8u + 2u * t_lane]          = o0[d];
            sm.out[warp][g][j * 8u + 2u * t_lane + 1u]     = o1[d];
            sm.out[warp][g + 8u][j * 8u + 2u * t_lane]     = o2[d];
            sm.out[warp][g + 8u][j * 8u + 2u * t_lane + 1u]= o3[d];
        }
        __syncthreads();

        /* 256 threads reduce 16 rows x 64 cols = 1024 floats (4 adjacent floats/thread -> 1 uint2 store!) */
        const uint32_t row = tid >> 4;         /* 0..15 */
        const uint32_t c4  = (tid & 15u) << 2; /* 0, 4, ..., 60 */
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) {
            const float ws = s_ws[row][w];
            if (ws > 0.0f) {
                a0 = fmaf(sm.out[w][row][c4],      ws, a0);
                a1 = fmaf(sm.out[w][row][c4 + 1u], ws, a1);
                a2 = fmaf(sm.out[w][row][c4 + 2u], ws, a2);
                a3 = fmaf(sm.out[w][row][c4 + 3u], ws, a3);
            }
        }
        const float inv = s_inv[row];
        const uint32_t out_qi = qi_base + (row >> 3);
        const uint32_t out_qh = qh_base + (row & 7u);
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
        *(uint2*)(out + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + (uint32_t)pass * 64u + c4) =
            make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
        if (pass == 0) __syncthreads();
    }
    df2_pdl_trigger();
}

/* Sprint 34A: 4-Split K-Ring GQA-8 BF16-TC Block Attention (32-88 CTAs on 48-SM GB10 vs 8-16 CTAs!).
 * Eliminates the 16.7% SM under-utilization when scanning the 2048-token sliding KV ring on code/prose.
 * Zero PDL, 100% CUDA-Graph safe, mathematically identical online softmax split-K + L2-hot merge. */
static constexpr uint32_t kDf2AttnSplitK = 4u;

__global__ void __launch_bounds__(256)
dflash2_block_attention_d128_gqa8_tc_splitk_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    float* __restrict__ split_o,    /* [kv_heads, block_size/2, kDf2AttnSplitK, 16, 128] */
    float* __restrict__ split_ml,   /* [kv_heads, block_size/2, kDf2AttnSplitK, 16, 2] */
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps   = 8u;

    __shared__ uint4 s_q[16][16];
    __shared__ union {
        uint4 kv[kWarps][16][16];
        float out[kWarps][16][64];
    } sm;
    __shared__ float s_m[16][kWarps];
    __shared__ float s_l[16][kWarps];
    __shared__ float s_ws[16][kWarps];

    const uint32_t kvh     = blockIdx.x;
    const uint32_t qi_pair = blockIdx.y;
    const uint32_t sp      = blockIdx.z;
    const uint32_t qi_base = qi_pair * 2u;
    const uint32_t qh_base = kvh * 8u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t_lane  = lane & 3u;

    const uint32_t q_dim     = q_heads * kHeadDim;
    const uint32_t kv_dim    = kv_heads * kHeadDim;
    const uint32_t ring_mask = ring_slots - 1u;
    const uint32_t n_pairs   = block_size >> 1;
    const uint64_t sp_idx    = ((uint64_t)kvh * n_pairs + qi_pair) * kDf2AttnSplitK + sp;

    const int64_t prefix_len = prefix_len_dev[0];
    const int64_t q_pos0 = prefix_len + (int64_t)qi_base;
    const int64_t q_pos1 = q_pos0 + 1;
    int64_t k_min0 = 0, k_min1 = 0;
    if (sliding_window > 0u) {
        const int64_t w0 = q_pos0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = q_pos1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min0) k_min0 = r_lo;
    if (r_lo > k_min1) k_min1 = r_lo;

    const int64_t ctx_count = (prefix_len > k_min0) ? (prefix_len - k_min0) : 0;
    const int64_t blk_k0    = is_causal ? (int64_t)(qi_base + 1u) : (int64_t)block_size;
    const int64_t blk_k1    = is_causal ? (int64_t)(qi_base + 2u) : (int64_t)block_size;
    const int64_t k_max0    = ctx_count + blk_k0;
    const int64_t total_k   = ctx_count + blk_k1;
    const int64_t ctx_skip1 = (k_min1 > k_min0) ? (k_min1 - k_min0) : 0;

    /* Partition 16-row KV tiles contiguously across kDf2AttnSplitK splits (coalesced L2 streams!) */
    const int64_t n_tiles   = (total_k + 15) >> 4;
    const int64_t t_per_sp  = (n_tiles + (int64_t)kDf2AttnSplitK - 1) / (int64_t)kDf2AttnSplitK;
    const int64_t tile_lo   = (int64_t)sp * t_per_sp;
    const int64_t tile_hi   = min(n_tiles, tile_lo + t_per_sp);
    if (tile_lo >= tile_hi) {
        if (tid < 16u) {
            split_ml[(sp_idx * 16u + tid) * 2u + 0u] = -INFINITY;
            split_ml[(sp_idx * 16u + tid) * 2u + 1u] = 0.0f;
        }
        return;
    }

    {
        const uint32_t r  = tid >> 4;
        const uint32_t c  = tid & 15u;
        const uint32_t qi = qi_base + (r >> 3);
        const uint32_t qh = qh_base + (r & 7u);
        s_q[r][c ^ (r & 7u)] = *(const uint4*)(q + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + c * 8u);
    }
    __syncthreads();

    const float inv_s = rsqrtf((float)kHeadDim);
    const uint64_t kvh_off = (uint64_t)kvh * kHeadDim;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    const uint32_t q_ld_r  = lane & 15u;
    const uint32_t q_ld_c1 = (lane >> 4) & 1u;
    const uint32_t k_ld_r  = ((lane >> 1) & 8u) | (lane & 7u);
    const uint32_t k_ld_c1 = (lane >> 3) & 1u;
    const uint32_t st_r0   = lane >> 4;
    const uint32_t st_c    = lane & 15u;

    for (int64_t tile = tile_lo + (int64_t)warp; tile < tile_hi; tile += (int64_t)kWarps) {
        const int64_t t_base = tile << 4;
        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 kv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* k_row = (kt < ctx_count)
                    ? (k_ring + (uint64_t)((uint32_t)(k_min0 + kt) & ring_mask) * kv_dim + kvh_off)
                    : (k_blk  + (uint64_t)(kt - ctx_count) * kv_dim + kvh_off);
                kv_val = *(const uint4*)(k_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = kv_val;
        }
        __syncwarp();

        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t qa0, qa1, qa2, qa3;
            uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
            const uint32_t qc = (ks << 1) | q_ld_c1;
            const uint32_t kc = (ks << 1) | k_ld_c1;
            df2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                (uint32_t)__cvta_generic_to_shared(&s_q[q_ld_r][qc ^ (q_ld_r & 7u)]));
            df2_ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][k_ld_r][kc ^ (k_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, qa2, qa3, kb0_0, kb0_1);
            mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, qa2, qa3, kb1_0, kb1_1);
        }
        __syncwarp();

        #pragma unroll
        for (uint32_t rr = 0u; rr < 16u; rr += 2u) {
            const uint32_t r = rr + st_r0;
            const int64_t kt = t_base + (int64_t)r;
            uint4 vv_val = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k) {
                const __nv_bfloat16* v_row = (kt < ctx_count)
                    ? (v_ring + (uint64_t)((uint32_t)(k_min0 + kt) & ring_mask) * kv_dim + kvh_off)
                    : (v_blk  + (uint64_t)(kt - ctx_count) * kv_dim + kvh_off);
                vv_val = *(const uint4*)(v_row + st_c * 8u);
            }
            sm.kv[warp][r][st_c ^ (r & 7u)] = vv_val;
        }

        const int64_t kt0 = t_base + (int64_t)(2u * t_lane);
        const int64_t kt1 = kt0 + 1;
        const int64_t kt2 = kt0 + 8;
        const int64_t kt3 = kt0 + 9;

        s0_0 = (kt0 < k_max0) ? (s0_0 * inv_s) : -INFINITY;
        s0_1 = (kt1 < k_max0) ? (s0_1 * inv_s) : -INFINITY;
        s1_0 = (kt2 < k_max0) ? (s1_0 * inv_s) : -INFINITY;
        s1_1 = (kt3 < k_max0) ? (s1_1 * inv_s) : -INFINITY;

        s0_2 = (kt0 >= ctx_skip1 && kt0 < total_k) ? (s0_2 * inv_s) : -INFINITY;
        s0_3 = (kt1 >= ctx_skip1 && kt1 < total_k) ? (s0_3 * inv_s) : -INFINITY;
        s1_2 = (kt2 >= ctx_skip1 && kt2 < total_k) ? (s1_2 * inv_s) : -INFINITY;
        s1_3 = (kt3 >= ctx_skip1 && kt3 < total_k) ? (s1_3 * inv_s) : -INFINITY;

        float m_tile0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
        m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

        float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
        if (m_tile0 > -INFINITY) {
            const float m_new0 = fmaxf(m0, m_tile0);
            const float alpha0 = (l0 > 0.0f) ? expf(m0 - m_new0) : 0.0f;
            p00 = (s0_0 > -INFINITY) ? expf(s0_0 - m_new0) : 0.0f;
            p01 = (s0_1 > -INFINITY) ? expf(s0_1 - m_new0) : 0.0f;
            p10 = (s1_0 > -INFINITY) ? expf(s1_0 - m_new0) : 0.0f;
            p11 = (s1_1 > -INFINITY) ? expf(s1_1 - m_new0) : 0.0f;
            float lt0 = (p00 + p01) + (p10 + p11);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
            lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
            l0 = fmaf(l0, alpha0, lt0);
            m0 = m_new0;
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o0[d] *= alpha0; o1[d] *= alpha0; }
        }

        float m_tile1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
        m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

        float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
        if (m_tile1 > -INFINITY) {
            const float m_new1 = fmaxf(m1, m_tile1);
            const float alpha1 = (l1 > 0.0f) ? expf(m1 - m_new1) : 0.0f;
            p02 = (s0_2 > -INFINITY) ? expf(s0_2 - m_new1) : 0.0f;
            p03 = (s0_3 > -INFINITY) ? expf(s0_3 - m_new1) : 0.0f;
            p12 = (s1_2 > -INFINITY) ? expf(s1_2 - m_new1) : 0.0f;
            p13 = (s1_3 > -INFINITY) ? expf(s1_3 - m_new1) : 0.0f;
            float lt1 = (p02 + p03) + (p12 + p13);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
            lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
            l1 = fmaf(l1, alpha1, lt1);
            m1 = m_new1;
            #pragma unroll
            for (int d = 0; d < 16; ++d) { o2[d] *= alpha1; o3[d] *= alpha1; }
        }

        auto pack_p = [](float lo, float hi) -> uint32_t {
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
            return *(const uint32_t*)&b2;
        };
        const uint32_t pa0 = pack_p(p00, p01);
        const uint32_t pa1 = pack_p(p02, p03);
        const uint32_t pa2 = pack_p(p10, p11);
        const uint32_t pa3 = pack_p(p12, p13);
        __syncwarp();

        #pragma unroll
        for (int ds = 0; ds < 8; ++ds) {
            uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
            const uint32_t vc = ((uint32_t)ds << 1) | q_ld_c1;
            df2_ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1,
                (uint32_t)__cvta_generic_to_shared(&sm.kv[warp][q_ld_r][vc ^ (q_ld_r & 7u)]));
            mma_m16n8k16_bf16_f32(o0[2 * ds],     o1[2 * ds],     o2[2 * ds],     o3[2 * ds],
                                  pa0, pa1, pa2, pa3, vb0_0, vb0_1);
            mma_m16n8k16_bf16_f32(o0[2 * ds + 1], o1[2 * ds + 1], o2[2 * ds + 1], o3[2 * ds + 1],
                                  pa0, pa1, pa2, pa3, vb1_0, vb1_1);
        }
        __syncwarp();
    }

    if (t_lane == 0u) {
        s_m[g][warp]      = m0; s_l[g][warp]      = l0;
        s_m[g + 8u][warp] = m1; s_l[g + 8u][warp] = l1;
    }
    __syncthreads();

    if (tid < 16u) {
        float m_all = -INFINITY;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) m_all = fmaxf(m_all, s_m[tid][w]);
        float l_all = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) {
            const float lw = s_l[tid][w];
            const float ws = (lw > 0.0f) ? __expf(s_m[tid][w] - m_all) : 0.0f;
            s_ws[tid][w] = ws;
            l_all = fmaf(lw, ws, l_all);
        }
        split_ml[(sp_idx * 16u + tid) * 2u + 0u] = m_all;
        split_ml[(sp_idx * 16u + tid) * 2u + 1u] = l_all;
    }
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int d = pass * 8 + j;
            sm.out[warp][g][j * 8u + 2u * t_lane]          = o0[d];
            sm.out[warp][g][j * 8u + 2u * t_lane + 1u]     = o1[d];
            sm.out[warp][g + 8u][j * 8u + 2u * t_lane]     = o2[d];
            sm.out[warp][g + 8u][j * 8u + 2u * t_lane + 1u]= o3[d];
        }
        __syncthreads();

        const uint32_t row = tid >> 4;
        const uint32_t c4  = (tid & 15u) << 2;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < kWarps; ++w) {
            const float ws = s_ws[row][w];
            if (ws > 0.0f) {
                a0 = fmaf(sm.out[w][row][c4],      ws, a0);
                a1 = fmaf(sm.out[w][row][c4 + 1u], ws, a1);
                a2 = fmaf(sm.out[w][row][c4 + 2u], ws, a2);
                a3 = fmaf(sm.out[w][row][c4 + 3u], ws, a3);
            }
        }
        *(float4*)(split_o + (sp_idx * 16u + row) * 128u + (uint32_t)pass * 64u + c4) =
            make_float4(a0, a1, a2, a3);
        if (pass == 0) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
dflash2_block_attention_splitk_merge_kernel(
    const float* __restrict__ split_o,
    const float* __restrict__ split_ml,
    __nv_bfloat16* __restrict__ out,
    uint32_t block_size, uint32_t q_heads)
{
    const uint32_t kvh     = blockIdx.x;
    const uint32_t qi_pair = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t q_dim   = q_heads * 128u;
    const uint32_t n_pairs = block_size >> 1;
    const uint64_t base_sp = ((uint64_t)kvh * n_pairs + qi_pair) * kDf2AttnSplitK;

    __shared__ float s_ws[16][kDf2AttnSplitK];
    __shared__ float s_inv[16];

    if (tid < 16u) {
        float m_all = -INFINITY;
        #pragma unroll
        for (uint32_t s = 0u; s < kDf2AttnSplitK; ++s) {
            const float ms = split_ml[((base_sp + s) * 16u + tid) * 2u + 0u];
            m_all = fmaxf(m_all, ms);
        }
        float l_all = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < kDf2AttnSplitK; ++s) {
            const float ms = split_ml[((base_sp + s) * 16u + tid) * 2u + 0u];
            const float ls = split_ml[((base_sp + s) * 16u + tid) * 2u + 1u];
            const float ws = (ls > 0.0f) ? __expf(ms - m_all) : 0.0f;
            s_ws[tid][s] = ws;
            l_all = fmaf(ls, ws, l_all);
        }
        s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
    }
    __syncthreads();

    /* 256 threads cover 16 rows x 16 float4-pairs (2 passes of 64 cols -> 100% coalesced!) */
    const uint32_t row = tid >> 4;
    const uint32_t c4  = (tid & 15u) << 2;
    const float inv = s_inv[row];
    const uint32_t out_qi = qi_pair * 2u + (row >> 3);
    const uint32_t out_qh = kvh * 8u + (row & 7u);
    __nv_bfloat16* dst = out + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * 128u;

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        #pragma unroll
        for (uint32_t s = 0u; s < kDf2AttnSplitK; ++s) {
            const float ws = s_ws[row][s];
            if (ws > 0.0f) {
                const float4 v = *(const float4*)(split_o + ((base_sp + s) * 16u + row) * 128u + pass * 64u + c4);
                a0 = fmaf(v.x, ws, a0);
                a1 = fmaf(v.y, ws, a1);
                a2 = fmaf(v.z, ws, a2);
                a3 = fmaf(v.w, ws, a3);
            }
        }
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
        *(uint2*)(dst + pass * 64u + c4) = make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
    }
}

/* Track 35B: Single-Kernel Adaptive Split-K + 8-Token (4 Q-Pair) Shared-KV SM121 BF16-TC Attention.
 * - Each CTA holds 8 Q-tokens x 8 GQA Q-heads = 64 Q-rows (4 pairs), cutting KV-ring DRAM reads 4x!
 * - Launches exactly ~48 CTAs on GB10 across T=8/16/22 & B=1..4; dynamically sets active_splits=1
 *   when ctx <= 56 (zero split writes/atomics!) and up to S_max (<=24) splits at ctx=2048.
 * - Deterministic ascending-order last-CTA merge via __threadfence() + atomicAdd + __ldcg (zero PDL,
 *   100% CUDA-Graph safe, <= 35 KiB SMEM, 0 local/stack spills). */
static constexpr uint32_t kDf2AttnFastMaxS     = 24u;
static constexpr uint32_t kDf2AttnFastMaxSlots = 64u;

static inline uint32_t df2_attn_fast_smax_cap() {
    if (const char* ev = getenv("SPARKLES_DF2_ATTN_SMAX")) {
        const int v = atoi(ev);
        if (v >= 1 && v <= (int)kDf2AttnFastMaxS) return (uint32_t)v;
    }
    return 16u;
}

static inline uint32_t df2_attn_fast_smax(uint32_t kv_heads, uint32_t block_size, uint32_t B) {
    const uint32_t n_octs = (block_size + 7u) >> 3;
    const uint32_t groups = kv_heads * n_octs * B;
    if (groups == 0u || groups > kDf2AttnFastMaxSlots) return 1u;
    const uint32_t cap = df2_attn_fast_smax_cap();
    uint32_t s = 48u / groups;
    if (s < 1u) s = 1u;
    if (s > cap) s = cap;
    while (groups * s > kDf2AttnFastMaxSlots && s > 1u) --s;
    return s;
}

__global__ void __launch_bounds__(256)
dflash2_block_attention_d128_gqa8_tc_fast_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_o,      /* [kDf2AttnFastMaxSlots, 64, 128] */
    float* __restrict__ split_ml,     /* [kDf2AttnFastMaxSlots, 64, 2] */
    uint32_t* __restrict__ split_cnt, /* [kDf2AttnFastMaxSlots], zero-initialized */
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal,
    size_t session_kv_ring_elems = 0u)
{
    constexpr uint32_t kHeadDim = 128u;

    __shared__ union {
        struct {
            uint4 q[4][16][16];    /* 16 KiB: 4 Q-pairs x 16 rows x 128 BF16 (XOR-swizzled) */
            uint4 k[2][16][16];    /*  8 KiB: 2 K-tiles x 16 rows x 128 BF16 (XOR-swizzled) */
            uint4 v[2][16][16];    /*  8 KiB: 2 V-tiles x 16 rows x 128 BF16 (XOR-swizzled) */
        } qkv;
        float out[2][4][16][64];   /* 32 KiB: 2-warp epilogue reduction (2 passes x 64 cols) */
        float merge_ws[64][kDf2AttnFastMaxS]; /* 6 KiB: last-CTA split merge weights */
    } sm;
    __shared__ float s_m[4][16][2];
    __shared__ float s_l[4][16][2];
    __shared__ float s_ws[4][16][2];
    __shared__ float s_inv[64];
    __shared__ uint32_t s_is_last;

    const uint32_t n_octs      = (block_size + 7u) >> 3;
    const uint32_t grp_idx     = blockIdx.x;
    const uint32_t sp          = blockIdx.y;
    const uint32_t S_max       = gridDim.y;
    const uint32_t q_oct       = grp_idx % n_octs;
    const uint32_t tmp_grp     = grp_idx / n_octs;
    const uint32_t kvh         = tmp_grp % kv_heads;
    const uint32_t s_idx       = tmp_grp / kv_heads;
    const uint32_t qi_oct_base = q_oct * 8u;
    const uint32_t qh_base     = kvh * 8u;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t pair   = warp >> 1;  /* 0..3: Q-pair inside 8-token oct */
    const uint32_t w_sub  = warp & 1u;  /* 0..1: 2 warps per Q-pair */
    const uint32_t g      = lane >> 2;
    const uint32_t t_lane = lane & 3u;

    const uint32_t q_dim     = q_heads * kHeadDim;
    const uint32_t kv_dim    = kv_heads * kHeadDim;
    const uint32_t ring_mask = ring_slots - 1u;

    const int64_t prefix_len = prefix_len_dev[s_idx];
    const int64_t q_pos_oct  = prefix_len + (int64_t)qi_oct_base;
    int64_t k_min_oct = 0;
    if (sliding_window > 0u) {
        const int64_t w_oct = q_pos_oct - (int64_t)(sliding_window - 1u);
        if (w_oct > k_min_oct) k_min_oct = w_oct;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min_oct) k_min_oct = r_lo;

    const int64_t ctx_count  = (prefix_len > k_min_oct) ? (prefix_len - k_min_oct) : 0;
    const uint32_t qi_oct_end = min(block_size, qi_oct_base + 8u);
    const int64_t blk_k_oct  = is_causal ? (int64_t)qi_oct_end : (int64_t)block_size;
    const int64_t total_k_oct = ctx_count + blk_k_oct;
    const uint32_t n_chunks_u = (total_k_oct > 0) ? (uint32_t)((total_k_oct + 31) >> 5) : 1u;

    uint32_t active_splits = 1u;
    if (S_max > 1u && n_chunks_u > 2u) {
        const uint32_t want = (n_chunks_u + 1u) >> 1;
        active_splits = min(S_max, want);
    }
    if (sp >= active_splits) return;

    const int64_t ch_lo = (int64_t)((sp * n_chunks_u) / active_splits);
    const int64_t ch_hi = (int64_t)(((sp + 1u) * n_chunks_u) / active_splits);

    if (s_idx > 0u) {
        q      += (uint64_t)s_idx * block_size * q_dim;
        k_blk  += (uint64_t)s_idx * block_size * kv_dim;
        v_blk  += (uint64_t)s_idx * block_size * kv_dim;
        out    += (uint64_t)s_idx * block_size * q_dim;
        k_ring += (size_t)s_idx * session_kv_ring_elems;
        v_ring += (size_t)s_idx * session_kv_ring_elems;
    }

    /* 1) Cooperatively load 4 Q-pairs (64 rows x 128 BF16 = 16 KiB) into XOR-swizzled sm.qkv.q */
    {
        const uint32_t r = tid >> 4;
        const uint32_t c = tid & 15u;
        const uint32_t qh = qh_base + (r & 7u);
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t qi = qi_oct_base + p * 2u + (r >> 3);
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (qi < block_size) {
                qv = *(const uint4*)(q + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + c * 8u);
            }
            sm.qkv.q[p][r][c ^ (r & 7u)] = qv;
        }
    }

    /* Per-warp exact sliding/causal bounds for this warp's Q-pair (qi0, qi1) */
    const uint32_t qi0 = qi_oct_base + pair * 2u;
    const uint32_t qi1 = qi0 + 1u;
    const bool pair_valid = (qi0 < block_size);
    int64_t k_min0 = r_lo > 0 ? r_lo : 0;
    int64_t k_min1 = k_min0;
    if (sliding_window > 0u) {
        const int64_t w0 = prefix_len + (int64_t)qi0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = prefix_len + (int64_t)qi1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t ctx_skip0 = (k_min0 > k_min_oct) ? (k_min0 - k_min_oct) : 0;
    const int64_t ctx_skip1 = (k_min1 > k_min_oct) ? (k_min1 - k_min_oct) : 0;
    const int64_t k_max0    = ctx_count + (is_causal ? (int64_t)(qi0 + 1u) : (int64_t)block_size);
    const int64_t k_max1    = ctx_count + (is_causal ? (int64_t)(qi1 + 1u) : (int64_t)block_size);

    const float inv_s = rsqrtf((float)kHeadDim);
    const uint64_t kvh_off = (uint64_t)kvh * kHeadDim;

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o0[16], o1[16], o2[16], o3[16];
    #pragma unroll
    for (int d = 0; d < 16; ++d) { o0[d] = 0.0f; o1[d] = 0.0f; o2[d] = 0.0f; o3[d] = 0.0f; }

    const uint32_t q_ld_r  = lane & 15u;
    const uint32_t q_ld_c1 = (lane >> 4) & 1u;
    const uint32_t k_ld_r  = ((lane >> 1) & 8u) | (lane & 7u);
    const uint32_t k_ld_c1 = (lane >> 3) & 1u;
    const uint32_t ld_r    = tid >> 4;   /* 0..15 */
    const uint32_t ld_c    = tid & 15u;  /* 0..15 */
    const uint32_t ld_c_sw = ld_c ^ (ld_r & 7u);

    /* 2) Main KV chunk loop: 256 threads cooperatively load 32 K + 32 V rows ONCE, reused by all 4 Q-pairs! */
    for (int64_t ch = ch_lo; ch < ch_hi; ++ch) {
        const int64_t chunk_base = ch << 5;
        #pragma unroll
        for (uint32_t t = 0u; t < 2u; ++t) {
            const int64_t kt = chunk_base + (int64_t)(t * 16u + ld_r);
            uint4 kv_k = make_uint4(0u, 0u, 0u, 0u);
            uint4 kv_v = make_uint4(0u, 0u, 0u, 0u);
            if (kt < total_k_oct) {
                if (kt < ctx_count) {
                    const uint64_t off = (uint64_t)((uint32_t)(k_min_oct + kt) & ring_mask) * kv_dim + kvh_off + ld_c * 8u;
                    kv_k = *(const uint4*)(k_ring + off);
                    kv_v = *(const uint4*)(v_ring + off);
                } else {
                    const uint64_t off = (uint64_t)(kt - ctx_count) * kv_dim + kvh_off + ld_c * 8u;
                    kv_k = *(const uint4*)(k_blk + off);
                    kv_v = *(const uint4*)(v_blk + off);
                }
            }
            sm.qkv.k[t][ld_r][ld_c_sw] = kv_k;
            sm.qkv.v[t][ld_r][ld_c_sw] = kv_v;
        }
        __syncthreads();

        const int64_t t_base = chunk_base + (int64_t)(w_sub * 16u);
        if (pair_valid && t_base < total_k_oct) {
            /* Q[16, 128] @ K[16, 128]^T */
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t qa0, qa1, qa2, qa3;
                uint32_t kb0_0, kb0_1, kb1_0, kb1_1;
                const uint32_t qc = (ks << 1) | q_ld_c1;
                const uint32_t kc = (ks << 1) | k_ld_c1;
                df2_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.q[pair][q_ld_r][qc ^ (q_ld_r & 7u)]));
                df2_ldmatrix_x4(kb0_0, kb0_1, kb1_0, kb1_1,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.k[w_sub][k_ld_r][kc ^ (k_ld_r & 7u)]));
                mma_m16n8k16_bf16_f32(s0_0, s0_1, s0_2, s0_3, qa0, qa1, qa2, qa3, kb0_0, kb0_1);
                mma_m16n8k16_bf16_f32(s1_0, s1_1, s1_2, s1_3, qa0, qa1, qa2, qa3, kb1_0, kb1_1);
            }

            /* Online softmax with exact per-token causal/sliding mask */
            const int64_t kt0 = t_base + (int64_t)(2u * t_lane);
            const int64_t kt1 = kt0 + 1;
            const int64_t kt2 = kt0 + 8;
            const int64_t kt3 = kt0 + 9;

            s0_0 = (kt0 >= ctx_skip0 && kt0 < k_max0) ? (s0_0 * inv_s) : -INFINITY;
            s0_1 = (kt1 >= ctx_skip0 && kt1 < k_max0) ? (s0_1 * inv_s) : -INFINITY;
            s1_0 = (kt2 >= ctx_skip0 && kt2 < k_max0) ? (s1_0 * inv_s) : -INFINITY;
            s1_1 = (kt3 >= ctx_skip0 && kt3 < k_max0) ? (s1_1 * inv_s) : -INFINITY;

            s0_2 = (kt0 >= ctx_skip1 && kt0 < k_max1) ? (s0_2 * inv_s) : -INFINITY;
            s0_3 = (kt1 >= ctx_skip1 && kt1 < k_max1) ? (s0_3 * inv_s) : -INFINITY;
            s1_2 = (kt2 >= ctx_skip1 && kt2 < k_max1) ? (s1_2 * inv_s) : -INFINITY;
            s1_3 = (kt3 >= ctx_skip1 && kt3 < k_max1) ? (s1_3 * inv_s) : -INFINITY;

            float m_tile0 = fmaxf(fmaxf(s0_0, s0_1), fmaxf(s1_0, s1_1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 1));
            m_tile0 = fmaxf(m_tile0, __shfl_xor_sync(0xFFFFFFFFu, m_tile0, 2));

            float p00 = 0.0f, p01 = 0.0f, p10 = 0.0f, p11 = 0.0f;
            if (m_tile0 > -INFINITY) {
                const float m_new0 = fmaxf(m0, m_tile0);
                const float alpha0 = (l0 > 0.0f) ? expf(m0 - m_new0) : 0.0f;
                p00 = (s0_0 > -INFINITY) ? expf(s0_0 - m_new0) : 0.0f;
                p01 = (s0_1 > -INFINITY) ? expf(s0_1 - m_new0) : 0.0f;
                p10 = (s1_0 > -INFINITY) ? expf(s1_0 - m_new0) : 0.0f;
                p11 = (s1_1 > -INFINITY) ? expf(s1_1 - m_new0) : 0.0f;
                float lt0 = (p00 + p01) + (p10 + p11);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 1);
                lt0 += __shfl_xor_sync(0xFFFFFFFFu, lt0, 2);
                l0 = fmaf(l0, alpha0, lt0);
                m0 = m_new0;
                #pragma unroll
                for (int d = 0; d < 16; ++d) { o0[d] *= alpha0; o1[d] *= alpha0; }
            }

            float m_tile1 = fmaxf(fmaxf(s0_2, s0_3), fmaxf(s1_2, s1_3));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 1));
            m_tile1 = fmaxf(m_tile1, __shfl_xor_sync(0xFFFFFFFFu, m_tile1, 2));

            float p02 = 0.0f, p03 = 0.0f, p12 = 0.0f, p13 = 0.0f;
            if (m_tile1 > -INFINITY) {
                const float m_new1 = fmaxf(m1, m_tile1);
                const float alpha1 = (l1 > 0.0f) ? expf(m1 - m_new1) : 0.0f;
                p02 = (s0_2 > -INFINITY) ? expf(s0_2 - m_new1) : 0.0f;
                p03 = (s0_3 > -INFINITY) ? expf(s0_3 - m_new1) : 0.0f;
                p12 = (s1_2 > -INFINITY) ? expf(s1_2 - m_new1) : 0.0f;
                p13 = (s1_3 > -INFINITY) ? expf(s1_3 - m_new1) : 0.0f;
                float lt1 = (p02 + p03) + (p12 + p13);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 1);
                lt1 += __shfl_xor_sync(0xFFFFFFFFu, lt1, 2);
                l1 = fmaf(l1, alpha1, lt1);
                m1 = m_new1;
                #pragma unroll
                for (int d = 0; d < 16; ++d) { o2[d] *= alpha1; o3[d] *= alpha1; }
            }

            auto pack_p = [](float lo, float hi) -> uint32_t {
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(lo, hi);
                return *(const uint32_t*)&b2;
            };
            const uint32_t pa0 = pack_p(p00, p01);
            const uint32_t pa1 = pack_p(p02, p03);
            const uint32_t pa2 = pack_p(p10, p11);
            const uint32_t pa3 = pack_p(p12, p13);

            /* P[16, 16] @ V[16, 128] */
            #pragma unroll
            for (int ds = 0; ds < 8; ++ds) {
                uint32_t vb0_0, vb0_1, vb1_0, vb1_1;
                const uint32_t vc = ((uint32_t)ds << 1) | q_ld_c1;
                df2_ldmatrix_x4_trans(vb0_0, vb0_1, vb1_0, vb1_1,
                    (uint32_t)__cvta_generic_to_shared(&sm.qkv.v[w_sub][q_ld_r][vc ^ (q_ld_r & 7u)]));
                mma_m16n8k16_bf16_f32(o0[2 * ds],     o1[2 * ds],     o2[2 * ds],     o3[2 * ds],
                                      pa0, pa1, pa2, pa3, vb0_0, vb0_1);
                mma_m16n8k16_bf16_f32(o0[2 * ds + 1], o1[2 * ds + 1], o2[2 * ds + 1], o3[2 * ds + 1],
                                      pa0, pa1, pa2, pa3, vb1_0, vb1_1);
            }
        }
        __syncthreads();
    }

    /* 3) 2-warp epilogue per Q-pair (reuses sm.out after loop __syncthreads()) */
    if (t_lane == 0u) {
        s_m[pair][g][w_sub]      = m0; s_l[pair][g][w_sub]      = l0;
        s_m[pair][g + 8u][w_sub] = m1; s_l[pair][g + 8u][w_sub] = l1;
    }
    __syncthreads();

    const uint64_t base_slot = (uint64_t)grp_idx * S_max;
    const uint64_t my_slot   = base_slot + sp;

    if (tid < 64u) {
        const uint32_t p = tid >> 4;
        const uint32_t r = tid & 15u;
        const float ma = s_m[p][r][0];
        const float la = s_l[p][r][0];
        const float mb = s_m[p][r][1];
        const float lb = s_l[p][r][1];
        const float m_all = fmaxf(ma, mb);
        const float wsa = (la > 0.0f) ? expf(ma - m_all) : 0.0f;
        const float wsb = (lb > 0.0f) ? expf(mb - m_all) : 0.0f;
        const float l_all = fmaf(la, wsa, lb * wsb);
        s_ws[p][r][0] = wsa;
        s_ws[p][r][1] = wsb;
        if (active_splits == 1u) {
            s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
        } else {
            split_ml[(my_slot * 64u + tid) * 2u + 0u] = m_all;
            split_ml[(my_slot * 64u + tid) * 2u + 1u] = l_all;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const uint32_t d = pass * 8u + j;
            sm.out[w_sub][pair][g][j * 8u + 2u * t_lane]          = o0[d];
            sm.out[w_sub][pair][g][j * 8u + 2u * t_lane + 1u]     = o1[d];
            sm.out[w_sub][pair][g + 8u][j * 8u + 2u * t_lane]     = o2[d];
            sm.out[w_sub][pair][g + 8u][j * 8u + 2u * t_lane + 1u]= o3[d];
        }
        __syncthreads();

        const uint32_t r_sub = tid >> 4;         /* 0..15 */
        const uint32_t c4    = (tid & 15u) << 2; /* 0, 4, ..., 60 */
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t row = (p << 4) | r_sub;
            const float w0 = s_ws[p][r_sub][0];
            const float w1 = s_ws[p][r_sub][1];
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (w0 > 0.0f) {
                a0 = sm.out[0][p][r_sub][c4]      * w0;
                a1 = sm.out[0][p][r_sub][c4 + 1u] * w0;
                a2 = sm.out[0][p][r_sub][c4 + 2u] * w0;
                a3 = sm.out[0][p][r_sub][c4 + 3u] * w0;
            }
            if (w1 > 0.0f) {
                a0 = fmaf(sm.out[1][p][r_sub][c4],      w1, a0);
                a1 = fmaf(sm.out[1][p][r_sub][c4 + 1u], w1, a1);
                a2 = fmaf(sm.out[1][p][r_sub][c4 + 2u], w1, a2);
                a3 = fmaf(sm.out[1][p][r_sub][c4 + 3u], w1, a3);
            }
            if (active_splits == 1u) {
                const uint32_t out_qi = qi_oct_base + p * 2u + (r_sub >> 3);
                if (out_qi < block_size) {
                    const uint32_t out_qh = qh_base + (r_sub & 7u);
                    const float inv = s_inv[row];
                    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
                    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
                    *(uint2*)(out + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + pass * 64u + c4) =
                        make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
                }
            } else {
                *(float4*)(split_o + (my_slot * 64u + row) * 128u + pass * 64u + c4) =
                    make_float4(a0, a1, a2, a3);
            }
        }
        if (pass == 0u) __syncthreads();
    }

    if (active_splits == 1u) return;

    /* 4) Inter-CTA last-arrival deterministic ascending merge (L2-hot via __ldcg, zero extra launch!) */
    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t done = atomicAdd(&split_cnt[grp_idx], 1u) + 1u;
        s_is_last = (done == active_splits) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0u) split_cnt[grp_idx] = 0u;

    if (tid < 64u) {
        float m_all = -INFINITY;
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 0u]);
            m_all = fmaxf(m_all, ms);
        }
        float l_all = 0.0f;
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 0u]);
            const float ls = __ldcg(&split_ml[((base_slot + s) * 64u + tid) * 2u + 1u]);
            const float ws = (ls > 0.0f) ? expf(ms - m_all) : 0.0f;
            sm.merge_ws[tid][s] = ws;
            l_all = fmaf(ls, ws, l_all);
        }
        s_inv[tid] = (l_all > 0.0f) ? __fdividef(1.0f, l_all) : 0.0f;
    }
    __syncthreads();

    /* 1 warp (32 lanes x float4 = 128 cols) reduces 1 full row per step -> 100% coalesced! */
    const uint32_t c4 = lane << 2;
    #pragma unroll
    for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
        const uint32_t row = rb + warp;
        const uint32_t p   = row >> 4;
        const uint32_t r   = row & 15u;
        const uint32_t out_qi = qi_oct_base + p * 2u + (r >> 3);
        if (out_qi < block_size) {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (uint32_t s = 0u; s < active_splits; ++s) {
                const float ws = sm.merge_ws[row][s];
                if (ws > 0.0f) {
                    const float4 v = __ldcg((const float4*)(split_o + ((base_slot + s) * 64u + row) * 128u + c4));
                    a0 = fmaf(v.x, ws, a0);
                    a1 = fmaf(v.y, ws, a1);
                    a2 = fmaf(v.z, ws, a2);
                    a3 = fmaf(v.w, ws, a3);
                }
            }
            const float inv = s_inv[row];
            const uint32_t out_qh = qh_base + (r & 7u);
            const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0 * inv, a1 * inv);
            const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2 * inv, a3 * inv);
            *(uint2*)(out + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + c4) =
                make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
        }
    }
}

/* Shared-KV Block Attention (d=128): 1 CTA handles 4 GQA Q-heads x 2 block tokens (8x less KV ring traffic!) */
__global__ void __launch_bounds__(256)
dflash2_block_attention_d128_gqa4x2_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps = 8u;
    constexpr uint32_t kPairs = 8u; /* 4 Q-heads x 2 qi */

    const uint32_t qh_base = blockIdx.x * 4u;
    const uint32_t qi_base = blockIdx.y * 2u;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa = q_heads / kv_heads;
    const uint32_t kvh = qh_base / gqa;
    const uint32_t q_dim = q_heads * kHeadDim;
    const uint32_t kv_dim = kv_heads * kHeadDim;

    const int64_t prefix_len = *prefix_len_dev;
    const int64_t q_pos0 = prefix_len + (int64_t)qi_base;
    const int64_t q_pos1 = q_pos0 + 1;
    int64_t k_min0 = 0, k_min1 = 0;
    if (sliding_window > 0u) {
        const int64_t w0 = q_pos0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = q_pos1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min0) k_min0 = r_lo;
    if (r_lo > k_min1) k_min1 = r_lo;

    const int64_t ctx_count = (prefix_len > k_min0) ? (prefix_len - k_min0) : 0;
    const int64_t blk_k0 = is_causal ? (int64_t)(qi_base + 1u) : (int64_t)block_size;
    const int64_t blk_k1 = is_causal ? (int64_t)(qi_base + 2u) : (int64_t)block_size;
    const int64_t total_k = ctx_count + blk_k1;
    const int64_t ctx_skip1 = (k_min1 > k_min0) ? (k_min1 - k_min0) : 0;

    const float inv_s = rsqrtf((float)kHeadDim);
    auto load_q = [&](uint32_t qi, uint32_t qh) -> float4 {
        float4 v = load_bf16x4(q + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + lane * 4u);
        v.x *= inv_s; v.y *= inv_s; v.z *= inv_s; v.w *= inv_s;
        return v;
    };
    const float4 q00 = load_q(qi_base,      qh_base + 0u);
    const float4 q01 = load_q(qi_base,      qh_base + 1u);
    const float4 q02 = load_q(qi_base,      qh_base + 2u);
    const float4 q03 = load_q(qi_base,      qh_base + 3u);
    const float4 q10 = load_q(qi_base + 1u, qh_base + 0u);
    const float4 q11 = load_q(qi_base + 1u, qh_base + 1u);
    const float4 q12 = load_q(qi_base + 1u, qh_base + 2u);
    const float4 q13 = load_q(qi_base + 1u, qh_base + 3u);

    float m00 = -INFINITY, m01 = -INFINITY, m02 = -INFINITY, m03 = -INFINITY;
    float m10 = -INFINITY, m11 = -INFINITY, m12 = -INFINITY, m13 = -INFINITY;
    float l00 = 0.0f, l01 = 0.0f, l02 = 0.0f, l03 = 0.0f;
    float l10 = 0.0f, l11 = 0.0f, l12 = 0.0f, l13 = 0.0f;
    float4 a00 = make_float4(0,0,0,0), a01 = make_float4(0,0,0,0), a02 = make_float4(0,0,0,0), a03 = make_float4(0,0,0,0);
    float4 a10 = make_float4(0,0,0,0), a11 = make_float4(0,0,0,0), a12 = make_float4(0,0,0,0), a13 = make_float4(0,0,0,0);

    const uint64_t head_lane_off = (uint64_t)kvh * kHeadDim + lane * 4u;

    auto step_pair = [&](const float4& qv, const float4& kv, const float4& vv,
                         float& m_i, float& l_i, float4& acc) {
        const float score = warp_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
        acc.x = fmaf(acc.x, alpha, p * vv.x);
        acc.y = fmaf(acc.y, alpha, p * vv.y);
        acc.z = fmaf(acc.z, alpha, p * vv.z);
        acc.w = fmaf(acc.w, alpha, p * vv.w);
    };

    for (int64_t t = (int64_t)warp; t < total_k; t += (int64_t)kWarps) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (t < ctx_count) {
            const int64_t slot = (k_min0 + t) % (int64_t)ring_slots;
            const uint64_t row_off = (uint64_t)slot * kv_dim + head_lane_off;
            k_ptr = k_ring + row_off;
            v_ptr = v_ring + row_off;
        } else {
            const int64_t bi = t - ctx_count;
            const uint64_t row_off = (uint64_t)bi * kv_dim + head_lane_off;
            k_ptr = k_blk + row_off;
            v_ptr = v_blk + row_off;
        }
        const float4 kv = load_bf16x4(k_ptr);
        const float4 vv = load_bf16x4(v_ptr);

        if (t < ctx_count + blk_k0) {
            step_pair(q00, kv, vv, m00, l00, a00);
            step_pair(q01, kv, vv, m01, l01, a01);
            step_pair(q02, kv, vv, m02, l02, a02);
            step_pair(q03, kv, vv, m03, l03, a03);
        }
        if (t >= ctx_skip1) {
            step_pair(q10, kv, vv, m10, l10, a10);
            step_pair(q11, kv, vv, m11, l11, a11);
            step_pair(q12, kv, vv, m12, l12, a12);
            step_pair(q13, kv, vv, m13, l13, a13);
        }
    }

    __shared__ float  sm_m[kPairs][kWarps];
    __shared__ float  sm_l[kPairs][kWarps];
    __shared__ float4 sm_acc[kPairs][kWarps][32];

    if (lane == 0u) {
        sm_m[0][warp] = m00; sm_l[0][warp] = l00;
        sm_m[1][warp] = m01; sm_l[1][warp] = l01;
        sm_m[2][warp] = m02; sm_l[2][warp] = l02;
        sm_m[3][warp] = m03; sm_l[3][warp] = l03;
        sm_m[4][warp] = m10; sm_l[4][warp] = l10;
        sm_m[5][warp] = m11; sm_l[5][warp] = l11;
        sm_m[6][warp] = m12; sm_l[6][warp] = l12;
        sm_m[7][warp] = m13; sm_l[7][warp] = l13;
    }
    sm_acc[0][warp][lane] = a00;
    sm_acc[1][warp][lane] = a01;
    sm_acc[2][warp][lane] = a02;
    sm_acc[3][warp][lane] = a03;
    sm_acc[4][warp][lane] = a10;
    sm_acc[5][warp][lane] = a11;
    sm_acc[6][warp][lane] = a12;
    sm_acc[7][warp][lane] = a13;
    __syncthreads();

    /* Each of the 8 warps reduces & writes 1 of the 8 (qi, qh) output rows in parallel! */
    const uint32_t pid = warp;
    const uint32_t out_qi = qi_base + (pid >> 2);
    const uint32_t out_qh = qh_base + (pid & 3u);
    float m_all = -INFINITY;
    #pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) m_all = fmaxf(m_all, sm_m[pid][w]);
    float l_all = 0.0f;
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t w = 0; w < kWarps; ++w) {
        const float lw = sm_l[pid][w];
        if (lw > 0.0f) {
            const float ws = expf(sm_m[pid][w] - m_all);
            l_all = fmaf(lw, ws, l_all);
            const float4 aw = sm_acc[pid][w][lane];
            tot.x = fmaf(aw.x, ws, tot.x);
            tot.y = fmaf(aw.y, ws, tot.y);
            tot.z = fmaf(aw.z, ws, tot.z);
            tot.w = fmaf(aw.w, ws, tot.w);
        }
    }
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    tot.x *= inv; tot.y *= inv; tot.z *= inv; tot.w *= inv;
    store_bf16x4(out + (uint64_t)out_qi * q_dim + (uint64_t)out_qh * kHeadDim + lane * 4u, tot);
}

__global__ void __launch_bounds__(128)
dflash2_block_attention_d128_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring,
    const __nv_bfloat16* __restrict__ v_ring,
    __nv_bfloat16* __restrict__ out,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_dev,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps = 4u;

    const uint32_t qh = blockIdx.x;
    const uint32_t qi = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa = q_heads / kv_heads;
    const uint32_t kvh = qh / gqa;
    const uint32_t q_dim = q_heads * kHeadDim;
    const uint32_t kv_dim = kv_heads * kHeadDim;

    const int64_t prefix_len = *prefix_len_dev;
    const int64_t q_pos = prefix_len + (int64_t)qi;
    int64_t k_min = 0;
    if (sliding_window > 0u) {
        const int64_t w_lo = q_pos - (int64_t)(sliding_window - 1u);
        if (w_lo > k_min) k_min = w_lo;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min) k_min = r_lo;
    const int64_t ctx_count = (prefix_len > k_min) ? (prefix_len - k_min) : 0;
    const int64_t blk_k = is_causal ? (int64_t)(qi + 1u) : (int64_t)block_size;
    const int64_t total_k = ctx_count + blk_k;

    const uint64_t q_off = (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + lane * 4u;
    const float inv_s = rsqrtf((float)kHeadDim);
    float4 qv = load_bf16x4(q + q_off);
    qv.x *= inv_s; qv.y *= inv_s; qv.z *= inv_s; qv.w *= inv_s;

    float m_i = -INFINITY;
    float l_i = 0.0f;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint64_t head_lane_off = (uint64_t)kvh * kHeadDim + lane * 4u;

    for (int64_t t = (int64_t)warp; t < total_k; t += (int64_t)kWarps) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (t < ctx_count) {
            const int64_t slot = (k_min + t) % (int64_t)ring_slots;
            const uint64_t row_off = (uint64_t)slot * kv_dim + head_lane_off;
            k_ptr = k_ring + row_off;
            v_ptr = v_ring + row_off;
        } else {
            const int64_t bi = t - ctx_count;
            const uint64_t row_off = (uint64_t)bi * kv_dim + head_lane_off;
            k_ptr = k_blk + row_off;
            v_ptr = v_blk + row_off;
        }
        const float4 kv = load_bf16x4(k_ptr);
        const float score = warp_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
        const float4 vv = load_bf16x4(v_ptr);
        acc.x = fmaf(acc.x, alpha, p * vv.x);
        acc.y = fmaf(acc.y, alpha, p * vv.y);
        acc.z = fmaf(acc.z, alpha, p * vv.z);
        acc.w = fmaf(acc.w, alpha, p * vv.w);
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float4 sm_acc[kWarps * 32u];

    if (lane == 0u) {
        sm_m[warp] = m_i;
        sm_l[warp] = l_i;
    }
    sm_acc[warp * 32u + lane] = acc;
    __syncthreads();

    if (warp == 0u) {
        const float m_all = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float l_all = 0.0f;
        float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (uint32_t w = 0; w < kWarps; ++w) {
            const float lw = sm_l[w];
            if (lw > 0.0f) {
                const float ws = expf(sm_m[w] - m_all);
                l_all = fmaf(lw, ws, l_all);
                const float4 aw = sm_acc[w * 32u + lane];
                tot.x = fmaf(aw.x, ws, tot.x);
                tot.y = fmaf(aw.y, ws, tot.y);
                tot.z = fmaf(aw.z, ws, tot.z);
                tot.w = fmaf(aw.w, ws, tot.w);
            }
        }
        const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        tot.x *= inv; tot.y *= inv; tot.z *= inv; tot.w *= inv;
        store_bf16x4(out + q_off, tot);
    }
}

/* Multi-session Shared-KV Block Attention (d=128): blockIdx.z = session s in [0, B). */
__global__ void __launch_bounds__(256)
dflash2_block_attention_d128_gqa4x2_batch_kernel(
    const __nv_bfloat16* __restrict__ q_all,
    const __nv_bfloat16* __restrict__ k_blk_all,
    const __nv_bfloat16* __restrict__ v_blk_all,
    const __nv_bfloat16* __restrict__ k_ring_layer0,
    const __nv_bfloat16* __restrict__ v_ring_layer0,
    size_t session_kv_ring_elems,
    __nv_bfloat16* __restrict__ out_all,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    const int64_t* __restrict__ prefix_len_arr,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal)
{
    constexpr uint32_t kHeadDim = 128u;
    constexpr uint32_t kWarps = 8u;
    constexpr uint32_t kPairs = 8u;

    const uint32_t qh_base = blockIdx.x * 4u;
    const uint32_t qi_base = blockIdx.y * 2u;
    const uint32_t sess    = blockIdx.z;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa = q_heads / kv_heads;
    const uint32_t kvh = qh_base / gqa;
    const uint32_t q_dim = q_heads * kHeadDim;
    const uint32_t kv_dim = kv_heads * kHeadDim;

    const __nv_bfloat16* q      = q_all     + (uint64_t)sess * block_size * q_dim;
    const __nv_bfloat16* k_blk  = k_blk_all + (uint64_t)sess * block_size * kv_dim;
    const __nv_bfloat16* v_blk  = v_blk_all + (uint64_t)sess * block_size * kv_dim;
    const __nv_bfloat16* k_ring = k_ring_layer0 + (uint64_t)sess * session_kv_ring_elems;
    const __nv_bfloat16* v_ring = v_ring_layer0 + (uint64_t)sess * session_kv_ring_elems;
    __nv_bfloat16* out          = out_all   + (uint64_t)sess * block_size * q_dim;

    const int64_t prefix_len = prefix_len_arr[sess];
    const int64_t q_pos0 = prefix_len + (int64_t)qi_base;
    const int64_t q_pos1 = q_pos0 + 1;
    int64_t k_min0 = 0, k_min1 = 0;
    if (sliding_window > 0u) {
        const int64_t w0 = q_pos0 - (int64_t)(sliding_window - 1u);
        const int64_t w1 = q_pos1 - (int64_t)(sliding_window - 1u);
        if (w0 > k_min0) k_min0 = w0;
        if (w1 > k_min1) k_min1 = w1;
    }
    const int64_t r_lo = prefix_len - (int64_t)ring_slots;
    if (r_lo > k_min0) k_min0 = r_lo;
    if (r_lo > k_min1) k_min1 = r_lo;

    const int64_t ctx_count = (prefix_len > k_min0) ? (prefix_len - k_min0) : 0;
    const int64_t blk_k0 = is_causal ? (int64_t)(qi_base + 1u) : (int64_t)block_size;
    const int64_t blk_k1 = is_causal ? (int64_t)(qi_base + 2u) : (int64_t)block_size;
    const int64_t total_k = ctx_count + blk_k1;
    const int64_t ctx_skip1 = (k_min1 > k_min0) ? (k_min1 - k_min0) : 0;

    const float inv_s = rsqrtf((float)kHeadDim);
    auto load_q = [&](uint32_t qi, uint32_t qh) -> float4 {
        float4 v = load_bf16x4(q + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + lane * 4u);
        v.x *= inv_s; v.y *= inv_s; v.z *= inv_s; v.w *= inv_s;
        return v;
    };
    const float4 q00 = load_q(qi_base,      qh_base + 0u);
    const float4 q01 = load_q(qi_base,      qh_base + 1u);
    const float4 q02 = load_q(qi_base,      qh_base + 2u);
    const float4 q03 = load_q(qi_base,      qh_base + 3u);
    const float4 q10 = load_q(qi_base + 1u, qh_base + 0u);
    const float4 q11 = load_q(qi_base + 1u, qh_base + 1u);
    const float4 q12 = load_q(qi_base + 1u, qh_base + 2u);
    const float4 q13 = load_q(qi_base + 1u, qh_base + 3u);

    float m00 = -INFINITY, m01 = -INFINITY, m02 = -INFINITY, m03 = -INFINITY;
    float m10 = -INFINITY, m11 = -INFINITY, m12 = -INFINITY, m13 = -INFINITY;
    float l00 = 0.0f, l01 = 0.0f, l02 = 0.0f, l03 = 0.0f;
    float l10 = 0.0f, l11 = 0.0f, l12 = 0.0f, l13 = 0.0f;
    float4 a00 = make_float4(0,0,0,0), a01 = make_float4(0,0,0,0), a02 = make_float4(0,0,0,0), a03 = make_float4(0,0,0,0);
    float4 a10 = make_float4(0,0,0,0), a11 = make_float4(0,0,0,0), a12 = make_float4(0,0,0,0), a13 = make_float4(0,0,0,0);

    const uint64_t head_lane_off = (uint64_t)kvh * kHeadDim + lane * 4u;
    auto step_pair = [&](const float4& qv, const float4& kv, const float4& vv,
                         float& m_i, float& l_i, float4& acc) {
        const float score = warp_sum(fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w))));
        const float m_new = fmaxf(m_i, score);
        const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        const float p = expf(score - m_new);
        l_i = fmaf(l_i, alpha, p);
        m_i = m_new;
        acc.x = fmaf(acc.x, alpha, p * vv.x);
        acc.y = fmaf(acc.y, alpha, p * vv.y);
        acc.z = fmaf(acc.z, alpha, p * vv.z);
        acc.w = fmaf(acc.w, alpha, p * vv.w);
    };

    for (int64_t t = (int64_t)warp; t < total_k; t += (int64_t)kWarps) {
        const __nv_bfloat16* k_ptr = nullptr;
        const __nv_bfloat16* v_ptr = nullptr;
        if (t < ctx_count) {
            const int64_t slot = (k_min0 + t) % (int64_t)ring_slots;
            const uint64_t row_off = (uint64_t)slot * kv_dim + head_lane_off;
            k_ptr = k_ring + row_off;
            v_ptr = v_ring + row_off;
        } else {
            const int64_t bi = t - ctx_count;
            const uint64_t row_off = (uint64_t)bi * kv_dim + head_lane_off;
            k_ptr = k_blk + row_off;
            v_ptr = v_blk + row_off;
        }
        const float4 kv = load_bf16x4(k_ptr);
        const float4 vv = load_bf16x4(v_ptr);
        if (t < ctx_count + blk_k0) {
            step_pair(q00, kv, vv, m00, l00, a00);
            step_pair(q01, kv, vv, m01, l01, a01);
            step_pair(q02, kv, vv, m02, l02, a02);
            step_pair(q03, kv, vv, m03, l03, a03);
        }
        if (t >= ctx_skip1) {
            step_pair(q10, kv, vv, m10, l10, a10);
            step_pair(q11, kv, vv, m11, l11, a11);
            step_pair(q12, kv, vv, m12, l12, a12);
            step_pair(q13, kv, vv, m13, l13, a13);
        }
    }

    __shared__ float  sm_m[kPairs][kWarps];
    __shared__ float  sm_l[kPairs][kWarps];
    __shared__ float4 sm_acc[kPairs][kWarps * 32u];

    auto save_pair = [&](uint32_t pi, float m_i, float l_i, float4 acc) {
        if (lane == 0u) { sm_m[pi][warp] = m_i; sm_l[pi][warp] = l_i; }
        sm_acc[pi][warp * 32u + lane] = acc;
    };
    save_pair(0u, m00, l00, a00); save_pair(1u, m01, l01, a01);
    save_pair(2u, m02, l02, a02); save_pair(3u, m03, l03, a03);
    save_pair(4u, m10, l10, a10); save_pair(5u, m11, l11, a11);
    save_pair(6u, m12, l12, a12); save_pair(7u, m13, l13, a13);
    __syncthreads();

    const uint32_t pi = warp;
    const uint32_t qi = qi_base + (pi >> 2);
    const uint32_t qh = qh_base + (pi & 3u);
    float m_all = sm_m[pi][0];
    #pragma unroll
    for (uint32_t w = 1u; w < kWarps; ++w) m_all = fmaxf(m_all, sm_m[pi][w]);
    float l_all = 0.0f;
    float4 tot = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    #pragma unroll
    for (uint32_t w = 0u; w < kWarps; ++w) {
        const float lw = sm_l[pi][w];
        if (lw > 0.0f) {
            const float ws = expf(sm_m[pi][w] - m_all);
            l_all = fmaf(lw, ws, l_all);
            const float4 aw = sm_acc[pi][w * 32u + lane];
            tot.x = fmaf(aw.x, ws, tot.x);
            tot.y = fmaf(aw.y, ws, tot.y);
            tot.z = fmaf(aw.z, ws, tot.z);
            tot.w = fmaf(aw.w, ws, tot.w);
        }
    }
    const float inv = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
    tot.x *= inv; tot.y *= inv; tot.z *= inv; tot.w *= inv;
    store_bf16x4(out + (uint64_t)qi * q_dim + (uint64_t)qh * kHeadDim + lane * 4u, tot);
}

__global__ void __launch_bounds__(256)
dflash2_swiglu_stacked_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    uint32_t rows, uint32_t inter)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)rows * inter;
    if (idx >= total) return;
    const uint32_t r = (uint32_t)(idx / inter);
    const uint32_t c = (uint32_t)(idx % inter);
    const __nv_bfloat16* row_ptr = gate_up + (uint64_t)r * (2u * inter);
    const float g = __bfloat162float(row_ptr[c]);
    const float u = __bfloat162float(row_ptr[inter + c]);
    out[idx] = __float2bfloat16_rn(dev_silu(g) * u);
}

/* Fast multi-row BF16 GEMV for T <= 8 (4 warps/CTA, 1 warp/row, uint4 streaming loads) */
template <uint32_t T_MAX>
__global__ void __launch_bounds__(128)
dflash2_gemv_bf16_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    if (n >= N) return;

    const uint64_t pol = l2_evict_first_policy();
    const uint32_t K8 = K >> 3;
    const uint4* w_row = (const uint4*)(w + (uint64_t)n * K);

    float acc[T_MAX];
    #pragma unroll
    for (uint32_t t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (uint32_t k8 = lane; k8 < K8; k8 += 32u) {
        const uint4 wv = ld_evict_first_u4(w_row + k8, pol);
        const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
        const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
        const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
        const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
        #pragma unroll
        for (uint32_t t = 0; t < T_MAX; ++t) {
            if (t < T) {
                const uint4 xv = ((const uint4*)(x + (uint64_t)t * K))[k8];
                float p = fmaf(w0, bf16x2_lo_f32(xv.x),
                          fmaf(w1, bf16x2_hi_f32(xv.x),
                          fmaf(w2, bf16x2_lo_f32(xv.y),
                          fmaf(w3, bf16x2_hi_f32(xv.y),
                          fmaf(w4, bf16x2_lo_f32(xv.z),
                          fmaf(w5, bf16x2_hi_f32(xv.z),
                          fmaf(w6, bf16x2_lo_f32(xv.w),
                               w7 * bf16x2_hi_f32(xv.w))))))));
                acc[t] += p;
            }
        }
    }

    #pragma unroll
    for (uint32_t t = 0; t < T_MAX; ++t) {
        if (t < T) {
            const float s = warp_sum(acc[t]);
            if (lane == 0u) out[(uint64_t)t * N + n] = __float2bfloat16_rn(s);
        }
    }
}

/* Fast multi-row FP8_ROW GEMV for T <= 8 (4 warps/CTA, 1 warp/row, uint4=16 FP8 weights) */
template <uint32_t T_MAX>
__global__ void __launch_bounds__(128)
dflash2_gemv_fp8_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n = blockIdx.x * 4u + warp;
    const uint32_t t0 = blockIdx.y * T_MAX;
    if (n >= N || t0 >= T) return;
    const uint32_t nt = min(T_MAX, T - t0);
    x   += (uint64_t)t0 * K;
    out += (uint64_t)t0 * N;

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t K16 = K >> 4;
    const uint4* w_row = (const uint4*)(w + (uint64_t)n * K);

    float acc[T_MAX];
    #pragma unroll
    for (uint32_t t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

    for (uint32_t k16 = lane; k16 < K16; k16 += 32u) {
        const uint4 wv = evict ? ld_evict_first_u4(w_row + k16, pol) : w_row[k16];
        const float4 fw0 = e4m3x4_to_f32x4(wv.x);
        const float4 fw1 = e4m3x4_to_f32x4(wv.y);
        const float4 fw2 = e4m3x4_to_f32x4(wv.z);
        const float4 fw3 = e4m3x4_to_f32x4(wv.w);
        #pragma unroll
        for (uint32_t t = 0; t < T_MAX; ++t) {
            if (t < nt) {
                const uint4* xp = (const uint4*)(x + (uint64_t)t * K) + (k16 << 1);
                const uint4 xa = xp[0];
                const uint4 xb = xp[1];
                float p = fmaf(fw0.x, bf16x2_lo_f32(xa.x),
                          fmaf(fw0.y, bf16x2_hi_f32(xa.x),
                          fmaf(fw0.z, bf16x2_lo_f32(xa.y),
                          fmaf(fw0.w, bf16x2_hi_f32(xa.y),
                          fmaf(fw1.x, bf16x2_lo_f32(xa.z),
                          fmaf(fw1.y, bf16x2_hi_f32(xa.z),
                          fmaf(fw1.z, bf16x2_lo_f32(xa.w),
                               fw1.w * bf16x2_hi_f32(xa.w))))))));
                p = fmaf(fw2.x, bf16x2_lo_f32(xb.x),
                    fmaf(fw2.y, bf16x2_hi_f32(xb.x),
                    fmaf(fw2.z, bf16x2_lo_f32(xb.y),
                    fmaf(fw2.w, bf16x2_hi_f32(xb.y),
                    fmaf(fw3.x, bf16x2_lo_f32(xb.z),
                    fmaf(fw3.y, bf16x2_hi_f32(xb.z),
                    fmaf(fw3.z, bf16x2_lo_f32(xb.w),
                    fmaf(fw3.w, bf16x2_hi_f32(xb.w), p))))))));
                acc[t] += p;
            }
        }
    }

    const float sc = scales[n];
    #pragma unroll
    for (uint32_t t = 0; t < T_MAX; ++t) {
        if (t < nt) {
            const float s = warp_sum(acc[t]) * sc;
            if (lane == 0u) out[(uint64_t)t * N + n] = __float2bfloat16_rn(s);
        }
    }
}

/* SM121 Native BF16 Tensor-Core FP8_ROW GEMV (m16n8k16, K % 128 == 0, 2D-grid L2-hot for T <= 32!)
 * 4 K-warps x 16 rows/CTA, 256-bit streaming FP8 loads, hardware cvt.rn.bf16x2.e4m3x2,
 * ZERO __syncthreads() in K-loop! Cuts conv_proj & selector_proj 2.5x-5x vs SIMT FP8 GEMV. */
__device__ __forceinline__ void df2_fp8_mma_step4(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t w0, uint32_t w1,
    const uint2 (&s_x)[8][33], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0, a2, a1, a3;
    e4m3x4_to_bf16x2x2_sm121(w0, a0, a2);
    e4m3x4_to_bf16x2x2_sm121(w1, a1, a3);
    const uint2 xv = s_x[g][t * 8u + p];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
}

/* 8-row/CTA FP8_ROW TC GEMV for small-N projections (conv_proj N=512 -> 64 CTAs, selector_proj N=256 -> 32 CTAs):
 * Doubles SM occupancy on 48-SM GB10 vs 16-row/CTA, 128-bit uint4 s_x loads + union SMEM! */
__global__ void __launch_bounds__(128)
dflash2_fp8_gemv_tc_n8_kw4_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[4][8][33];   /* 8.4 KiB */
        float s_red[4][8][8];  /* 1.0 KiB */
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 8u;
    const uint32_t r0 = r_base + g;
    const bool valid_r0 = (r0 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
        }
        if (k0 == kw * 128u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][c]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        auto step4_n8 = [&](uint32_t w0, uint32_t p) {
            uint32_t a0, a2;
            e4m3x4_to_bf16x2x2_sm121(w0, a0, a2);
            const uint2 xv = sm.s_x[kw][g][t * 8u + p];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, 0u, a2, 0u, xv.x, xv.y);
        };
        step4_n8(w0a.x, 0u); step4_n8(w0a.y, 1u); step4_n8(w0a.z, 2u); step4_n8(w0a.w, 3u);
        step4_n8(w0b.x, 4u); step4_n8(w0b.y, 5u); step4_n8(w0b.z, 6u); step4_n8(w0b.w, 7u);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]      = d0;
    sm.s_red[kw][g][2u * t + 1u] = d1;
    __syncthreads();
    df2_pdl_trigger();

    if (tid < 64u) {
        const uint32_t r_loc = tid >> 3;
        const uint32_t tok   = tid & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                              sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Track 36B: Wave-Balanced Full-MMA FP8_ROW Split-K=3 SM121 BF16-TC GEMV (16 rows/CTA, K_WARPS=2, 64 threads):
 * - N=512 (conv_proj): dim3(32, 3) = 96 CTAs (2.00 exact waves on 48-SM GB10, 0 wasted MMA lanes!)
 * - N=256 (selector_proj): dim3(16, 3) = 48 CTAs (1.00 exact wave on 48-SM GB10!)
 * - Deterministic last-CTA ascending merge via __threadfence() + atomicAdd + __ldcg (ZERO PDL, CUDA-Graph safe). */
__global__ void __launch_bounds__(64)
dflash2_fp8_gemv_tc_n16_splitk3_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,      /* [3, N_blocks, 16, 8] */
    uint32_t* __restrict__ split_cnt,   /* [N_blocks], zero-initialized */
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[2][8][33];   /* 4.2 KiB */
        float s_red[2][16][8]; /* 1.0 KiB */
    } sm;
    __shared__ uint32_t s_is_last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t nb    = blockIdx.x;
    const uint32_t sp    = blockIdx.y; /* 0..2 */
    const uint32_t n_blk = gridDim.x;

    const uint32_t r_base   = nb * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    const uint32_t k_tiles = K >> 7; /* K / 128 */
    const uint32_t kt_lo   = (sp * k_tiles) / 3u;
    const uint32_t kt_hi   = ((sp + 1u) * k_tiles) / 3u;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t kt = kt_lo + kw; kt < kt_hi; kt += 2u) {
        const uint32_t k0     = kt << 7;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = (idx & 15u) << 1;
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][c]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][c + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, sm.s_x[kw], g, t, 0u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, sm.s_x[kw], g, t, 1u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, sm.s_x[kw], g, t, 2u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, sm.s_x[kw], g, t, 3u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, sm.s_x[kw], g, t, 4u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, sm.s_x[kw], g, t, 5u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, sm.s_x[kw], g, t, 6u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, sm.s_x[kw], g, t, 7u);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]            = d0;
    sm.s_red[kw][g][2u * t + 1u]       = d1;
    sm.s_red[kw][g + 8u][2u * t]       = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u]  = d3;
    __syncthreads();

    const uint64_t sp_stride = (uint64_t)n_blk * 128u;
    const uint64_t my_base   = (uint64_t)sp * sp_stride + (uint64_t)nb * 128u;
    #pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t idx   = tid + j * 64u;
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        split_buf[my_base + idx] = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
    }

    __threadfence();
    __syncthreads();
    if (tid == 0u) {
        const uint32_t done = atomicAdd(&split_cnt[nb], 1u) + 1u;
        s_is_last = (done == 3u) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0u) split_cnt[nb] = 0u;

    #pragma unroll
    for (uint32_t j = 0u; j < 2u; ++j) {
        const uint32_t idx   = tid + j * 64u;
        const uint32_t r_loc = idx >> 3;
        const uint32_t tok   = idx & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = __ldcg(&split_buf[0ull * sp_stride + (uint64_t)nb * 128u + idx]) +
                              __ldcg(&split_buf[1ull * sp_stride + (uint64_t)nb * 128u + idx]) +
                              __ldcg(&split_buf[2ull * sp_stride + (uint64_t)nb * 128u + idx]);
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Track 41D: Wave-Balanced Split-K Batched FP8_ROW SM121 BF16-TC GEMM for small-N (N<=512, K%256==0, T<=32):
 * - N=512 (conv_proj): dim3(32, 4) = 128 CTAs vs 32 CTAs (4x SM utilization, exact 2 K256 tiles/split!).
 * - N=256 (selector_proj): dim3(16, 4) = 64 CTAs vs 16 CTAs (4x SM utilization, exact 2 K256 tiles/split!).
 * - Deterministic last-CTA ascending merge via __threadfence() + atomicAdd + __ldcg (ZERO PDL, CUDA-Graph safe). */
template <int M_TILES>
__global__ void __launch_bounds__(128)
dflash2_fp8_gemv_tc_batch_n16_splitk_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,      /* [split_k, n_blk, 16, M_MAX] */
    uint32_t* __restrict__ split_cnt,   /* [n_blk], zero-initialized */
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K, uint32_t split_k)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[M_MAX][65];
        float s_red[4][16][M_MAX];
    } sm;
    __shared__ uint32_t s_is_last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t nb    = blockIdx.x;
    const uint32_t sp    = blockIdx.y;
    const uint32_t n_blk = gridDim.x;

    const uint32_t r_base = nb * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint32_t n_kt  = K >> 8;
    const uint32_t kt_lo = (sp * n_kt) / split_k;
    const uint32_t kt_hi = ((sp + 1u) * n_kt) / split_k;
    const uint64_t pol   = l2_evict_first_policy();

    for (uint32_t kt = kt_lo; kt < kt_hi; ++kt) {
        const uint32_t k0     = kt << 8;
        const uint32_t k_lane = k0 + kw * 64u + t * 16u;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) w0 = ld_evict_first_u4((const uint4*)(w_data + (uint64_t)r0 * K + k_lane), pol);
        if (valid_r1) w1 = ld_evict_first_u4((const uint4*)(w_data + (uint64_t)r1 * K + k_lane), pol);

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();

        const uint32_t w0_arr[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1_arr[4] = {w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[p], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[p], a1, a3);
            const uint32_t c  = kw * 16u + t * 4u + p;
            const uint32_t cs = c ^ ((c & 48u) >> 2);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint2 xv = sm.s_x[(uint32_t)mt * 8u + g][cs];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        sm.s_red[kw][g][tok0]      = d[mt][0];
        sm.s_red[kw][g][tok1]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0] = d[mt][2];
        sm.s_red[kw][g + 8u][tok1] = d[mt][3];
    }
    __syncthreads();

    constexpr uint32_t kBlkElems = 16u * (uint32_t)M_MAX;
    const uint64_t sp_stride = (uint64_t)n_blk * kBlkElems;
    const uint64_t my_base   = (uint64_t)sp * sp_stride + (uint64_t)nb * kBlkElems;
    for (uint32_t idx = tid; idx < kBlkElems; idx += 128u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        split_buf[my_base + idx] = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                                   sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok];
    }

    __syncthreads();
    __threadfence();
    if (tid == 0u) {
        const uint32_t done = atomicAdd(&split_cnt[nb], 1u) + 1u;
        s_is_last = (done == split_k) ? 1u : 0u;
    }
    __syncthreads();
    if (!s_is_last) return;
    if (tid == 0u) split_cnt[nb] = 0u;

    for (uint32_t idx = tid; idx < kBlkElems; idx += 128u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            float sum = 0.0f;
            for (uint32_t s = 0u; s < split_k; ++s) {
                sum += __ldcg(&split_buf[(uint64_t)s * sp_stride + (uint64_t)nb * kBlkElems + idx]);
            }
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Weight-Shared Batched FP8_ROW SM121 BF16-TC GEMM for T <= 32 (M_TILES in {2, 3, 4}, K % 256 == 0):
 * Reads FP8 weights ONCE across all B*8 rows (eliminates 4x redundant DRAM reads on c4 conv_proj/selector/fc!),
 * 16 rows/CTA x 4 K-warps (32 CTAs for conv_proj N=512, 128 CTAs for fc N=2048), 128-bit uint4 s_x loads,
 * union SMEM (16.6 KiB -> 6 blocks/SM)! */
template <int M_TILES>
__global__ void __launch_bounds__(128)
dflash2_fp8_gemv_tc_batch_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[M_MAX][65];
        float s_red[4][16][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + kw * 64u + t * 16u;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) w0 = ld_evict_first_u4((const uint4*)(w_data + (uint64_t)r0 * K + k_lane), pol);
        if (valid_r1) w1 = ld_evict_first_u4((const uint4*)(w_data + (uint64_t)r1 * K + k_lane), pol);
        if (k0 == 0u) df2_pdl_wait();

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();

        const uint32_t w0_arr[4] = {w0.x, w0.y, w0.z, w0.w};
        const uint32_t w1_arr[4] = {w1.x, w1.y, w1.z, w1.w};
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[p], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[p], a1, a3);
            const uint32_t c  = kw * 16u + t * 4u + p;
            const uint32_t cs = c ^ ((c & 48u) >> 2);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint2 xv = sm.s_x[(uint32_t)mt * 8u + g][cs];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        sm.s_red[kw][g][tok0]      = d[mt][0];
        sm.s_red[kw][g][tok1]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0] = d[mt][2];
        sm.s_red[kw][g + 8u][tok1] = d[mt][3];
    }
    __syncthreads();
    df2_pdl_trigger();

    for (uint32_t idx = tid; idx < 16u * (uint32_t)M_MAX; idx += 128u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                              sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Sprint 32C: 256-bit L2::evict_first Weight-Shared Batched FP8_ROW SM121 BF16-TC GEMM (N_WARPS=2, K_WARPS=2,
 * 32 rows/CTA, K_TILE=256, 9.2 KiB SMEM for M_TILES=2 -> +7.4% faster on DFlash2 fc [2048,10240], ZERO PDL!). */
template <int M_TILES>
__global__ void __launch_bounds__(128, 6)
dflash2_fp8_gemv_tc_batch_n32_256b_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[M_MAX][64];
        float s_red[2][32][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t nw   = warp & 1u;
    const uint32_t kw   = warp >> 1;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + kw * 128u + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(w_data + (uint64_t)r0 * K + k_lane, pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(w_data + (uint64_t)r1 * K + k_lane, pol, w1a, w1b);

        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs0 = c ^ ((c & 48u) >> 2) ^ (tok & 3u);
            const uint32_t cs1 = (c + 1u) ^ (((c + 1u) & 48u) >> 2) ^ (tok & 3u);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[tok][cs0] = make_uint2(xv.x, xv.y);
            sm.s_x[tok][cs1] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();

        const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
        const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
        const uint32_t c_warp = kw * 32u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t a0, a2, a1, a3;
            e4m3x4_to_bf16x2x2_sm121(w0_arr[p], a0, a2);
            e4m3x4_to_bf16x2x2_sm121(w1_arr[p], a1, a3);
            const uint32_t c = c_warp + t * 8u + p;
            const uint32_t cs_b = c ^ ((c & 48u) >> 2);
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const uint32_t tok = (uint32_t)mt * 8u + g;
                const uint2 xv = sm.s_x[tok][cs_b ^ (tok & 3u)];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
            }
        }
        __syncthreads();
    }

    const uint32_t r0_loc = nw * 16u + g;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        sm.s_red[kw][r0_loc][tok0]      = d[mt][0];
        sm.s_red[kw][r0_loc][tok1]      = d[mt][1];
        sm.s_red[kw][r0_loc + 8u][tok0] = d[mt][2];
        sm.s_red[kw][r0_loc + 8u][tok1] = d[mt][3];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 32u * (uint32_t)M_MAX; idx += 128u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

template <uint32_t K_WARPS>
__global__ void __launch_bounds__(K_WARPS * 32u)
dflash2_fp8_gemv_tc_kw_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ uint2 s_x[K_WARPS][8][33];   /* 8.4 KiB (K_WARPS=4) or 16.9 KiB (K_WARPS=8) */
    __shared__ float s_red[K_WARPS][16][8]; /* 2.0 KiB or 4.1 KiB */

    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x   += (uint64_t)t0 * K;
    out += (uint64_t)t0 * N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 128u; k0 < K; k0 += K_WARPS * 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p0, pol, w0a, w0b);
            else       ld_stream_256b_u8(p0, w0a, w0b);
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * K + k_lane;
            if (evict) ld_evict_first_256b_u8(p1, pol, w1a, w1b);
            else       ld_stream_256b_u8(p1, w1a, w1b);
        }
        if (k0 == kw * 128u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = idx & 31u;
            s_x[kw][tok][c] = (tok < nt)
                ? *(const uint2*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncwarp();
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        df2_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    s_red[kw][g][2u * t]           = d0;
    s_red[kw][g][2u * t + 1u]      = d1;
    s_red[kw][g + 8u][2u * t]      = d2;
    s_red[kw][g + 8u][2u * t + 1u] = d3;
    __syncthreads();
    df2_pdl_trigger();

    if (tid < 128u) {
        const uint32_t r_loc = tid >> 3;
        const uint32_t tok   = tid & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nt) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < K_WARPS; ++w) sum += s_red[w][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* ============================================================================
 * SM121 Native BF16 Tensor-Core Drafter Kernels (m16n8k16, T <= 8, K % 256 == 0)
 * Zero local-memory spills, 256-bit streaming weight loads, zero hi/lo split!
 * ============================================================================ */

__device__ __forceinline__ void df2_nvfp4_mma_step8(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint2 (&s_x)[8][65], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t c0  = t * 16u + p * 2u;
    const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
    const uint32_t c1  = c0 + 1u;
    const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
    const uint2 xv0 = s_x[g][cs0];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
    const uint2 xv1 = s_x[g][cs1];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
}

__device__ __forceinline__ void df2_nvfp4_mma_tile256(
    float& d0, float& d1, float& d2, float& d3,
    const uint4& q0a, const uint4& q0b, uint32_t s0_u32,
    const uint4& q1a, const uint4& q1b, uint32_t s1_u32,
    const uint2 (&s_x)[8][65], uint32_t g, uint32_t t)
{
    uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
    e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
    e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0a.x, q1a.x, s0a, s1a, s_x, g, t, 0u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0a.y, q1a.y, s0a, s1a, s_x, g, t, 1u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0a.z, q1a.z, s0b, s1b, s_x, g, t, 2u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0a.w, q1a.w, s0b, s1b, s_x, g, t, 3u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0b.x, q1b.x, s0c, s1c, s_x, g, t, 4u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0b.y, q1b.y, s0c, s1c, s_x, g, t, 5u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0b.z, q1b.z, s0d, s1d, s_x, g, t, 6u);
    df2_nvfp4_mma_step8(d0, d1, d2, d3, q0b.w, q1b.w, s0d, s1d, s_x, g, t, 7u);
}

/* 8-row/CTA NVFP4 SM121 BF16-TC GEMV for small-N projections (conv_proj N=512 -> 64 CTAs, selector N=256 -> 32 CTAs):
 * Doubles SM occupancy on 48-SM GB10 vs 16-row/CTA, 128-bit s_x loads, union SMEM (16.6 KiB -> 6 blocks/SM)! */
__global__ void __launch_bounds__(128)
dflash2_nvfp4_gemv_tc_n8_kw4_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[4][8][65];
        float s_red[4][8][8];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 8u;
    const uint32_t r0 = r_base + g;
    const bool valid_r0 = (r0 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 1024u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (k0 == kw * 256u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        uint32_t s0a, s0b, s0c, s0d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        const uint32_t q_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
        const uint32_t s_arr[4] = {s0a, s0b, s0c, s0d};
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q_arr[p], s_arr[p >> 1], a0_0, a2_0, a0_1, a2_1);
            const uint32_t c0  = t * 16u + p * 2u;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
            const uint2 xv0 = sm.s_x[kw][g][cs0];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, 0u, a2_0, 0u, xv0.x, xv0.y);
            const uint2 xv1 = sm.s_x[kw][g][cs0 + 1u];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, 0u, a2_1, 0u, xv1.x, xv1.y);
        }
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]      = d0;
    sm.s_red[kw][g][2u * t + 1u] = d1;
    __syncthreads();
    df2_pdl_trigger();

    if (tid < 64u) {
        const uint32_t r_loc = tid >> 3;
        const uint32_t tok   = tid & 7u;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                              sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Sprint 32C: 8-row/CTA K_WARPS=2 (64 threads, 8 KiB SMEM, 256 CTAs for N=2048 -> +8.8% on o_proj [2048,2048]!) */
__global__ void __launch_bounds__(64)
dflash2_nvfp4_gemv_tc_n8_kw2_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[2][8][64];
        float s_red[2][8][8];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 8u;
    const uint32_t r0 = r_base + g;
    const bool valid_r0 = (r0 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        uint32_t s0a, s0b, s0c, s0d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        const uint32_t q_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
        const uint32_t s_arr[4] = {s0a, s0b, s0c, s0d};
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q_arr[p], s_arr[p >> 1], a0_0, a2_0, a0_1, a2_1);
            const uint32_t c0  = t * 16u + p * 2u;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
            const uint2 xv0 = sm.s_x[kw][g][cs0];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, 0u, a2_0, 0u, xv0.x, xv0.y);
            const uint2 xv1 = sm.s_x[kw][g][cs0 + 1u];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, 0u, a2_1, 0u, xv1.x, xv1.y);
        }
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]      = d0;
    sm.s_red[kw][g][2u * t + 1u] = d1;
    __syncthreads();

    const uint32_t r_loc = tid >> 3;
    const uint32_t tok   = tid & 7u;
    const uint32_t r     = r_base + r_loc;
    if (r < N && tok < T) {
        const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
        out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
    }
}

/* NVFP4 SM121 BF16-TC GEMV (K_WARPS=4, N_WARPS=1 -> 16 rows/CTA, union SMEM 16.6 KiB, 128-bit s_x loads!) */
__global__ void __launch_bounds__(128)
dflash2_nvfp4_gemv_tc_kw4_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[4][8][65];
        float s_red[4][16][8];
    } sm;

    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x   += (uint64_t)t0 * K;
    out += (uint64_t)t0 * N;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 1024u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p0, pol, q0a, q0b);
            else       ld_stream_256b_u8(p0, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p1, pol, q1a, q1b);
            else       ld_stream_256b_u8(p1, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        if (k0 == kw * 256u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < nt)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]          = d0;
    sm.s_red[kw][g][2u * t + 1u]     = d1;
    sm.s_red[kw][g + 8u][2u * t]     = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u]= d3;
    __syncthreads();
    df2_pdl_trigger();

    const uint32_t r_loc = tid >> 3;
    const uint32_t tok   = tid & 7u;
    const uint32_t r     = r_base + r_loc;
    if (r < N && tok < nt) {
        const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                          sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok];
        out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
    }
}

/* Fused QKV NVFP4 SM121 BF16-TC + Split directly into d_q / d_k / d_v (K_WARPS=4 -> 160 CTAs, union SMEM!) */
__global__ void __launch_bounds__(128)
dflash2_nvfp4_qkv_split_tc_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    __shared__ union {
        uint2 s_x[4][8][65];
        float s_red[4][16][8];
    } sm;

    const uint32_t N    = q_dim + 2u * kv_dim;
    const uint32_t t0 = blockIdx.y * 8u;
    if (t0 >= T) return;
    const uint32_t nt = min(8u, T - t0);
    x     += (uint64_t)t0 * K;
    q_out += (uint64_t)t0 * q_dim;
    k_out += (uint64_t)t0 * kv_dim;
    v_out += (uint64_t)t0 * kv_dim;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 1024u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            const uint8_t* p0 = w_data + (uint64_t)r0 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p0, pol, q0a, q0b);
            else       ld_stream_256b_u8(p0, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            const uint8_t* p1 = w_data + (uint64_t)r1 * rb + (k_lane >> 1);
            if (evict) ld_evict_first_256b_u8(p1, pol, q1a, q1b);
            else       ld_stream_256b_u8(p1, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        if (k0 == kw * 256u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < nt)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]          = d0;
    sm.s_red[kw][g][2u * t + 1u]     = d1;
    sm.s_red[kw][g + 8u][2u * t]     = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u]= d3;
    __syncthreads();
    df2_pdl_trigger();

    const uint32_t r_loc = tid >> 3;
    const uint32_t tok   = tid & 7u;
    const uint32_t r     = r_base + r_loc;
    if (r < N && tok < nt) {
        const float sum = (sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok] +
                           sm.s_red[2][r_loc][tok] + sm.s_red[3][r_loc][tok]) * w_scales[r];
        const __nv_bfloat16 b = __float2bfloat16_rn(sum);
        if (r < q_dim) {
            q_out[(uint64_t)tok * q_dim + r] = b;
        } else if (r < q_dim + kv_dim) {
            k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
        } else {
            v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
        }
    }
}

/* Fused MLP Gate+Up NVFP4 SM121 BF16-TC + SwiGLU (K_WARPS=4 -> 16 rows/CTA, 384 CTAs = 8 exact waves,
 * union SMEM 16.6 KiB -> 6 blocks/SM, 128-bit s_x loads, up weights prefetched BEFORE gate MMA!). */
__global__ void __launch_bounds__(128)
dflash2_nvfp4_gate_up_swiglu_tc_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    __shared__ union {
        uint2 s_x[4][8][65];
        struct {
            float rg[4][16][8];
            float ru[4][16][8];
        } red;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;   /* 4 K-warps -> ZERO __syncthreads() in K-loop! */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const uint64_t rb = (uint64_t)(K >> 1);
    const uint64_t J  = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 1024u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sg0 = 0u, sg1 = 0u, su0 = 0u, su1 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, g0a, g0b);
            sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
            ld_evict_first_256b_u8(w_data + (uint64_t)u0 * rb + (k_lane >> 1), pol, u0a, u0b);
            su0 = ld_nc_u32(w_bscales + (uint64_t)u0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, g1a, g1b);
            sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
            ld_evict_first_256b_u8(w_data + (uint64_t)u1 * rb + (k_lane >> 1), pol, u1a, u1b);
            su1 = ld_nc_u32(w_bscales + (uint64_t)u1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256(dg0, dg1, dg2, dg3, g0a, g0b, sg0, g1a, g1b, sg1, sm.s_x[kw], g, t);
        df2_nvfp4_mma_tile256(du0, du1, du2, du3, u0a, u0b, su0, u1a, u1b, su1, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    sm.red.rg[kw][g][2u * t]          = dg0; sm.red.rg[kw][g][2u * t + 1u]      = dg1;
    sm.red.rg[kw][g + 8u][2u * t]     = dg2; sm.red.rg[kw][g + 8u][2u * t + 1u] = dg3;
    sm.red.ru[kw][g][2u * t]          = du0; sm.red.ru[kw][g][2u * t + 1u]      = du1;
    sm.red.ru[kw][g + 8u][2u * t]     = du2; sm.red.ru[kw][g + 8u][2u * t + 1u] = du3;
    __syncthreads();

    const uint32_t r_loc = tid >> 3;
    const uint32_t tok   = tid & 7u;
    const uint32_t r     = r_base + r_loc;
    if (r < inter && tok < T) {
        const float vg = (sm.red.rg[0][r_loc][tok] + sm.red.rg[1][r_loc][tok] +
                          sm.red.rg[2][r_loc][tok] + sm.red.rg[3][r_loc][tok]) * w_scales[r];
        const float vu = (sm.red.ru[0][r_loc][tok] + sm.red.ru[1][r_loc][tok] +
                          sm.red.ru[2][r_loc][tok] + sm.red.ru[3][r_loc][tok]) * w_scales[r + inter];
        mlp_mid_out[(uint64_t)tok * inter + r] = __float2bfloat16_rn(dev_silu(vg) * vu);
    }
}

/* Track 36B: Low-Register Sequential-Gate/Up NVFP4 SM121 BF16-TC + SwiGLU (<N_WARPS, K_WARPS>).
 * Loads gate -> runs gate MMA -> loads up -> runs up MMA on shared s_x, slashing register count from
 * 128 -> ~68 regs/thread (2x SM occupancy!) and SMEM 2x-4x! Zero epilogue reduction when K_WARPS==1. */
template <int N_WARPS, int K_WARPS>
__global__ void __launch_bounds__(N_WARPS * K_WARPS * 32)
dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    constexpr int N_ROWS = N_WARPS * 16;
    __shared__ union {
        uint2 s_x[K_WARPS][8][65];
        struct {
            float rg[K_WARPS][N_ROWS][8];
            float ru[K_WARPS][N_ROWS][8];
        } red;
    } sm;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t kw    = warp / (uint32_t)N_WARPS;
    const uint32_t nw    = warp % (uint32_t)N_WARPS;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t l_tid = nw * 32u + lane;

    const uint32_t r_base   = blockIdx.x * (uint32_t)N_ROWS;
    const uint32_t r0       = r_base + nw * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < inter);
    const bool     valid_r1 = (r1 < inter);
    const uint32_t u0       = r0 + inter;
    const uint32_t u1       = r1 + inter;

    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += (uint32_t)(K_WARPS * 256)) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sg0 = 0u, sg1 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, g0a, g0b);
            sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, g1a, g1b);
            sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = l_tid; idx < 8u * 32u; idx += (uint32_t)(N_WARPS * 32)) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        if constexpr (N_WARPS > 1) __syncthreads();
        else                       __syncwarp();

        df2_nvfp4_mma_tile256(dg0, dg1, dg2, dg3, g0a, g0b, sg0, g1a, g1b, sg1, sm.s_x[kw], g, t);

        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t su0 = 0u, su1 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u0 * rb + (k_lane >> 1), pol, u0a, u0b);
            su0 = ld_nc_u32(w_bscales + (uint64_t)u0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u1 * rb + (k_lane >> 1), pol, u1a, u1b);
            su1 = ld_nc_u32(w_bscales + (uint64_t)u1 * J + (k_lane >> 4));
        }
        df2_nvfp4_mma_tile256(du0, du1, du2, du3, u0a, u0b, su0, u1a, u1b, su1, sm.s_x[kw], g, t);

        if constexpr (N_WARPS > 1) __syncthreads();
        else                       __syncwarp();
    }

    if constexpr (K_WARPS == 1) {
        const float scg0 = valid_r0 ? w_scales[r0] : 0.0f;
        const float scg1 = valid_r1 ? w_scales[r1] : 0.0f;
        const float scu0 = valid_r0 ? w_scales[u0] : 0.0f;
        const float scu1 = valid_r1 ? w_scales[u1] : 0.0f;
        const uint32_t tok0 = 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        auto fast_silu = [](float v) __attribute__((always_inline)) -> float {
            return __fdividef(v, 1.0f + __expf(-v));
        };
        if (valid_r0) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r0] = __float2bfloat16_rn(fast_silu(dg0 * scg0) * (du0 * scu0));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r0] = __float2bfloat16_rn(fast_silu(dg1 * scg0) * (du1 * scu0));
        }
        if (valid_r1) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r1] = __float2bfloat16_rn(fast_silu(dg2 * scg1) * (du2 * scu1));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r1] = __float2bfloat16_rn(fast_silu(dg3 * scg1) * (du3 * scu1));
        }
    } else {
        if constexpr (N_WARPS == 1) __syncthreads();
        const uint32_t r0_loc = nw * 16u + g;
        sm.red.rg[kw][r0_loc][2u * t]          = dg0; sm.red.rg[kw][r0_loc][2u * t + 1u]      = dg1;
        sm.red.rg[kw][r0_loc + 8u][2u * t]     = dg2; sm.red.rg[kw][r0_loc + 8u][2u * t + 1u] = dg3;
        sm.red.ru[kw][r0_loc][2u * t]          = du0; sm.red.ru[kw][r0_loc][2u * t + 1u]      = du1;
        sm.red.ru[kw][r0_loc + 8u][2u * t]     = du2; sm.red.ru[kw][r0_loc + 8u][2u * t + 1u] = du3;
        __syncthreads();

        for (uint32_t idx = tid; idx < (uint32_t)(N_ROWS * 8); idx += (uint32_t)(N_WARPS * K_WARPS * 32)) {
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            const uint32_t r     = r_base + r_loc;
            if (r < inter && tok < T) {
                float vg = 0.0f, vu = 0.0f;
                #pragma unroll
                for (int w = 0; w < K_WARPS; ++w) {
                    vg += sm.red.rg[w][r_loc][tok];
                    vu += sm.red.ru[w][r_loc][tok];
                }
                vg *= w_scales[r];
                vu *= w_scales[r + inter];
                const float silu_g = __fdividef(vg, 1.0f + __expf(-vg));
                mlp_mid_out[(uint64_t)tok * inter + r] = __float2bfloat16_rn(silu_g * vu);
            }
        }
    }
}

/* Track 36B: Wave-Balanced Split-K NVFP4 SM121 BF16-TC GEMV (16 rows/CTA, K_WARPS=2, 64 threads, 8.3 KiB SMEM):
 * - down_proj [2048, 6144], K_SPLIT=3 -> 384 CTAs = 8.00 exact waves on 48-SM GB10 (eliminates 33% tail wave!)
 * - o_proj    [2048, 2048], K_SPLIT=2 -> 256 CTAs with FULL 16-row MMA (2x less x traffic vs n8_kw2!)
 * - Deterministic ascending last-CTA merge via __threadfence() + atomicAdd + __ldcg (ZERO PDL, CUDA-Graph safe). */
template <int K_SPLIT>
__global__ void __launch_bounds__(64)
dflash2_nvfp4_gemv_tc_splitk_kernel(
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_buf,      /* [K_SPLIT, N_blocks, 16, 8] */
    uint32_t* __restrict__ split_cnt,   /* [N_blocks], zero-initialized */
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[2][8][65];   /* 8.3 KiB */
        float s_red[2][16][8]; /* 1.0 KiB */
    } sm;
    __shared__ uint32_t s_is_last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t nb    = blockIdx.x;
    const uint32_t sp    = blockIdx.y;
    const uint32_t n_blk = gridDim.x;

    const uint32_t r_base   = nb * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    const uint32_t k_tiles = K >> 8; /* K / 256 */
    const uint32_t kt_lo   = (sp * k_tiles) / (uint32_t)K_SPLIT;
    const uint32_t kt_hi   = ((sp + 1u) * k_tiles) / (uint32_t)K_SPLIT;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t kt = kt_lo + kw; kt < kt_hi; kt += 2u) {
        const uint32_t k0     = kt << 8;
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]            = d0;
    sm.s_red[kw][g][2u * t + 1u]       = d1;
    sm.s_red[kw][g + 8u][2u * t]       = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u]  = d3;
    __syncthreads();

    if constexpr (K_SPLIT == 1) {
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            const uint32_t r     = r_base + r_loc;
            if (r < N && tok < T) {
                const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
                out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
            }
        }
    } else {
        const uint64_t sp_stride = (uint64_t)n_blk * 128u;
        const uint64_t my_base   = (uint64_t)sp * sp_stride + (uint64_t)nb * 128u;
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            split_buf[my_base + idx] = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t done = atomicAdd(&split_cnt[nb], 1u) + 1u;
            s_is_last = (done == (uint32_t)K_SPLIT) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;
        if (tid == 0u) split_cnt[nb] = 0u;

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            const uint32_t r     = r_base + r_loc;
            if (r < N && tok < T) {
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < K_SPLIT; ++s) {
                    sum += __ldcg(&split_buf[(uint64_t)s * sp_stride + (uint64_t)nb * 128u + idx]);
                }
                out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
            }
        }
    }
}

/* Track 36B: Low-SMEM KW2 / Split-K=2 Fused QKV NVFP4 SM121 BF16-TC + Split (64 threads, 8.3 KiB SMEM). */
template <int K_SPLIT>
__global__ void __launch_bounds__(64)
dflash2_nvfp4_qkv_split_tc_opt_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    float* __restrict__ split_buf,      /* [K_SPLIT, N_blocks, 16, 8] (unused when K_SPLIT==1) */
    uint32_t* __restrict__ split_cnt,   /* [N_blocks] (unused when K_SPLIT==1) */
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    __shared__ union {
        uint2 s_x[2][8][65];
        float s_red[2][16][8];
    } sm;
    __shared__ uint32_t s_is_last;

    const uint32_t N     = q_dim + 2u * kv_dim;
    const uint32_t tid   = threadIdx.x;
    const uint32_t kw    = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t nb    = blockIdx.x;
    const uint32_t sp    = blockIdx.y;
    const uint32_t n_blk = gridDim.x;

    const uint32_t r_base   = nb * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    const uint32_t k_tiles = K >> 8;
    const uint32_t kt_lo   = (sp * k_tiles) / (uint32_t)K_SPLIT;
    const uint32_t kt_hi   = ((sp + 1u) * k_tiles) / (uint32_t)K_SPLIT;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t kt = kt_lo + kw; kt < kt_hi; kt += 2u) {
        const uint32_t k0     = kt << 8;
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < 8u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256(d0, d1, d2, d3, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]            = d0;
    sm.s_red[kw][g][2u * t + 1u]       = d1;
    sm.s_red[kw][g + 8u][2u * t]       = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u]  = d3;
    __syncthreads();

    auto store_qkv = [&](uint32_t r, uint32_t tok, float val) {
        const __nv_bfloat16 b = __float2bfloat16_rn(val * w_scales[r]);
        if (r < q_dim)               q_out[(uint64_t)tok * q_dim + r] = b;
        else if (r < q_dim + kv_dim) k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
        else                         v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
    };

    if constexpr (K_SPLIT == 1) {
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            const uint32_t r     = r_base + r_loc;
            if (r < N && tok < T) {
                store_qkv(r, tok, sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok]);
            }
        }
    } else {
        const uint64_t sp_stride = (uint64_t)n_blk * 128u;
        const uint64_t my_base   = (uint64_t)sp * sp_stride + (uint64_t)nb * 128u;
        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            split_buf[my_base + idx] = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t done = atomicAdd(&split_cnt[nb], 1u) + 1u;
            s_is_last = (done == (uint32_t)K_SPLIT) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_is_last) return;
        if (tid == 0u) split_cnt[nb] = 0u;

        #pragma unroll
        for (uint32_t j = 0u; j < 2u; ++j) {
            const uint32_t idx   = tid + j * 64u;
            const uint32_t r_loc = idx >> 3;
            const uint32_t tok   = idx & 7u;
            const uint32_t r     = r_base + r_loc;
            if (r < N && tok < T) {
                float sum = 0.0f;
                #pragma unroll
                for (int s = 0; s < K_SPLIT; ++s) {
                    sum += __ldcg(&split_buf[(uint64_t)s * sp_stride + (uint64_t)nb * 128u + idx]);
                }
                store_qkv(r, tok, sum);
            }
        }
    }
}

/* ============================================================================
 * Weight-Shared Batched SM121 BF16-TC NVFP4 Kernels for B in [2, 4] (T = B * 8 <= 32)
 * N_WARPS = 4 (64 rows/CTA), K_WARPS = 1: reads NVFP4 weights ONCE for all B sessions!
 * ============================================================================ */

template <int M_TILES>
__device__ __forceinline__ void df2_nvfp4_mma_tile256_mt(
    float (&d)[M_TILES][4],
    const uint4& q0a, const uint4& q0b, uint32_t s0_u32,
    const uint4& q1a, const uint4& q1b, uint32_t s1_u32,
    const uint2 (&s_x)[M_TILES * 8][65], uint32_t g, uint32_t t)
{
    uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
    e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
    e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
    const uint32_t q0_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
    const uint32_t q1_arr[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};
    const uint32_t s0_arr[4] = {s0a, s0b, s0c, s0d};
    const uint32_t s1_arr[4] = {s1a, s1b, s1c, s1d};
    #pragma unroll
    for (int p = 0; p < 8; ++p) {
        uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
        e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], s0_arr[p >> 1], a0_0, a2_0, a0_1, a2_1);
        e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], s1_arr[p >> 1], a1_0, a3_0, a1_1, a3_1);
        const uint32_t c0  = t * 16u + (uint32_t)p * 2u;
        const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2);
        const uint32_t c1  = c0 + 1u;
        const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2);
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t row = (uint32_t)mt * 8u + g;
            const uint2 xv0 = s_x[row][cs0];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
        }
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t row = (uint32_t)mt * 8u + g;
            const uint2 xv1 = s_x[row][cs1];
            mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
        }
    }
}

/* 32-row/CTA (N_WARPS=2, 64 threads/CTA -> 64 CTAs for N=2048 saturating all 48 SMs!)
 * + 128-bit uint4 cooperative s_x staging. */
template <int M_TILES>
__global__ void __launch_bounds__(64)
dflash2_nvfp4_gemv_tc_batch_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[M_MAX][65];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 32u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        if (k0 == 0u) df2_pdl_wait();
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 64u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][cs]      = make_uint2(xv.x, xv.y);
            s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
        df2_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, s_x, g, t);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    df2_pdl_trigger();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r0] = __float2bfloat16_rn(d[mt][0] * sc0);
            if (tok1 < T) out[(uint64_t)tok1 * N + r0] = __float2bfloat16_rn(d[mt][1] * sc0);
        }
        if (valid_r1) {
            if (tok0 < T) out[(uint64_t)tok0 * N + r1] = __float2bfloat16_rn(d[mt][2] * sc1);
            if (tok1 < T) out[(uint64_t)tok1 * N + r1] = __float2bfloat16_rn(d[mt][3] * sc1);
        }
    }
}

/* 32-row/CTA (80 CTAs for qkv N=2560 -> 100% SM saturation on 48 SMs!) + 128-bit uint4 s_x staging. */
template <int M_TILES>
__global__ void __launch_bounds__(64)
dflash2_nvfp4_qkv_split_tc_batch_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[M_MAX][65];
        __nv_bfloat16 s_out[M_MAX][32];
    } sm;

    const uint32_t N    = q_dim + 2u * kv_dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 32u;
    const uint32_t r0 = r_base + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K; k0 += 256u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 64u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
        df2_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x, g, t);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float sc1 = valid_r1 ? w_scales[r1] : 0.0f;
    const uint32_t lr0 = nw * 16u + g;
    const uint32_t lr1 = lr0 + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        sm.s_out[tok0][lr0] = __float2bfloat16_rn(d[mt][0] * sc0);
        sm.s_out[tok1][lr0] = __float2bfloat16_rn(d[mt][1] * sc0);
        sm.s_out[tok0][lr1] = __float2bfloat16_rn(d[mt][2] * sc1);
        sm.s_out[tok1][lr1] = __float2bfloat16_rn(d[mt][3] * sc1);
    }
    __syncthreads();
    df2_pdl_trigger();
    /* Track 42A: 100% coalesced 64-byte stores across r = 0..31 per tok (zero RFO write amplification!) */
    for (uint32_t idx = tid; idx < T * 32u; idx += 64u) {
        const uint32_t tok = idx >> 5;
        const uint32_t lr  = idx & 31u;
        const uint32_t r   = r_base + lr;
        if (r < N) {
            const __nv_bfloat16 b = sm.s_out[tok][lr];
            if (r < q_dim)               q_out[(uint64_t)tok * q_dim + r] = b;
            else if (r < q_dim + kv_dim) k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
            else                         v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
        }
    }
}

/* Sprint 34A: Zero-K-Barrier KW2 NVFP4 BF16-TC Batch GEMV (K_WARPS=2, N_WARPS=1 -> 16 rows/CTA, 64 threads/CTA).
 * For Step-2 (T=16), Step-3 (T=22), and B=2..3: 128 CTAs for N=2048 (o_proj/down_proj) eliminates the
 * 33% 48-SM wave tail of 64-CTA batch_kernel AND removes all 2*K/256 K-loop __syncthreads() barriers! */
template <int M_TILES>
__global__ void __launch_bounds__(64, 6)
dflash2_nvfp4_gemv_tc_batch_kw2_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[2][M_MAX][65];
        float s_red[2][16][M_MAX];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]           = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]      = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u] = d[mt][3];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * (uint32_t)M_MAX; idx += 64u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

/* Track 40D + Track 42A: Zero-K-Barrier, 128-CTA, Software-Prefetched KW2 NVFP4 BF16-TC GEMM for B=4 (T in 25..32):
 * - Track 42A: Coalesced 32-byte sector epilogue stores (r_loc fastest-varying, zero div/mod)! */
__global__ void __launch_bounds__(64, 4)
dflash2_nvfp4_gemv_tc_batch_kw2_b4_kernel(
    __nv_bfloat16* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    __shared__ union {
        uint2 s_x[2][16][65];
        float s_red[2][16][32];
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d0[2][4], d1[2][4];
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        d0[mt][0] = d0[mt][1] = d0[mt][2] = d0[mt][3] = 0.0f;
        d1[mt][0] = d1[mt][1] = d1[mt][2] = d1[mt][3] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    auto load_w = [&](uint32_t k0, uint4& q0a, uint4& q0b, uint4& q1a, uint4& q1b,
                      uint32_t& s0_u32, uint32_t& s1_u32) __attribute__((always_inline)) {
        const uint32_t k_lane = k0 + t * 64u;
        q0a = make_uint4(0u, 0u, 0u, 0u); q0b = make_uint4(0u, 0u, 0u, 0u);
        q1a = make_uint4(0u, 0u, 0u, 0u); q1b = make_uint4(0u, 0u, 0u, 0u);
        s0_u32 = 0u; s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
    };

    uint4 q0a, q0b, q1a, q1b;
    uint32_t s0_u32, s1_u32;
    uint32_t k0 = kw * 256u;
    if (k0 < K) load_w(k0, q0a, q0b, q1a, q1b, s0_u32, s1_u32);

    for (; k0 < K; k0 += 512u) {
        uint4 n0a, n0b, n1a, n1b;
        uint32_t ns0 = 0u, ns1 = 0u;
        const uint32_t kn = k0 + 512u;
        if (kn < K) load_w(kn, n0a, n0b, n1a, n1b, ns0, ns1);

        /* Pass 0: tokens [0..15] */
        #pragma unroll
        for (uint32_t idx = lane; idx < 16u * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256_mt<2>(d0, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();

        /* Pass 1: tokens [16..31] (weights stay 100% in registers!) */
        #pragma unroll
        for (uint32_t idx = lane; idx < 16u * 32u; idx += 32u) {
            const uint32_t ltok = idx >> 5;
            const uint32_t tok  = 16u + ltok;
            const uint32_t c    = (idx & 31u) << 1;
            const uint32_t cs   = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][ltok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][ltok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256_mt<2>(d1, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();

        q0a = n0a; q0b = n0b; q1a = n1a; q1b = n1b;
        s0_u32 = ns0; s1_u32 = ns1;
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]                = d0[mt][0];
        sm.s_red[kw][g][tok0 + 1u]           = d0[mt][1];
        sm.s_red[kw][g + 8u][tok0]           = d0[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u]      = d0[mt][3];
        sm.s_red[kw][g][16u + tok0]          = d1[mt][0];
        sm.s_red[kw][g][16u + tok0 + 1u]     = d1[mt][1];
        sm.s_red[kw][g + 8u][16u + tok0]     = d1[mt][2];
        sm.s_red[kw][g + 8u][16u + tok0 + 1u]= d1[mt][3];
    }
    __syncthreads();

    /* Track 42A: 100% coalesced 32-byte sector stores (r_loc fastest-varying: 16x fewer cacheline RFOs!) */
    const uint32_t total_out = T * 16u;
    for (uint32_t idx = tid; idx < total_out; idx += 64u) {
        const uint32_t tok   = idx >> 4;
        const uint32_t r_loc = idx & 15u;
        const uint32_t r     = r_base + r_loc;
        if (r < N) {
            const float sum = sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok];
            out[(uint64_t)tok * N + r] = __float2bfloat16_rn(sum * w_scales[r]);
        }
    }
}

template <int M_TILES>
__global__ void __launch_bounds__(64, 6)
dflash2_nvfp4_qkv_split_tc_batch_kw2_kernel(
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ union {
        uint2 s_x[2][M_MAX][65];
        float s_red[2][16][M_MAX];
    } sm;

    const uint32_t N    = q_dim + 2u * kv_dim;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) { d[mt][0] = d[mt][1] = d[mt][2] = d[mt][3] = 0.0f; }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = kw * 256u; k0 < K; k0 += 512u) {
        const uint32_t k_lane = k0 + t * 64u;
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, q0a, q0b);
            s0_u32 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, q1a, q1b);
            s1_u32 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        #pragma unroll
        for (uint32_t idx = lane; idx < (uint32_t)M_MAX * 32u; idx += 32u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][cs]      = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();
        df2_nvfp4_mma_tile256_mt<M_TILES>(d, q0a, q0b, s0_u32, q1a, q1b, s1_u32, sm.s_x[kw], g, t);
        __syncwarp();
    }
    __syncthreads();

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        sm.s_red[kw][g][tok0]           = d[mt][0];
        sm.s_red[kw][g][tok0 + 1u]      = d[mt][1];
        sm.s_red[kw][g + 8u][tok0]      = d[mt][2];
        sm.s_red[kw][g + 8u][tok0 + 1u] = d[mt][3];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * (uint32_t)M_MAX; idx += 64u) {
        const uint32_t r_loc = idx / (uint32_t)M_MAX;
        const uint32_t tok   = idx % (uint32_t)M_MAX;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < T) {
            const float sum = (sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok]) * w_scales[r];
            const __nv_bfloat16 b = __float2bfloat16_rn(sum);
            if (r < q_dim)               q_out[(uint64_t)tok * q_dim + r] = b;
            else if (r < q_dim + kv_dim) k_out[(uint64_t)tok * kv_dim + (r - q_dim)] = b;
            else                         v_out[(uint64_t)tok * kv_dim + (r - q_dim - kv_dim)] = b;
        }
    }
}

/* Track 42A: Double-Buffered & Software-Prefetched NVFP4 Gate+Up+SwiGLU for B=2..4 (matches ds16's 246 GB/s design!):
 * - Double-buffered s_x[2][M_MAX][65] cuts K-loop barriers in half (1 barrier/tile) + overlaps UP weight loads
 *   with GATE MMA and next GATE weight + next s_x loads with UP MMA + direct BF16 stores (0 PDL)! */
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES <= 3) ? 3 : 2)
dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel(
    __nv_bfloat16* __restrict__ mlp_mid_out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_bscales,
    const float* __restrict__ w_scales,
    const __nv_bfloat16* __restrict__ x,
    uint32_t T, uint32_t inter, uint32_t K)
{
    constexpr int M_MAX = M_TILES * 8;
    __shared__ uint2 s_x[2][M_MAX][65];

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < inter);
    const bool valid_r1 = (r1 < inter);
    const uint32_t u0 = r0 + inter;
    const uint32_t u1 = r1 + inter;

    float dg[M_TILES][4], du[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0] = dg[mt][1] = dg[mt][2] = dg[mt][3] = 0.0f;
        du[mt][0] = du[mt][1] = du[mt][2] = du[mt][3] = 0.0f;
    }

    const uint64_t rb  = (uint64_t)(K >> 1);
    const uint64_t J   = (uint64_t)(K >> 4);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t n_kt = K >> 8;

    auto load_sx = [&](uint32_t buf, uint32_t k0) __attribute__((always_inline)) {
        #pragma unroll 2
        for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
            const uint32_t tok = idx >> 5;
            const uint32_t c   = (idx & 31u) << 1;
            const uint32_t cs  = c ^ ((c & 48u) >> 2);
            const uint4 xv = (tok < T)
                ? *(const uint4*)(x + (uint64_t)tok * K + k0 + c * 4u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[buf][tok][cs]      = make_uint2(xv.x, xv.y);
            s_x[buf][tok][cs + 1u] = make_uint2(xv.z, xv.w);
        }
    };

    uint4 g0a = make_uint4(0u, 0u, 0u, 0u), g0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 g1a = make_uint4(0u, 0u, 0u, 0u), g1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t sg0 = 0u, sg1 = 0u;
    if (n_kt > 0u) {
        const uint32_t k_lane = t * 64u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lane >> 1), pol, g0a, g0b);
            sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lane >> 1), pol, g1a, g1b);
            sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lane >> 4));
        }
        load_sx(0u, 0u);
        __syncthreads();
    }

    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t cur    = kt & 1u;
        const uint32_t nxt    = cur ^ 1u;
        const uint32_t k_lane = (kt << 8) + t * 64u;

        /* Overlap UP weight loads with GATE TC MMAs! */
        uint4 u0a = make_uint4(0u, 0u, 0u, 0u), u0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1a = make_uint4(0u, 0u, 0u, 0u), u1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t su0 = 0u, su1 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u0 * rb + (k_lane >> 1), pol, u0a, u0b);
            su0 = ld_nc_u32(w_bscales + (uint64_t)u0 * J + (k_lane >> 4));
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + (uint64_t)u1 * rb + (k_lane >> 1), pol, u1a, u1b);
            su1 = ld_nc_u32(w_bscales + (uint64_t)u1 * J + (k_lane >> 4));
        }

        df2_nvfp4_mma_tile256_mt<M_TILES>(dg, g0a, g0b, sg0, g1a, g1b, sg1, s_x[cur], g, t);

        /* Overlap NEXT GATE weight loads + NEXT s_x with UP TC MMAs! */
        if (kt + 1u < n_kt) {
            const uint32_t k_next = (kt + 1u) << 8;
            const uint32_t k_lnxt = k_next + t * 64u;
            if (valid_r0) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r0 * rb + (k_lnxt >> 1), pol, g0a, g0b);
                sg0 = ld_nc_u32(w_bscales + (uint64_t)r0 * J + (k_lnxt >> 4));
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(w_data + (uint64_t)r1 * rb + (k_lnxt >> 1), pol, g1a, g1b);
                sg1 = ld_nc_u32(w_bscales + (uint64_t)r1 * J + (k_lnxt >> 4));
            }
            load_sx(nxt, k_next);
        }

        df2_nvfp4_mma_tile256_mt<M_TILES>(du, u0a, u0b, su0, u1a, u1b, su1, s_x[cur], g, t);
        if (kt + 1u < n_kt) __syncthreads();
    }

    const float scg0 = valid_r0 ? w_scales[r0] : 0.0f;
    const float scg1 = valid_r1 ? w_scales[r1] : 0.0f;
    const float scu0 = valid_r0 ? w_scales[u0] : 0.0f;
    const float scu1 = valid_r1 ? w_scales[u1] : 0.0f;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = (uint32_t)mt * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if (valid_r0) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r0] = __float2bfloat16_rn(dev_silu(dg[mt][0] * scg0) * (du[mt][0] * scu0));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r0] = __float2bfloat16_rn(dev_silu(dg[mt][1] * scg0) * (du[mt][1] * scu0));
        }
        if (valid_r1) {
            if (tok0 < T) mlp_mid_out[(uint64_t)tok0 * inter + r1] = __float2bfloat16_rn(dev_silu(dg[mt][2] * scg1) * (du[mt][2] * scu1));
            if (tok1 < T) mlp_mid_out[(uint64_t)tok1 * inter + r1] = __float2bfloat16_rn(dev_silu(dg[mt][3] * scg1) * (du[mt][3] * scu1));
        }
    }
}

__device__ __forceinline__ bool topk_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

__device__ __forceinline__ void insert_topk_desc(float* vals, int32_t* ids, int top_k, float v, int32_t id) {
    if (!topk_better(v, id, vals[top_k - 1], ids[top_k - 1])) return;
    int pos = top_k - 1;
    while (pos > 0 && topk_better(v, id, vals[pos - 1], ids[pos - 1])) {
        vals[pos] = vals[pos - 1];
        ids[pos]  = ids[pos - 1];
        --pos;
    }
    vals[pos] = v;
    ids[pos]  = id;
}

/* ============================================================================
 * 2-Bit Bit-Plane Accelerated 7-Row LM Head Top-K (127 MB scan -> exact FP8 top-16!)
 * ============================================================================ */

static constexpr uint32_t kDfPrunedB          = 3u;
static constexpr uint32_t kDfPrunedCTAs       = 96u;
static constexpr uint32_t kDfPrunedCtaK       = 8u;  /* 96 * 8 = 768 exact FP8 candidates per slot */
static constexpr uint32_t kDfPrunedBatchCTAs  = 192u;
static constexpr uint32_t kDfPrunedBatchCtaK  = 4u;  /* 192 * 4 = 768 exact FP8 candidates per slot (batch) */
static constexpr uint32_t kDfPrunedC1CtaK     = 4u;  /* 192 * 4 = 768 exact FP8 cands (1-bit INT8-TC!) */
static constexpr uint32_t kDfPrunedStage2S    = 8u;  /* 8 CTAs per slot for batched (B>=2) */
static constexpr uint32_t kDfPrunedStage2S_c1 = 16u; /* 7 * 16 = 112 CTAs (2.33 waves, 2.7x SM occupancy!) */

/* Extract 1-bit sign-only plane0 (63.6 MB = half of 2-bit plane01) + FP16 alpha0 (0.5 MB) at dflash2_load! */
__global__ void __launch_bounds__(256)
dflash2_build_1bit_plane0_kernel(
    uint4* __restrict__ plane0_out,       /* [V, 16] uint4 (256 B/row = 2 cachelines!) */
    __half* __restrict__ meta0_out,       /* [V] FP16 alpha0 */
    const uint4* __restrict__ plane01_in, /* [V, 32] uint4 */
    const float4* __restrict__ meta01_in, /* [V] float4 */
    uint32_t V)
{
    const uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = warp * 2u + (lane >> 4);
    const uint32_t j = lane & 15u; /* 0..15 */
    if (r >= V) return;
    const uint4 a = plane01_in[(uint64_t)r * 32u + (j << 1)];
    const uint4 b = plane01_in[(uint64_t)r * 32u + (j << 1) + 1u];
    plane0_out[(uint64_t)r * 16u + j] = make_uint4(a.x, a.y, b.x, b.y);
    if (j == 0u) {
        meta0_out[r] = __float2half_rn(meta01_in[r].x);
    }
}

/* Quantize M rows of BF16 pred_h [M, 2048] -> packed int8x4 x_s8 [M, 512], scale sc [M], and int8 sum [M]
 * for SM121 INT8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32) Pass-1 Top-K. */
__global__ void __launch_bounds__(256)
dflash2_pruned_prep_s8_bf16_kernel(
    uint32_t* __restrict__ d_x8,    /* [M_pad, 512] of int8x4 (row-major [M_pad, 2048] int8) */
    float* __restrict__ d_sc,       /* [M_pad] */
    float* __restrict__ d_sum,      /* [M_pad] */
    const __nv_bfloat16* __restrict__ pred_h, /* [M, 2048] */
    uint32_t M)
{
    __shared__ float s_red[8];
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    if (m >= M) {
        uint32_t* dst = d_x8 + (uint64_t)m * 512u;
        dst[tid]        = 0u;
        dst[tid + 256u] = 0u;
        if (tid == 0u) { d_sc[m] = 0.0f; d_sum[m] = 0.0f; }
        return;
    }
    const __nv_bfloat16* row = pred_h + (uint64_t)m * 2048u;
    df2_pdl_wait();

    /* 1. Per-row amax across 2048 dims (each thread loads 8 BF16 = 2x uint2) */
    float lmax = 0.0f;
    float v[8];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t j4 = p * 256u + tid; /* 0..511 */
        const uint2 raw = *(const uint2*)(row + j4 * 4u);
        v[p * 4u + 0u] = bf16x2_lo_f32(raw.x);
        v[p * 4u + 1u] = bf16x2_hi_f32(raw.x);
        v[p * 4u + 2u] = bf16x2_lo_f32(raw.y);
        v[p * 4u + 3u] = bf16x2_hi_f32(raw.y);
        lmax = fmaxf(lmax, fmaxf(fmaxf(fabsf(v[p * 4u + 0u]), fabsf(v[p * 4u + 1u])),
                                 fmaxf(fabsf(v[p * 4u + 2u]), fabsf(v[p * 4u + 3u]))));
    }
    const float wmax = warp_max(lmax);
    if (lane == 0u) s_red[warp] = wmax;
    __syncthreads();
    float h_max = (tid < 8u) ? s_red[tid] : 0.0f;
    h_max = warp_max(h_max);
    if (tid == 0u) s_red[0] = h_max;
    __syncthreads();
    h_max = s_red[0];
    __syncthreads();

    const float sc     = (h_max > 0.0f) ? (h_max * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (h_max > 0.0f) ? (127.0f / h_max) : 0.0f;

    /* 2. Quantize to int8 [-127, 127], pack 4 bytes/uint32, accumulate exact int32 sum */
    int lsum = 0;
    uint32_t* dst = d_x8 + (uint64_t)m * 512u;
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        const uint32_t j4 = p * 256u + tid;
        int q0 = __float2int_rn(v[p * 4u + 0u] * inv_sc);
        int q1 = __float2int_rn(v[p * 4u + 1u] * inv_sc);
        int q2 = __float2int_rn(v[p * 4u + 2u] * inv_sc);
        int q3 = __float2int_rn(v[p * 4u + 3u] * inv_sc);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        q2 = max(-127, min(127, q2));
        q3 = max(-127, min(127, q3));
        lsum += (q0 + q1 + q2 + q3);
        const uint32_t pk =
            ((uint32_t)(uint8_t)(int8_t)q0) |
            (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
            (((uint32_t)(uint8_t)(int8_t)q2) << 16) |
            (((uint32_t)(uint8_t)(int8_t)q3) << 24);
        dst[j4] = pk;
    }
    int wsum = lsum;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, off);
    if (lane == 0u) s_red[warp] = (float)wsum;
    __syncthreads();
    if (warp == 0u) {
        float tot = (lane < 8u) ? s_red[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (lane == 0u) {
            d_sc[m]  = sc;
            d_sum[m] = tot;
        }
    }
    df2_pdl_trigger();
}

static __device__ __forceinline__ uint32_t unpack4_bit_to_u8(uint32_t nib) {
    /* Exact SWAR map for all nib in 0..15: bit i -> byte i in {0x00, 0x01} */
    return ((nib & 0xFu) * 0x00204081u) & 0x01010101u;
}

/* Dedicated c1 (M <= 7) 1-Bit Plane0 SM121 INT8-TC Pass-1 Top-K:
 * Scans ONLY 64.1 MB (63.6 MB 1-bit sign plane0 + 0.5 MB FP16 meta0 -> 2.04x less DRAM traffic than 2-bit!),
 * 192 CTAs x 4 independent warps, ZERO __syncthreads() in vocab loop, half the MMA instructions! */
__global__ void __launch_bounds__(128, 4)
dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel(
    const uint32_t* __restrict__ d_x8,    /* [8, 512] of int8x4 */
    const float* __restrict__ d_sum,      /* [8] */
    const uint4* __restrict__ plane0,     /* [V, 16] uint4 */
    const __half* __restrict__ meta0,     /* [V] FP16 */
    uint32_t M, uint32_t V_max,
    int32_t* __restrict__ cands_out,      /* [M, gridDim.x * kDfPrunedC1CtaK] */
    const uint32_t* __restrict__ d_active_vocab = nullptr)
{
    const uint32_t V = d_active_vocab ? min(V_max, *d_active_vocab) : V_max;
    const bool l2_hot = (V <= 65536u);
    __shared__ float s_sum[8];
    __shared__ union {
        struct {
            uint4 p0[4][16][8]; /* 8,192 B: 4 warps x 16 rows x 128B (1 half-row per staging pass) */
            float meta[4][16];  /*   256 B */
        } stg;
        struct {
            float   v[8][4][8][3]; /* 3,072 B */
            int32_t i[8][4][8][3]; /* 3,072 B */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   /* 0..3 */
    const uint32_t lane = tid & 31u;  /* 0..31 */
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    if (tid < 8u) {
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t m_even = tid4 * 2u;
    const uint32_t m_odd  = m_even + 1u;
    const float    sm_e   = s_sum[m_even];
    const float    sm_o   = s_sum[m_odd];

    float   ev0 = -INFINITY, ev1 = -INFINITY, ev2 = -INFINITY;
    int32_t ei0 = 0x7FFFFFFF, ei1 = 0x7FFFFFFF, ei2 = 0x7FFFFFFF;
    float   ov0 = -INFINITY, ov1 = -INFINITY, ov2 = -INFINITY;
    int32_t oi0 = 0x7FFFFFFF, oi1 = 0x7FFFFFFF, oi2 = 0x7FFFFFFF;

    auto push_top3 = [](float& v0, float& v1, float& v2,
                        int32_t& i0, int32_t& i1, int32_t& i2,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v2) {
            if (val > v1) {
                v2 = v1; i2 = i1;
                if (val > v0) {
                    v1 = v0; i1 = i0;
                    v0 = val; i0 = id;
                } else {
                    v1 = val; i1 = id;
                }
            } else {
                v2 = val; i2 = id;
            }
        }
    };

    const uint32_t* x_row = d_x8 + (uint64_t)gid * 512u;
    const uint64_t  pol   = l2_evict_first_policy();
    const uint32_t  r_step = gridDim.x * 64u;
    const uint32_t  sh_lo  = tid4 * 4u;
    const uint32_t  sh_hi  = (tid4 + 4u) * 4u;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V) ? __half2float(meta0[gr]) : 0.0f;
        }

        int c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;

        #pragma unroll
        for (uint32_t j0 = 0u; j0 < 16u; j0 += 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t idx = lane + (q << 5); /* 0..63 -> 16 rows x 4 uint8 (256-bit!) */
                const uint32_t rr  = idx >> 2;
                const uint32_t ll2 = (idx & 3u) << 1;
                const uint32_t gr  = r0 + rr;
                if (gr < V) {
                    uint4 lo, hi;
                    const uint4* p_ptr = plane0 + (uint64_t)gr * 16u + j0 + ll2;
                    if (l2_hot) {
                        lo = __ldg(p_ptr);
                        hi = __ldg(p_ptr + 1u);
                    } else {
                        ld_evict_first_256b_u8(p_ptr, pol, lo, hi);
                    }
                    sm.stg.p0[warp][rr][ll2]      = lo;
                    sm.stg.p0[warp][rr][ll2 + 1u] = hi;
                } else {
                    sm.stg.p0[warp][rr][ll2]      = make_uint4(0u, 0u, 0u, 0u);
                    sm.stg.p0[warp][rr][ll2 + 1u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncwarp();

            #pragma unroll 4
            for (uint32_t dj = 0u; dj < 8u; ++dj) {
                const uint32_t j  = j0 + dj;
                const uint4    q0 = sm.stg.p0[warp][gid][dj];
                const uint4    q1 = sm.stg.p0[warp][gid + 8u][dj];
                const uint32_t xb = j * 32u + tid4;

                {
                    const uint32_t bx0 = __ldg(x_row + xb);
                    const uint32_t bx1 = __ldg(x_row + xb + 4u);
                    const uint32_t a0 = unpack4_bit_to_u8(q0.x >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.x >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.x >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.x >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
                }
                {
                    const uint32_t by0 = __ldg(x_row + xb + 8u);
                    const uint32_t by1 = __ldg(x_row + xb + 12u);
                    const uint32_t a0 = unpack4_bit_to_u8(q0.y >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.y >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.y >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.y >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
                }
                {
                    const uint32_t bz0 = __ldg(x_row + xb + 16u);
                    const uint32_t bz1 = __ldg(x_row + xb + 20u);
                    const uint32_t a0 = unpack4_bit_to_u8(q0.z >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.z >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.z >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.z >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bz0), "r"(bz1));
                }
                {
                    const uint32_t bw0 = __ldg(x_row + xb + 24u);
                    const uint32_t bw1 = __ldg(x_row + xb + 28u);
                    const uint32_t a0 = unpack4_bit_to_u8(q0.w >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.w >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.w >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.w >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bw0), "r"(bw1));
                }
            }
            __syncwarp();
        }

        const float    mm0 = sm.stg.meta[warp][gid];
        const float    mm1 = sm.stg.meta[warp][gid + 8u];
        __syncwarp();
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        if (gr0 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm0 * fmaf(2.0f, (float)c0_0, -sm_e), (int32_t)gr0);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm0 * fmaf(2.0f, (float)c0_1, -sm_o), (int32_t)gr0);
        }
        if (gr1 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm1 * fmaf(2.0f, (float)c0_2, -sm_e), (int32_t)gr1);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm1 * fmaf(2.0f, (float)c0_3, -sm_o), (int32_t)gr1);
        }
    }
    __syncthreads();

    sm.merge.v[m_even][warp][gid][0] = ev0; sm.merge.i[m_even][warp][gid][0] = ei0;
    sm.merge.v[m_even][warp][gid][1] = ev1; sm.merge.i[m_even][warp][gid][1] = ei1;
    sm.merge.v[m_even][warp][gid][2] = ev2; sm.merge.i[m_even][warp][gid][2] = ei2;
    sm.merge.v[m_odd][warp][gid][0]  = ov0; sm.merge.i[m_odd][warp][gid][0]  = oi0;
    sm.merge.v[m_odd][warp][gid][1]  = ov1; sm.merge.i[m_odd][warp][gid][1]  = oi1;
    sm.merge.v[m_odd][warp][gid][2]  = ov2; sm.merge.i[m_odd][warp][gid][2]  = oi2;
    __syncthreads();

    const uint32_t cta_k = d_active_vocab ? df2_short_cta_k(V) : kDfPrunedC1CtaK;
    const uint32_t w_src = lane >> 3;
    const uint32_t g_src = lane & 7u;
    for (uint32_t m = warp; m < M; m += 4u) {
        float   v0 = sm.merge.v[m][w_src][g_src][0];
        float   v1 = sm.merge.v[m][w_src][g_src][1];
        float   v2 = sm.merge.v[m][w_src][g_src][2];
        int32_t i0 = sm.merge.i[m][w_src][g_src][0];
        int32_t i1 = sm.merge.i[m][w_src][g_src][1];
        int32_t i2 = sm.merge.i[m][w_src][g_src][2];

        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xffffffffu, bl, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (lane == 0u) cands_out[base + k] = bi;
            if (lane == bl) {
                v0 = v1; i0 = i1;
                v1 = v2; i1 = i2;
                v2 = -INFINITY; i2 = 0x7FFFFFFF;
            }
        }
    }
    df2_pdl_trigger();
}

/* Track 36B: SMEM-Cached x8 + 192-CTA Wave-Balanced 1-Bit Plane0 SM121 INT8-TC Pass-1 Top-K:
 * Preloads d_x8[8, 512] (16 KiB) into shared memory ONCE at entry (eliminating 100% of inner-loop global __ldg
 * loads of x_row!) and supports 192 CTAs (4 waves, 2x occupancy) with halved per-CTA k so Stage-2 work is identical. */
__global__ void __launch_bounds__(128, 4)
dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel(
    const uint32_t* __restrict__ d_x8,    /* [8, 512] of int8x4 */
    const float* __restrict__ d_sum,      /* [8] */
    const uint4* __restrict__ plane0,     /* [V, 16] uint4 */
    const __half* __restrict__ meta0,     /* [V] FP16 */
    uint32_t M, uint32_t V_max,
    int32_t* __restrict__ cands_out,      /* [M, gridDim.x * cta_k] */
    const uint32_t* __restrict__ d_active_vocab = nullptr,
    bool halve_short_cta_k = false)
{
    const uint32_t V = d_active_vocab ? min(V_max, *d_active_vocab) : V_max;
    const bool l2_hot = (V <= 65536u);
    __shared__ uint32_t s_x8[8][512]; /* 16 KiB: preloaded once per CTA! */
    __shared__ float s_sum[8];
    __shared__ union {
        struct {
            uint4 p0[4][16][8]; /* 8,192 B */
            float meta[4][16];  /*   256 B */
        } stg;
        struct {
            float   v[8][4][8][3]; /* 3,072 B */
            int32_t i[8][4][8][3]; /* 3,072 B */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    /* Cooperatively preload all 8 x 512 uint32s = 1024 uint4s (8 uint4s/thread) */
    #pragma unroll
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t row = idx >> 7;        /* 0..7 */
        const uint32_t c4  = (idx & 127u) << 2;
        const uint4 xv = (row < M) ? *(const uint4*)(d_x8 + (uint64_t)row * 512u + c4)
                                   : make_uint4(0u, 0u, 0u, 0u);
        *(uint4*)(&s_x8[row][c4]) = xv;
    }
    if (tid < 8u) {
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t m_even = tid4 * 2u;
    const uint32_t m_odd  = m_even + 1u;
    const float    sm_e   = s_sum[m_even];
    const float    sm_o   = s_sum[m_odd];

    float   ev0 = -INFINITY, ev1 = -INFINITY, ev2 = -INFINITY;
    int32_t ei0 = 0x7FFFFFFF, ei1 = 0x7FFFFFFF, ei2 = 0x7FFFFFFF;
    float   ov0 = -INFINITY, ov1 = -INFINITY, ov2 = -INFINITY;
    int32_t oi0 = 0x7FFFFFFF, oi1 = 0x7FFFFFFF, oi2 = 0x7FFFFFFF;

    auto push_top3 = [](float& v0, float& v1, float& v2,
                        int32_t& i0, int32_t& i1, int32_t& i2,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v2) {
            if (val > v1) {
                v2 = v1; i2 = i1;
                if (val > v0) {
                    v1 = v0; i1 = i0;
                    v0 = val; i0 = id;
                } else {
                    v1 = val; i1 = id;
                }
            } else {
                v2 = val; i2 = id;
            }
        }
    };

    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 64u;
    const uint32_t sh_lo  = tid4 * 4u;
    const uint32_t sh_hi  = (tid4 + 4u) * 4u;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V) ? __half2float(meta0[gr]) : 0.0f;
        }

        int c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;

        #pragma unroll
        for (uint32_t j0 = 0u; j0 < 16u; j0 += 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t idx = lane + (q << 5);
                const uint32_t rr  = idx >> 2;
                const uint32_t ll2 = (idx & 3u) << 1;
                const uint32_t gr  = r0 + rr;
                if (gr < V) {
                    uint4 lo, hi;
                    const uint4* p_ptr = plane0 + (uint64_t)gr * 16u + j0 + ll2;
                    if (l2_hot) {
                        lo = __ldg(p_ptr);
                        hi = __ldg(p_ptr + 1u);
                    } else {
                        ld_evict_first_256b_u8(p_ptr, pol, lo, hi);
                    }
                    sm.stg.p0[warp][rr][ll2]      = lo;
                    sm.stg.p0[warp][rr][ll2 + 1u] = hi;
                } else {
                    sm.stg.p0[warp][rr][ll2]      = make_uint4(0u, 0u, 0u, 0u);
                    sm.stg.p0[warp][rr][ll2 + 1u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncwarp();

            #pragma unroll 4
            for (uint32_t dj = 0u; dj < 8u; ++dj) {
                const uint32_t j  = j0 + dj;
                const uint4    q0 = sm.stg.p0[warp][gid][dj];
                const uint4    q1 = sm.stg.p0[warp][gid + 8u][dj];
                const uint32_t xb = j * 32u + tid4;

                {
                    const uint32_t bx0 = s_x8[gid][xb];
                    const uint32_t bx1 = s_x8[gid][xb + 4u];
                    const uint32_t a0 = unpack4_bit_to_u8(q0.x >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.x >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.x >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.x >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
                }
                {
                    const uint32_t by0 = s_x8[gid][xb + 8u];
                    const uint32_t by1 = s_x8[gid][xb + 12u];
                    const uint32_t a0 = unpack4_bit_to_u8(q0.y >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.y >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.y >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.y >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
                }
                {
                    const uint32_t bz0 = s_x8[gid][xb + 16u];
                    const uint32_t bz1 = s_x8[gid][xb + 20u];
                    const uint32_t a0 = unpack4_bit_to_u8(q0.z >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.z >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.z >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.z >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bz0), "r"(bz1));
                }
                {
                    const uint32_t bw0 = s_x8[gid][xb + 24u];
                    const uint32_t bw1 = s_x8[gid][xb + 28u];
                    const uint32_t a0 = unpack4_bit_to_u8(q0.w >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(q1.w >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(q0.w >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(q1.w >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bw0), "r"(bw1));
                }
            }
            __syncwarp();
        }

        const float    mm0 = sm.stg.meta[warp][gid];
        const float    mm1 = sm.stg.meta[warp][gid + 8u];
        __syncwarp();
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        if (gr0 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm0 * fmaf(2.0f, (float)c0_0, -sm_e), (int32_t)gr0);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm0 * fmaf(2.0f, (float)c0_1, -sm_o), (int32_t)gr0);
        }
        if (gr1 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm1 * fmaf(2.0f, (float)c0_2, -sm_e), (int32_t)gr1);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm1 * fmaf(2.0f, (float)c0_3, -sm_o), (int32_t)gr1);
        }
    }
    __syncthreads();

    sm.merge.v[m_even][warp][gid][0] = ev0; sm.merge.i[m_even][warp][gid][0] = ei0;
    sm.merge.v[m_even][warp][gid][1] = ev1; sm.merge.i[m_even][warp][gid][1] = ei1;
    sm.merge.v[m_even][warp][gid][2] = ev2; sm.merge.i[m_even][warp][gid][2] = ei2;
    sm.merge.v[m_odd][warp][gid][0]  = ov0; sm.merge.i[m_odd][warp][gid][0]  = oi0;
    sm.merge.v[m_odd][warp][gid][1]  = ov1; sm.merge.i[m_odd][warp][gid][1]  = oi1;
    sm.merge.v[m_odd][warp][gid][2]  = ov2; sm.merge.i[m_odd][warp][gid][2]  = oi2;
    __syncthreads();

    uint32_t cta_k = d_active_vocab ? df2_short_cta_k(V) : kDfPrunedC1CtaK;
    if (halve_short_cta_k && cta_k >= 2u) cta_k >>= 1;
    const uint32_t w_src = lane >> 3;
    const uint32_t g_src = lane & 7u;
    for (uint32_t m = warp; m < M; m += 4u) {
        float   v0 = sm.merge.v[m][w_src][g_src][0];
        float   v1 = sm.merge.v[m][w_src][g_src][1];
        float   v2 = sm.merge.v[m][w_src][g_src][2];
        int32_t i0 = sm.merge.i[m][w_src][g_src][0];
        int32_t i1 = sm.merge.i[m][w_src][g_src][1];
        int32_t i2 = sm.merge.i[m][w_src][g_src][2];

        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xffffffffu, bl, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (lane == 0u) cands_out[base + k] = bi;
            if (lane == bl) {
                v0 = v1; i0 = i1;
                v1 = v2; i1 = i2;
                v2 = -INFINITY; i2 = 0x7FFFFFFF;
            }
        }
    }
}

/* Track 40D: Coalesced m16n8k32 B-operand packer [64, M_TILES, 32] of uint2 (fits inside existing d_df_x8!). */
__global__ void __launch_bounds__(256)
dflash2_pruned_prep_s8_packed_kernel(
    uint2* __restrict__ d_x8_packed, /* [64, num_m_tiles, 32] of uint2 */
    float* __restrict__ d_sum,       /* [M_pad] */
    const __nv_bfloat16* __restrict__ pred_h, /* [M, 2048] */
    uint32_t M,
    uint32_t num_m_tiles)
{
    const uint32_t m    = blockIdx.x;
    const uint32_t tid  = threadIdx.x; /* 0..255: k32 = tid >> 2 (0..63), tid4 = tid & 3 (0..3) */
    const uint32_t mt   = m >> 3;
    const uint32_t gid  = m & 7u;
    const uint32_t k32  = tid >> 2;
    const uint32_t tid4 = tid & 3u;
    const uint32_t lane = (gid << 2) | tid4;
    const uint32_t dst_idx = ((k32 * num_m_tiles + mt) << 5) | lane;

    if (m >= M) {
        d_x8_packed[dst_idx] = make_uint2(0u, 0u);
        if (tid == 0u) d_sum[m] = 0.0f;
        return;
    }

    const __nv_bfloat16* xr = pred_h + (uint64_t)m * 2048u + k32 * 32u + tid4 * 4u;
    const uint2 xlo = *(const uint2*)xr;
    const uint2 xhi = *(const uint2*)(xr + 16u);
    const float v0 = bf16x2_lo_f32(xlo.x), v1 = bf16x2_hi_f32(xlo.x);
    const float v2 = bf16x2_lo_f32(xlo.y), v3 = bf16x2_hi_f32(xlo.y);
    const float v4 = bf16x2_lo_f32(xhi.x), v5 = bf16x2_hi_f32(xhi.x);
    const float v6 = bf16x2_lo_f32(xhi.y), v7 = bf16x2_hi_f32(xhi.y);

    float lmax = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
    __shared__ float sm_max[8];
    __shared__ float sm_sum[8];
    const float wmax = warp_max(lmax);
    if ((tid & 31u) == 0u) sm_max[tid >> 5] = wmax;
    __syncthreads();
    if (tid < 32u) {
        float am = (tid < 8u) ? sm_max[tid] : 0.0f;
        am = warp_max(am);
        if (tid == 0u) sm_max[0] = am;
    }
    __syncthreads();
    const float inv = (sm_max[0] > 0.0f) ? __fdividef(127.0f, sm_max[0]) : 0.0f;

    auto q8 = [&](float v) -> int32_t {
        int32_t q = __float2int_rn(v * inv);
        return max(-127, min(127, q));
    };
    const int32_t q0 = q8(v0), q1 = q8(v1), q2 = q8(v2), q3 = q8(v3);
    const int32_t q4 = q8(v4), q5 = q8(v5), q6 = q8(v6), q7 = q8(v7);

    const uint32_t p0 = ((uint32_t)(uint8_t)(int8_t)q0)       | (((uint32_t)(uint8_t)(int8_t)q1) << 8) |
                        (((uint32_t)(uint8_t)(int8_t)q2) << 16) | (((uint32_t)(uint8_t)(int8_t)q3) << 24);
    const uint32_t p1 = ((uint32_t)(uint8_t)(int8_t)q4)       | (((uint32_t)(uint8_t)(int8_t)q5) << 8) |
                        (((uint32_t)(uint8_t)(int8_t)q6) << 16) | (((uint32_t)(uint8_t)(int8_t)q7) << 24);
    d_x8_packed[dst_idx] = make_uint2(p0, p1);

    int wsum = q0 + q1 + q2 + q3 + q4 + q5 + q6 + q7;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wsum += __shfl_down_sync(0xffffffffu, wsum, off);
    if ((tid & 31u) == 0u) sm_sum[tid >> 5] = (float)wsum;
    __syncthreads();
    if (tid < 32u) {
        float tot = (tid < 8u) ? sm_sum[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_down_sync(0xffffffffu, tot, off);
        if (tid == 0u) d_sum[m] = tot;
    }
}

/* Track 40D: Warp-Independent, Coalesced-X, Software-Prefetched Batched 1-Bit INT8-TC Pass-1 Top-K (M_TILES in 2..4):
 * - Eliminates uncoalesced 8-cache-line __ldg(x_row) + eliminates 100% of V-loop __syncthreads()!
 * - Prefetches j0=8..15 plane0 half into registers overlapped with j0=0..7 INT8-TC MMAs!
 * - 192 CTAs (4.00 exact waves on 48-SM GB10) with halve_short_cta_k=true -> exact 384 (65K) / 768 (248K) cands!
 * - 2-pass merge (<=16 rows/pass) keeps SMEM <= 8.5 KiB -> 4+ CTAs/SM, STACK:0 LOCAL:0, ZERO PDL! */
template <int M_TILES>
__global__ void __launch_bounds__(128, 4)
dflash2_pruned_pass1_topk_batch_1bit_v2_kernel(
    const uint2* __restrict__ d_x8_packed, /* [64, M_TILES, 32] of uint2 */
    const float* __restrict__ d_sum,       /* [M_TILES * 8] */
    const uint4* __restrict__ plane0,      /* [V, 16] uint4 */
    const __half* __restrict__ meta0,      /* [V] FP16 */
    uint32_t M, uint32_t V_max,
    int32_t* __restrict__ cands_out,
    const uint32_t* __restrict__ d_active_vocab = nullptr,
    bool halve_short_cta_k = false)
{
    constexpr int M_MAX = M_TILES * 8;
    const uint32_t V = d_active_vocab ? min(V_max, *d_active_vocab) : V_max;
    const bool l2_hot = (V <= 65536u);

    __shared__ float s_sum[M_MAX];
    __shared__ union {
        struct {
            uint4 p0[4][16][8]; /* 8,192 B */
            float meta[4][16];  /*   256 B */
        } stg;
        struct {
            float   v[16][4][8][2]; /* 4,096 B (16 rows per merge pass!) */
            int32_t i[16][4][8][2]; /* 4,096 B */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (tid < (uint32_t)M_MAX) {
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    float   ev0[M_TILES], ev1[M_TILES], ov0[M_TILES], ov1[M_TILES];
    int32_t ei0[M_TILES], ei1[M_TILES], oi0[M_TILES], oi1[M_TILES];
    float   sm_e[M_TILES], sm_o[M_TILES];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        ev0[mt] = ev1[mt] = ov0[mt] = ov1[mt] = -INFINITY;
        ei0[mt] = ei1[mt] = oi0[mt] = oi1[mt] = 0x7FFFFFFF;
        sm_e[mt] = s_sum[(uint32_t)mt * 8u + tid4 * 2u];
        sm_o[mt] = s_sum[(uint32_t)mt * 8u + tid4 * 2u + 1u];
    }

    auto push_top2 = [](float& v0, float& v1, int32_t& i0, int32_t& i1,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (topk_better(val, id, v1, i1)) {
            if (topk_better(val, id, v0, i0)) {
                v1 = v0; i1 = i0;
                v0 = val; i0 = id;
            } else {
                v1 = val; i1 = id;
            }
        }
    };

    const uint64_t pol    = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 64u;
    const uint32_t sh_lo  = tid4 * 4u;
    const uint32_t sh_hi  = (tid4 + 4u) * 4u;

    const uint32_t idx0 = lane;
    const uint32_t rr0  = idx0 >> 2;
    const uint32_t ll0  = (idx0 & 3u) << 1;
    const uint32_t idx1 = lane + 32u;
    const uint32_t rr1  = idx1 >> 2;
    const uint32_t ll1  = (idx1 & 3u) << 1;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V) ? __half2float(meta0[gr]) : 0.0f;
        }

        int c0[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) { c0[mt][0] = c0[mt][1] = c0[mt][2] = c0[mt][3] = 0; }

        const uint32_t gr_a = r0 + rr0;
        const uint32_t gr_b = r0 + rr1;
        {
            uint4 lo0 = make_uint4(0u, 0u, 0u, 0u), hi0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 lo1 = make_uint4(0u, 0u, 0u, 0u), hi1 = make_uint4(0u, 0u, 0u, 0u);
            if (gr_a < V) {
                const uint4* pa = plane0 + (uint64_t)gr_a * 16u + ll0;
                if (l2_hot) { lo0 = __ldg(pa); hi0 = __ldg(pa + 1u); }
                else { ld_evict_first_256b_u8(pa, pol, lo0, hi0); }
            }
            if (gr_b < V) {
                const uint4* pb = plane0 + (uint64_t)gr_b * 16u + ll1;
                if (l2_hot) { lo1 = __ldg(pb); hi1 = __ldg(pb + 1u); }
                else { ld_evict_first_256b_u8(pb, pol, lo1, hi1); }
            }
            sm.stg.p0[warp][rr0][ll0]      = lo0;
            sm.stg.p0[warp][rr0][ll0 + 1u] = hi0;
            sm.stg.p0[warp][rr1][ll1]      = lo1;
            sm.stg.p0[warp][rr1][ll1 + 1u] = hi1;
        }
        __syncwarp();

        uint4 pf_lo0 = make_uint4(0u, 0u, 0u, 0u), pf_hi0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 pf_lo1 = make_uint4(0u, 0u, 0u, 0u), pf_hi1 = make_uint4(0u, 0u, 0u, 0u);
        if (gr_a < V) {
            const uint4* pa = plane0 + (uint64_t)gr_a * 16u + 8u + ll0;
            if (l2_hot) { pf_lo0 = __ldg(pa); pf_hi0 = __ldg(pa + 1u); }
            else { ld_evict_first_256b_u8(pa, pol, pf_lo0, pf_hi0); }
        }
        if (gr_b < V) {
            const uint4* pb = plane0 + (uint64_t)gr_b * 16u + 8u + ll1;
            if (l2_hot) { pf_lo1 = __ldg(pb); pf_hi1 = __ldg(pb + 1u); }
            else { ld_evict_first_256b_u8(pb, pol, pf_lo1, pf_hi1); }
        }

        auto run_half = [&](uint32_t j0) __attribute__((always_inline)) {
            #pragma unroll 4
            for (uint32_t dj = 0u; dj < 8u; ++dj) {
                const uint32_t j  = j0 + dj;
                const uint4    q0 = sm.stg.p0[warp][gid][dj];
                const uint4    q1 = sm.stg.p0[warp][gid + 8u][dj];
                const uint32_t k32_base = j << 2;

                auto mma_word = [&](uint32_t qw0, uint32_t qw1, uint32_t w_idx) __attribute__((always_inline)) {
                    const uint32_t a0 = unpack4_bit_to_u8(qw0 >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(qw1 >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(qw0 >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(qw1 >> sh_hi);
                    const uint32_t x_base = ((k32_base + w_idx) * (uint32_t)M_TILES) << 5;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint2 bx = __ldg(d_x8_packed + x_base + ((uint32_t)mt << 5) + lane);
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                            : "+r"(c0[mt][0]), "+r"(c0[mt][1]), "+r"(c0[mt][2]), "+r"(c0[mt][3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx.x), "r"(bx.y));
                    }
                };
                mma_word(q0.x, q1.x, 0u);
                mma_word(q0.y, q1.y, 1u);
                mma_word(q0.z, q1.z, 2u);
                mma_word(q0.w, q1.w, 3u);
            }
        };

        run_half(0u);
        __syncwarp();
        sm.stg.p0[warp][rr0][ll0]      = pf_lo0;
        sm.stg.p0[warp][rr0][ll0 + 1u] = pf_hi0;
        sm.stg.p0[warp][rr1][ll1]      = pf_lo1;
        sm.stg.p0[warp][rr1][ll1 + 1u] = pf_hi1;
        __syncwarp();
        run_half(8u);
        __syncwarp();

        const float mm0 = sm.stg.meta[warp][gid];
        const float mm1 = sm.stg.meta[warp][gid + 8u];
        __syncwarp();
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (gr0 < V) {
                push_top2(ev0[mt], ev1[mt], ei0[mt], ei1[mt], mm0 * fmaf(2.0f, (float)c0[mt][0], -sm_e[mt]), (int32_t)gr0);
                push_top2(ov0[mt], ov1[mt], oi0[mt], oi1[mt], mm0 * fmaf(2.0f, (float)c0[mt][1], -sm_o[mt]), (int32_t)gr0);
            }
            if (gr1 < V) {
                push_top2(ev0[mt], ev1[mt], ei0[mt], ei1[mt], mm1 * fmaf(2.0f, (float)c0[mt][2], -sm_e[mt]), (int32_t)gr1);
                push_top2(ov0[mt], ov1[mt], oi0[mt], oi1[mt], mm1 * fmaf(2.0f, (float)c0[mt][3], -sm_o[mt]), (int32_t)gr1);
            }
        }
    }
    __syncthreads();

    const uint32_t raw_cta_k = d_active_vocab ? df2_short_cta_k(V) : kDfPrunedBatchCtaK;
    uint32_t cta_k = raw_cta_k;
    uint64_t row_stride = (uint64_t)gridDim.x * raw_cta_k;
    uint64_t out_offset = (uint64_t)blockIdx.x * raw_cta_k;
    if (halve_short_cta_k && raw_cta_k >= 2u) {
        const uint32_t pair_ctas = gridDim.x >> 1;
        const uint32_t pair_id   = blockIdx.x >> 1;
        const uint32_t is_odd    = blockIdx.x & 1u;
        const uint32_t k_lo      = (raw_cta_k + 1u) >> 1;
        const uint32_t k_hi      = raw_cta_k >> 1;
        cta_k      = is_odd ? k_hi : k_lo;
        row_stride = (uint64_t)pair_ctas * raw_cta_k;
        out_offset = (uint64_t)pair_id * raw_cta_k + (is_odd ? k_lo : 0u);
    }
    const uint32_t w_src = lane >> 3;
    const uint32_t g_src = lane & 7u;

    /* 2-pass merge (2 M_TILES = 16 rows per pass) keeps SMEM at 8.5 KiB for all M_TILES=2..4! */
    #pragma unroll
    for (int mt_base = 0; mt_base < M_TILES; mt_base += 2) {
        const int mt_cnt = (M_TILES - mt_base < 2) ? (M_TILES - mt_base) : 2;
        #pragma unroll
        for (int lm = 0; lm < 2; ++lm) {
            if (lm < mt_cnt) {
                const int mt = mt_base + lm;
                const uint32_t me = (uint32_t)lm * 8u + tid4 * 2u;
                const uint32_t mo = me + 1u;
                sm.merge.v[me][warp][gid][0] = ev0[mt]; sm.merge.i[me][warp][gid][0] = ei0[mt];
                sm.merge.v[me][warp][gid][1] = ev1[mt]; sm.merge.i[me][warp][gid][1] = ei1[mt];
                sm.merge.v[mo][warp][gid][0] = ov0[mt]; sm.merge.i[mo][warp][gid][0] = oi0[mt];
                sm.merge.v[mo][warp][gid][1] = ov1[mt]; sm.merge.i[mo][warp][gid][1] = oi1[mt];
            }
        }
        __syncthreads();

        const uint32_t row_lo = (uint32_t)mt_base * 8u;
        const uint32_t row_hi = min(M, row_lo + (uint32_t)mt_cnt * 8u);
        for (uint32_t m = row_lo + warp; m < row_hi; m += 4u) {
            const uint32_t lm = m - row_lo;
            float   v0 = sm.merge.v[lm][w_src][g_src][0];
            float   v1 = sm.merge.v[lm][w_src][g_src][1];
            int32_t i0 = sm.merge.i[lm][w_src][g_src][0];
            int32_t i1 = sm.merge.i[lm][w_src][g_src][1];

            const uint64_t base = (uint64_t)m * row_stride + out_offset;
            for (uint32_t k = 0u; k < cta_k; ++k) {
                float    bv = v0;
                int32_t  bi = i0;
                uint32_t bl = lane;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float    ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int32_t  oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    const uint32_t ol = __shfl_xor_sync(0xffffffffu, bl, off);
                    if (topk_better(ov, oi, bv, bi)) {
                        bv = ov; bi = oi; bl = ol;
                    }
                }
                if (lane == 0u) cands_out[base + k] = bi;
                if (lane == bl) { v0 = v1; i0 = i1; v1 = -INFINITY; i1 = 0x7FFFFFFF; }
            }
        }
        if (mt_base + 2 < M_TILES) __syncthreads();
    }
}

/* Weight-shared Batched 1-Bit Plane0 Pass-1 Top-K for M = B * 7 rows using SM121 INT8 Tensor Core:
 * Reads 64.1 MB plane0+meta0 ONCE (2x less DRAM than plane01!), half the MMAs, 0 spills! */
template <uint32_t MAX_M>
__global__ void __launch_bounds__(((MAX_M + 7u) / 8u) * 32u)
dflash2_pruned_pass1_topk_batch_1bit_kernel(
    const uint32_t* __restrict__ d_x8,    /* [M, 512] of int8x4 */
    const float* __restrict__ d_sum,      /* [M] */
    const uint4* __restrict__ plane0,     /* [V, 16] uint4 */
    const __half* __restrict__ meta0,     /* [V] FP16 */
    uint32_t M, uint32_t V_max,
    int32_t* __restrict__ cands_out,
    const uint32_t* __restrict__ d_active_vocab = nullptr)
{
    const uint32_t V = d_active_vocab ? min(V_max, *d_active_vocab) : V_max;
    const bool l2_hot = (V <= 65536u);
    constexpr uint32_t kNumGroups = (MAX_M + 7u) / 8u;
    constexpr uint32_t kPadM      = kNumGroups * 8u;
    constexpr uint32_t kThreads   = kNumGroups * 32u;
    constexpr uint32_t kLaneK     = 3u;

    __shared__ float s_sum[kPadM];
    __shared__ float s_meta[2][16];
    __shared__ union {
        uint4 p0[2][16][16]; /* 8,192 B: 2-stage ping-pong (16 rows x 256B), halves __syncthreads()! */
        struct {
            float   v[kPadM][8][kLaneK];
            int32_t i[kPadM][8][kLaneK];
            float   cv[kPadM][8];
            int32_t ci[kPadM][8];
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (tid < kPadM) {
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t m_base = warp * 8u;
    const uint32_t m_col  = m_base + gid;
    const uint32_t m_even = m_base + tid4 * 2u;
    const uint32_t m_odd  = m_even + 1u;
    const float    sm_e   = s_sum[m_even];
    const float    sm_o   = s_sum[m_odd];

    float   ev0 = -INFINITY, ev1 = -INFINITY, ev2 = -INFINITY;
    int32_t ei0 = 0x7FFFFFFF, ei1 = 0x7FFFFFFF, ei2 = 0x7FFFFFFF;
    float   ov0 = -INFINITY, ov1 = -INFINITY, ov2 = -INFINITY;
    int32_t oi0 = 0x7FFFFFFF, oi1 = 0x7FFFFFFF, oi2 = 0x7FFFFFFF;

    auto push_top3 = [](float& v0, float& v1, float& v2,
                        int32_t& i0, int32_t& i1, int32_t& i2,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v2) {
            if (val > v1) {
                v2 = v1; i2 = i1;
                if (val > v0) {
                    v1 = v0; i1 = i0;
                    v0 = val; i0 = id;
                } else {
                    v1 = val; i1 = id;
                }
            } else {
                v2 = val; i2 = id;
            }
        }
    };

    const uint32_t* x_row = d_x8 + (uint64_t)m_col * 512u;
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 16u;
    const uint32_t sh_lo = tid4 * 4u;
    const uint32_t sh_hi = (tid4 + 4u) * 4u;

    uint32_t stg = 0u;
    for (uint32_t r0 = blockIdx.x * 16u; r0 < V; r0 += r_step) {
        #pragma unroll
        for (uint32_t idx = tid; idx < 128u; idx += kThreads) {
            const uint32_t rr  = idx >> 3;
            const uint32_t ll2 = (idx & 7u) << 1;
            const uint32_t gr  = r0 + rr;
            if (gr < V) {
                uint4 lo, hi;
                const uint4* p_ptr = plane0 + (uint64_t)gr * 16u + ll2;
                if (l2_hot) {
                    lo = __ldg(p_ptr);
                    hi = __ldg(p_ptr + 1u);
                } else {
                    ld_evict_first_256b_u8(p_ptr, pol, lo, hi);
                }
                sm.p0[stg][rr][ll2]      = lo;
                sm.p0[stg][rr][ll2 + 1u] = hi;
            } else {
                sm.p0[stg][rr][ll2]      = make_uint4(0u, 0u, 0u, 0u);
                sm.p0[stg][rr][ll2 + 1u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (tid < 16u) {
            const uint32_t gr = r0 + tid;
            s_meta[stg][tid] = (gr < V) ? __half2float(meta0[gr]) : 0.0f;
        }
        __syncthreads();

        int c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;
        #pragma unroll 4
        for (uint32_t j = 0u; j < 16u; ++j) {
            const uint4 q0 = sm.p0[stg][gid][j];
            const uint4 q1 = sm.p0[stg][gid + 8u][j];
            const uint32_t xb = j * 32u + tid4;
            {
                const uint32_t bx0 = __ldg(x_row + xb);
                const uint32_t bx1 = __ldg(x_row + xb + 4u);
                const uint32_t a0 = unpack4_bit_to_u8(q0.x >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(q1.x >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(q0.x >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(q1.x >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
            }
            {
                const uint32_t by0 = __ldg(x_row + xb + 8u);
                const uint32_t by1 = __ldg(x_row + xb + 12u);
                const uint32_t a0 = unpack4_bit_to_u8(q0.y >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(q1.y >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(q0.y >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(q1.y >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
            }
            {
                const uint32_t bz0 = __ldg(x_row + xb + 16u);
                const uint32_t bz1 = __ldg(x_row + xb + 20u);
                const uint32_t a0 = unpack4_bit_to_u8(q0.z >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(q1.z >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(q0.z >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(q1.z >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bz0), "r"(bz1));
            }
            {
                const uint32_t bw0 = __ldg(x_row + xb + 24u);
                const uint32_t bw1 = __ldg(x_row + xb + 28u);
                const uint32_t a0 = unpack4_bit_to_u8(q0.w >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(q1.w >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(q0.w >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(q1.w >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bw0), "r"(bw1));
            }
        }

        const float mm0 = s_meta[stg][gid];
        const float mm1 = s_meta[stg][gid + 8u];
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        if (gr0 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm0 * fmaf(2.0f, (float)c0_0, -sm_e), (int32_t)gr0);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm0 * fmaf(2.0f, (float)c0_1, -sm_o), (int32_t)gr0);
        }
        if (gr1 < V) {
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, mm1 * fmaf(2.0f, (float)c0_2, -sm_e), (int32_t)gr1);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, mm1 * fmaf(2.0f, (float)c0_3, -sm_o), (int32_t)gr1);
        }
        stg ^= 1u;
    }
    __syncthreads();

    sm.merge.v[m_even][gid][0] = ev0; sm.merge.i[m_even][gid][0] = ei0;
    sm.merge.v[m_even][gid][1] = ev1; sm.merge.i[m_even][gid][1] = ei1;
    sm.merge.v[m_even][gid][2] = ev2; sm.merge.i[m_even][gid][2] = ei2;
    sm.merge.v[m_odd][gid][0]  = ov0; sm.merge.i[m_odd][gid][0]  = oi0;
    sm.merge.v[m_odd][gid][1]  = ov1; sm.merge.i[m_odd][gid][1]  = oi1;
    sm.merge.v[m_odd][gid][2]  = ov2; sm.merge.i[m_odd][gid][2]  = oi2;
    __syncthreads();

    if (tid < M) {
        const uint32_t cta_k = d_active_vocab ? df2_short_cta_k(V) : kDfPrunedBatchCtaK;
        const uint32_t m = tid;
        float*   cv = sm.merge.cv[m];
        int32_t* ci = sm.merge.ci[m];
        for (uint32_t k = 0u; k < cta_k; ++k) {
            cv[k] = -INFINITY;
            ci[k] = 0x7FFFFFFF;
        }
        for (uint32_t g = 0; g < 8u; ++g) {
            #pragma unroll
            for (uint32_t k = 0; k < kLaneK; ++k) {
                const int32_t id = sm.merge.i[m][g][k];
                if (id != 0x7FFFFFFF) {
                    insert_topk_desc(cv, ci, (int)cta_k, sm.merge.v[m][g][k], id);
                }
            }
        }
        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            cands_out[base + k] = ci[k];
        }
    }
}

/* Dedicated c1 (M <= 7) SM121 INT8-TC Pass-1 Top-K: 192 CTAs x 4 independent warps (16 warps/SM),
 * ZERO __syncthreads() across the 248,320-row plane01 scan, 128B coalesced ld_evict_first_u4,
 * full 8-bit x precision, and O(1) 32-lane warp-argmax epilogue (96 -> 4 cands/CTA)! */
__global__ void __launch_bounds__(128, 4)
dflash2_pruned_pass1_topk_c1_int8tc_kernel(
    const uint32_t* __restrict__ d_x8,    /* [8, 512] of int8x4 */
    const float* __restrict__ d_sc,       /* [8] */
    const float* __restrict__ d_sum,      /* [8] */
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t M, uint32_t V,
    int32_t* __restrict__ cands_out)      /* [M, kDfPrunedBatchCTAs * kDfPrunedBatchCtaK] */
{
    __shared__ float s_sc[8];
    __shared__ float s_sum[8];
    __shared__ union {
        struct {
            uint4  p01[4][16][8]; /* 8,192 B: 4 warps x 16 rows x 128B (full DRAM cacheline!) */
            float2 meta[4][16];   /*   512 B */
        } stg;
        struct {
            float   v[8][4][8][3]; /* 3,072 B */
            int32_t i[8][4][8][3]; /* 3,072 B */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;   /* 0..3 */
    const uint32_t lane = tid & 31u;  /* 0..31 */
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    if (tid < 8u) {
        s_sc[tid]  = (tid < M) ? d_sc[tid]  : 0.0f;
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t m_even = tid4 * 2u;
    const uint32_t m_odd  = m_even + 1u;
    const float    sc_e   = s_sc[m_even];
    const float    sc_o   = s_sc[m_odd];
    const float    sm_e   = s_sum[m_even];
    const float    sm_o   = s_sum[m_odd];

    float   ev0 = -INFINITY, ev1 = -INFINITY, ev2 = -INFINITY;
    int32_t ei0 = 0x7FFFFFFF, ei1 = 0x7FFFFFFF, ei2 = 0x7FFFFFFF;
    float   ov0 = -INFINITY, ov1 = -INFINITY, ov2 = -INFINITY;
    int32_t oi0 = 0x7FFFFFFF, oi1 = 0x7FFFFFFF, oi2 = 0x7FFFFFFF;

    auto push_top3 = [](float& v0, float& v1, float& v2,
                        int32_t& i0, int32_t& i1, int32_t& i2,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v2) {
            if (val > v1) {
                v2 = v1; i2 = i1;
                if (val > v0) {
                    v1 = v0; i1 = i0;
                    v0 = val; i0 = id;
                } else {
                    v1 = val; i1 = id;
                }
            } else {
                v2 = val; i2 = id;
            }
        }
    };

    const uint32_t* x_row = d_x8 + (uint64_t)gid * 512u;
    const uint64_t  pol   = l2_evict_first_policy();
    const uint32_t  r_step = gridDim.x * 64u;
    const uint32_t  sh_lo  = tid4 * 4u;
    const uint32_t  sh_hi  = (tid4 + 4u) * 4u;

    for (uint32_t r0 = (blockIdx.x * 4u + warp) * 16u; r0 < V; r0 += r_step) {
        if (lane < 16u) {
            const uint32_t gr = r0 + lane;
            sm.stg.meta[warp][lane] = (gr < V)
                ? *(const float2*)&meta01[gr]
                : make_float2(0.0f, 0.0f);
        }

        int c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;
        int c1_0 = 0, c1_1 = 0, c1_2 = 0, c1_3 = 0;

        #pragma unroll
        for (uint32_t w0 = 0u; w0 < 32u; w0 += 8u) {
            #pragma unroll
            for (uint32_t q = 0u; q < 2u; ++q) {
                const uint32_t idx = lane + (q << 5); /* 0..63 -> 16 rows x 4 uint8 (256-bit!) */
                const uint32_t rr  = idx >> 2;
                const uint32_t ll2 = (idx & 3u) << 1;
                const uint32_t gr  = r0 + rr;
                if (gr < V) {
                    uint4 lo, hi;
                    ld_evict_first_256b_u8(plane01 + (uint64_t)gr * 32u + w0 + ll2, pol, lo, hi);
                    sm.stg.p01[warp][rr][ll2]      = lo;
                    sm.stg.p01[warp][rr][ll2 + 1u] = hi;
                } else {
                    sm.stg.p01[warp][rr][ll2]      = make_uint4(0u, 0u, 0u, 0u);
                    sm.stg.p01[warp][rr][ll2 + 1u] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncwarp();

            #pragma unroll 4
            for (uint32_t dw = 0u; dw < 8u; ++dw) {
                const uint32_t w  = w0 + dw;
                const uint4    p0 = sm.stg.p01[warp][gid][dw];
                const uint4    p1 = sm.stg.p01[warp][gid + 8u][dw];

                const uint32_t bx0 = __ldg(x_row + w * 16u + tid4);
                const uint32_t bx1 = __ldg(x_row + w * 16u + 4u + tid4);
                {
                    const uint32_t a0 = unpack4_bit_to_u8(p0.x >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(p1.x >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(p0.x >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(p1.x >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
                }
                {
                    const uint32_t a0 = unpack4_bit_to_u8(p0.z >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(p1.z >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(p0.z >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(p1.z >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c1_0), "+r"(c1_1), "+r"(c1_2), "+r"(c1_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
                }

                const uint32_t by0 = __ldg(x_row + w * 16u + 8u + tid4);
                const uint32_t by1 = __ldg(x_row + w * 16u + 12u + tid4);
                {
                    const uint32_t a0 = unpack4_bit_to_u8(p0.y >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(p1.y >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(p0.y >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(p1.y >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
                }
                {
                    const uint32_t a0 = unpack4_bit_to_u8(p0.w >> sh_lo);
                    const uint32_t a1 = unpack4_bit_to_u8(p1.w >> sh_lo);
                    const uint32_t a2 = unpack4_bit_to_u8(p0.w >> sh_hi);
                    const uint32_t a3 = unpack4_bit_to_u8(p1.w >> sh_hi);
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                        : "+r"(c1_0), "+r"(c1_1), "+r"(c1_2), "+r"(c1_3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
                }
            }
            __syncwarp();
        }

        const float2   mm0 = sm.stg.meta[warp][gid];
        const float2   mm1 = sm.stg.meta[warp][gid + 8u];
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        if (gr0 < V) {
            const float d0e = sc_e * fmaf(2.0f, (float)c0_0, -sm_e);
            const float d1e = sc_e * fmaf(2.0f, (float)c1_0, -sm_e);
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, fmaf(mm0.x, d0e, mm0.y * d1e), (int32_t)gr0);

            const float d0o = sc_o * fmaf(2.0f, (float)c0_1, -sm_o);
            const float d1o = sc_o * fmaf(2.0f, (float)c1_1, -sm_o);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, fmaf(mm0.x, d0o, mm0.y * d1o), (int32_t)gr0);
        }
        if (gr1 < V) {
            const float d0e = sc_e * fmaf(2.0f, (float)c0_2, -sm_e);
            const float d1e = sc_e * fmaf(2.0f, (float)c1_2, -sm_e);
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, fmaf(mm1.x, d0e, mm1.y * d1e), (int32_t)gr1);

            const float d0o = sc_o * fmaf(2.0f, (float)c0_3, -sm_o);
            const float d1o = sc_o * fmaf(2.0f, (float)c1_3, -sm_o);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, fmaf(mm1.x, d0o, mm1.y * d1o), (int32_t)gr1);
        }
    }
    __syncthreads();

    /* Epilogue: 4 warps x 8 gid x top-3 = 96 candidates/row -> 32-lane warp-argmax top-4! */
    sm.merge.v[m_even][warp][gid][0] = ev0; sm.merge.i[m_even][warp][gid][0] = ei0;
    sm.merge.v[m_even][warp][gid][1] = ev1; sm.merge.i[m_even][warp][gid][1] = ei1;
    sm.merge.v[m_even][warp][gid][2] = ev2; sm.merge.i[m_even][warp][gid][2] = ei2;
    sm.merge.v[m_odd][warp][gid][0]  = ov0; sm.merge.i[m_odd][warp][gid][0]  = oi0;
    sm.merge.v[m_odd][warp][gid][1]  = ov1; sm.merge.i[m_odd][warp][gid][1]  = oi1;
    sm.merge.v[m_odd][warp][gid][2]  = ov2; sm.merge.i[m_odd][warp][gid][2]  = oi2;
    __syncthreads();

    const uint32_t cta_k = kDfPrunedC1CtaK;
    const uint32_t w_src = lane >> 3;
    const uint32_t g_src = lane & 7u;
    for (uint32_t m = warp; m < M; m += 4u) {
        float   v0 = sm.merge.v[m][w_src][g_src][0];
        float   v1 = sm.merge.v[m][w_src][g_src][1];
        float   v2 = sm.merge.v[m][w_src][g_src][2];
        int32_t i0 = sm.merge.i[m][w_src][g_src][0];
        int32_t i1 = sm.merge.i[m][w_src][g_src][1];
        int32_t i2 = sm.merge.i[m][w_src][g_src][2];

        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            float    bv = v0;
            int32_t  bi = i0;
            uint32_t bl = lane;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int32_t  oi = __shfl_xor_sync(0xffffffffu, bi, off);
                const uint32_t ol = __shfl_xor_sync(0xffffffffu, bl, off);
                if (topk_better(ov, oi, bv, bi)) {
                    bv = ov; bi = oi; bl = ol;
                }
            }
            if (lane == 0u) cands_out[base + k] = bi;
            if (lane == bl) {
                v0 = v1; i0 = i1;
                v1 = v2; i1 = i2;
                v2 = -INFINITY; i2 = 0x7FFFFFFF;
            }
        }
    }
}

/* Weight-shared Batched 2-bit Plane01 Pass-1 Top-K for M = B * 7 rows using SM121 INT8 Tensor Core
 * (mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32): full 8-bit x precision, 127 MB plane01 read ONCE,
 * zero warp shuffles, register-resident top-3 tracking per lane, 0 spills! */
template <uint32_t MAX_M>
__global__ void __launch_bounds__(((MAX_M + 7u) / 8u) * 32u)
dflash2_pruned_pass1_topk_batch_kernel(
    const uint32_t* __restrict__ d_x8,    /* [M, 512] of int8x4 */
    const float* __restrict__ d_sc,       /* [M] */
    const float* __restrict__ d_sum,      /* [M] */
    const uint4* __restrict__ plane01,
    const float4* __restrict__ meta01,
    uint32_t M, uint32_t V,
    int32_t* __restrict__ cands_out)
{
    constexpr uint32_t kNumGroups = (MAX_M + 7u) / 8u;
    constexpr uint32_t kPadM      = kNumGroups * 8u;
    constexpr uint32_t kThreads   = kNumGroups * 32u;
    constexpr uint32_t kLaneK     = 3u;

    __shared__ float  s_sc[kPadM];
    __shared__ float  s_sum[kPadM];
    __shared__ float2 s_meta[16];
    __shared__ union {
        uint4 p01[16][32]; /* 8192 B */
        struct {
            float   v[kPadM][8][kLaneK];             /* <= 3072 B */
            int32_t i[kPadM][8][kLaneK];             /* <= 3072 B */
            float   cv[kPadM][kDfPrunedBatchCtaK];   /* <= 512 B */
            int32_t ci[kPadM][kDfPrunedBatchCtaK];   /* <= 512 B */
        } merge;
    } sm;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (tid < kPadM) {
        s_sc[tid]  = (tid < M) ? d_sc[tid]  : 0.0f;
        s_sum[tid] = (tid < M) ? d_sum[tid] : 0.0f;
    }
    __syncthreads();

    const uint32_t m_base = warp * 8u;
    const uint32_t m_col  = m_base + gid;
    const uint32_t m_even = m_base + tid4 * 2u;
    const uint32_t m_odd  = m_even + 1u;
    const float    sc_e   = s_sc[m_even];
    const float    sc_o   = s_sc[m_odd];
    const float    sm_e   = s_sum[m_even];
    const float    sm_o   = s_sum[m_odd];

    float   ev0 = -INFINITY, ev1 = -INFINITY, ev2 = -INFINITY;
    int32_t ei0 = 0x7FFFFFFF, ei1 = 0x7FFFFFFF, ei2 = 0x7FFFFFFF;
    float   ov0 = -INFINITY, ov1 = -INFINITY, ov2 = -INFINITY;
    int32_t oi0 = 0x7FFFFFFF, oi1 = 0x7FFFFFFF, oi2 = 0x7FFFFFFF;

    auto push_top3 = [](float& v0, float& v1, float& v2,
                        int32_t& i0, int32_t& i1, int32_t& i2,
                        float val, int32_t id) __attribute__((always_inline)) {
        if (val > v2) {
            if (val > v1) {
                v2 = v1; i2 = i1;
                if (val > v0) {
                    v1 = v0; i1 = i0;
                    v0 = val; i0 = id;
                } else {
                    v1 = val; i1 = id;
                }
            } else {
                v2 = val; i2 = id;
            }
        }
    };

    const uint32_t* x_row = d_x8 + (uint64_t)m_col * 512u;
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t r_step = gridDim.x * 16u;
    const uint32_t sh_lo = tid4 * 4u;
    const uint32_t sh_hi = (tid4 + 4u) * 4u;

    for (uint32_t r0 = blockIdx.x * 16u; r0 < V; r0 += r_step) {
        /* 1. Cooperatively load 16 vocab rows of plane01 (128B coalesced) + meta01 */
        #pragma unroll
        for (uint32_t idx = tid; idx < 512u; idx += kThreads) {
            const uint32_t rr = idx >> 5;
            const uint32_t ll = idx & 31u;
            const uint32_t gr = r0 + rr;
            sm.p01[rr][ll] = (gr < V) ? ld_evict_first_u4(plane01 + (uint64_t)gr * 32u + ll, pol)
                                      : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 16u) {
            const uint32_t gr = r0 + tid;
            if (gr < V) {
                const float4 mm = meta01[gr];
                s_meta[tid] = make_float2(mm.x, mm.y);
            } else {
                s_meta[tid] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

        /* 2. SM121 INT8 Tensor Core m16n8k32.u8.s8 across 2048 dims (64 x k=32) */
        int c0_0 = 0, c0_1 = 0, c0_2 = 0, c0_3 = 0;
        int c1_0 = 0, c1_1 = 0, c1_2 = 0, c1_3 = 0;

        #pragma unroll 4
        for (uint32_t w = 0u; w < 32u; ++w) {
            const uint4 p0 = sm.p01[gid][w];
            const uint4 p1 = sm.p01[gid + 8u][w];

            const uint32_t bx0 = __ldg(x_row + w * 16u + tid4);
            const uint32_t bx1 = __ldg(x_row + w * 16u + 4u + tid4);
            {
                const uint32_t a0 = unpack4_bit_to_u8(p0.x >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(p1.x >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(p0.x >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(p1.x >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
            }
            {
                const uint32_t a0 = unpack4_bit_to_u8(p0.z >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(p1.z >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(p0.z >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(p1.z >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c1_0), "+r"(c1_1), "+r"(c1_2), "+r"(c1_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(bx0), "r"(bx1));
            }

            const uint32_t by0 = __ldg(x_row + w * 16u + 8u + tid4);
            const uint32_t by1 = __ldg(x_row + w * 16u + 12u + tid4);
            {
                const uint32_t a0 = unpack4_bit_to_u8(p0.y >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(p1.y >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(p0.y >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(p1.y >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c0_0), "+r"(c0_1), "+r"(c0_2), "+r"(c0_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
            }
            {
                const uint32_t a0 = unpack4_bit_to_u8(p0.w >> sh_lo);
                const uint32_t a1 = unpack4_bit_to_u8(p1.w >> sh_lo);
                const uint32_t a2 = unpack4_bit_to_u8(p0.w >> sh_hi);
                const uint32_t a3 = unpack4_bit_to_u8(p1.w >> sh_hi);
                asm volatile(
                    "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+r"(c1_0), "+r"(c1_1), "+r"(c1_2), "+r"(c1_3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(by0), "r"(by1));
            }
        }

        const float2 mm0 = s_meta[gid];
        const float2 mm1 = s_meta[gid + 8u];
        const uint32_t gr0 = r0 + gid;
        const uint32_t gr1 = gr0 + 8u;

        if (gr0 < V) {
            const float d0e = sc_e * fmaf(2.0f, (float)c0_0, -sm_e);
            const float d1e = sc_e * fmaf(2.0f, (float)c1_0, -sm_e);
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, fmaf(mm0.x, d0e, mm0.y * d1e), (int32_t)gr0);

            const float d0o = sc_o * fmaf(2.0f, (float)c0_1, -sm_o);
            const float d1o = sc_o * fmaf(2.0f, (float)c1_1, -sm_o);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, fmaf(mm0.x, d0o, mm0.y * d1o), (int32_t)gr0);
        }
        if (gr1 < V) {
            const float d0e = sc_e * fmaf(2.0f, (float)c0_2, -sm_e);
            const float d1e = sc_e * fmaf(2.0f, (float)c1_2, -sm_e);
            push_top3(ev0, ev1, ev2, ei0, ei1, ei2, fmaf(mm1.x, d0e, mm1.y * d1e), (int32_t)gr1);

            const float d0o = sc_o * fmaf(2.0f, (float)c0_3, -sm_o);
            const float d1o = sc_o * fmaf(2.0f, (float)c1_3, -sm_o);
            push_top3(ov0, ov1, ov2, oi0, oi1, oi2, fmaf(mm1.x, d0o, mm1.y * d1o), (int32_t)gr1);
        }
        __syncthreads();
    }

    /* 3. Epilogue: merge 8 gid-lanes x top-3 = 24 candidates per m into top kDfPrunedCtaK (=8) */
    sm.merge.v[m_even][gid][0] = ev0; sm.merge.i[m_even][gid][0] = ei0;
    sm.merge.v[m_even][gid][1] = ev1; sm.merge.i[m_even][gid][1] = ei1;
    sm.merge.v[m_even][gid][2] = ev2; sm.merge.i[m_even][gid][2] = ei2;
    sm.merge.v[m_odd][gid][0]  = ov0; sm.merge.i[m_odd][gid][0]  = oi0;
    sm.merge.v[m_odd][gid][1]  = ov1; sm.merge.i[m_odd][gid][1]  = oi1;
    sm.merge.v[m_odd][gid][2]  = ov2; sm.merge.i[m_odd][gid][2]  = oi2;
    __syncthreads();

    if (tid < M) {
        const uint32_t cta_k = kDfPrunedBatchCtaK;
        const uint32_t m = tid;
        float*   cv = sm.merge.cv[m];
        int32_t* ci = sm.merge.ci[m];
        for (uint32_t k = 0u; k < cta_k; ++k) {
            cv[k] = -INFINITY;
            ci[k] = 0x7FFFFFFF;
        }
        for (uint32_t g = 0; g < 8u; ++g) {
            #pragma unroll
            for (uint32_t k = 0; k < kLaneK; ++k) {
                const int32_t id = sm.merge.i[m][g][k];
                if (id != 0x7FFFFFFF) {
                    insert_topk_desc(cv, ci, (int)cta_k, sm.merge.v[m][g][k], id);
                }
            }
        }
        const uint64_t base = ((uint64_t)m * gridDim.x + blockIdx.x) * cta_k;
        for (uint32_t k = 0u; k < cta_k; ++k) {
            cands_out[base + k] = ci[k];
        }
    }
}

__global__ void __launch_bounds__(128)
dflash2_pruned_exact_fp8_stage1_kernel(
    const __nv_bfloat16* __restrict__ pred_h, /* [M, 2048] */
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ cands_in,     /* [M, total_cands] */
    uint32_t total_cands_or_ctas, uint32_t top_k,
    float* __restrict__ stage_vals,           /* [M, out_stride, top_k] */
    int32_t* __restrict__ stage_ids,
    uint32_t stage_chunks_stride = 0u,
    const uint32_t* __restrict__ d_active_vocab = nullptr)
{
    const uint32_t total_cands = d_active_vocab
        ? (total_cands_or_ctas * df2_short_cta_k(*d_active_vocab))
        : total_cands_or_ctas;
    constexpr uint32_t kWarps = 4u;
    constexpr uint32_t kMaxK  = 16u;
    __shared__ uint4   sm_x[256]; /* 4 KiB: 2048 BF16s packed as 256 uint4 -> 2x smaller SMEM & higher occupancy! */
    __shared__ float   sm_vals[kWarps][kMaxK];
    __shared__ int32_t sm_ids[kWarps][kMaxK];
    __shared__ float   sm_kth[kWarps];
    __shared__ int32_t sm_kth_id[kWarps];

    const uint32_t m    = blockIdx.x;
    const uint32_t s    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint4* h_row_u4 = (const uint4*)(pred_h + (uint64_t)m * 2048u);
    sm_x[tid]        = h_row_u4[tid];
    sm_x[tid + 128u] = h_row_u4[tid + 128u];
    if (lane < top_k) {
        sm_vals[warp][lane] = -INFINITY;
        sm_ids[warp][lane]  = 0x7FFFFFFF;
    }
    if (lane == 0u) {
        sm_kth[warp]    = -INFINITY;
        sm_kth_id[warp] = 0x7FFFFFFF;
    }
    __syncthreads();
    df2_pdl_wait();

    const uint32_t stage2_s = gridDim.y;
    const uint32_t per_s = total_cands / stage2_s;
    const uint32_t c0 = s * per_s;
    const uint32_t c1 = (s + 1u == stage2_s) ? total_cands : (c0 + per_s);
    const int32_t* row_cands = cands_in + (uint64_t)m * total_cands;
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t ci = c0 + warp; ci < c1; ci += kWarps) {
        const int32_t r = row_cands[ci];
        if (r == 0x7FFFFFFF) continue;
        const uint4* w_row = (const uint4*)(w_data + (uint64_t)r * 2048u);
        float acc = 0.0f;
        #pragma unroll
        for (uint32_t it = 0; it < 4u; ++it) {
            const uint32_t k16 = it * 32u + lane;
            const uint4 wv = ld_evict_first_u4(w_row + k16, pol);
            const float4 fw0 = e4m3x4_to_f32x4(wv.x);
            const float4 fw1 = e4m3x4_to_f32x4(wv.y);
            const float4 fw2 = e4m3x4_to_f32x4(wv.z);
            const float4 fw3 = e4m3x4_to_f32x4(wv.w);
            const uint4 xa = sm_x[k16 << 1];
            const uint4 xb = sm_x[(k16 << 1) + 1u];
            acc = fmaf(fw0.x, bf16x2_lo_f32(xa.x), fmaf(fw0.y, bf16x2_hi_f32(xa.x),
                  fmaf(fw0.z, bf16x2_lo_f32(xa.y), fmaf(fw0.w, bf16x2_hi_f32(xa.y), acc))));
            acc = fmaf(fw1.x, bf16x2_lo_f32(xa.z), fmaf(fw1.y, bf16x2_hi_f32(xa.z),
                  fmaf(fw1.z, bf16x2_lo_f32(xa.w), fmaf(fw1.w, bf16x2_hi_f32(xa.w), acc))));
            acc = fmaf(fw2.x, bf16x2_lo_f32(xb.x), fmaf(fw2.y, bf16x2_hi_f32(xb.x),
                  fmaf(fw2.z, bf16x2_lo_f32(xb.y), fmaf(fw2.w, bf16x2_hi_f32(xb.y), acc))));
            acc = fmaf(fw3.x, bf16x2_lo_f32(xb.z), fmaf(fw3.y, bf16x2_hi_f32(xb.z),
                  fmaf(fw3.z, bf16x2_lo_f32(xb.w), fmaf(fw3.w, bf16x2_hi_f32(xb.w), acc))));
        }
        const float val = warp_sum(acc) * w_scales[r];
        if (lane == 0u && topk_better(val, r, sm_kth[warp], sm_kth_id[warp])) {
            insert_topk_desc(sm_vals[warp], sm_ids[warp], (int)top_k, val, r);
            sm_kth[warp]    = sm_vals[warp][top_k - 1u];
            sm_kth_id[warp] = sm_ids[warp][top_k - 1u];
        }
    }
    __syncthreads();
    df2_pdl_trigger();

    if (tid == 0u) {
        for (uint32_t w = 1u; w < kWarps; ++w) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][k];
                if (id != 0x7FFFFFFF) {
                    insert_topk_desc(sm_vals[0], sm_ids[0], (int)top_k, sm_vals[w][k], id);
                }
            }
        }
        const uint32_t out_stride = (stage_chunks_stride > 0u) ? stage_chunks_stride : stage2_s;
        const uint64_t base = ((uint64_t)m * out_stride + s) * top_k;
        for (uint32_t k = 0; k < top_k; ++k) {
            stage_vals[base + k] = sm_vals[0][k];
            stage_ids[base + k]  = sm_ids[0][k];
        }
    }
}

/* Track 35B: SM121 BF16 Tensor-Core Exact FP8 Dynamic Supplement Top-K kernel (<=512 rare/special rows).
 * Scores 16 supplement FP8 rows x all num_pred (<=7) slots simultaneously via mma_m16n8k16_bf16_f32
 * with exact e4m3->bf16 hardware conversion (e4m3x4_to_bf16x2x2_sm121), slashing ~30 us -> ~5 us! */
__global__ void __launch_bounds__(128)
dflash2_supp_exact_fp8_kernel(
    const __nv_bfloat16* __restrict__ pred_h, /* [B * num_pred, 2048] */
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const int32_t* __restrict__ supp_ids_all, /* [B, DFLASH2_MAX_SUPP] */
    const uint32_t* __restrict__ supp_meta_all, /* [B, 4] */
    const uint32_t* __restrict__ d_active_vocab,
    uint32_t num_pred, uint32_t full_V, uint32_t top_k,
    uint32_t stage2_s, uint32_t total_chunks,
    float* __restrict__ stage_vals,           /* [B * num_pred, total_chunks, top_k] */
    int32_t* __restrict__ stage_ids)
{
    constexpr uint32_t kK     = 2048u;
    constexpr uint32_t kWarps = 4u;
    constexpr uint32_t kMaxM  = 7u;
    constexpr uint32_t kMaxK  = 16u;

    const uint32_t s   = blockIdx.x;
    const uint32_t ch  = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const uint32_t V_scan = d_active_vocab ? min(full_V, *d_active_vocab) : full_V;
    const uint32_t n_supp = min(supp_meta_all[(uint64_t)s * 4u + 0u], DFLASH2_MAX_SUPP);
    const uint32_t n_ch   = gridDim.y;
    const uint32_t per    = (n_supp + n_ch - 1u) / n_ch;
    const uint32_t i0     = ch * per;
    const uint32_t i1     = min(n_supp, i0 + per);

    if (V_scan >= full_V || i0 >= i1) {
        if (tid < num_pred) {
            const uint32_t m_glob = s * num_pred + tid;
            const uint64_t base = ((uint64_t)m_glob * total_chunks + (stage2_s + ch)) * top_k;
            for (uint32_t k = 0u; k < top_k; ++k) {
                stage_vals[base + k] = -INFINITY;
                stage_ids[base + k]  = 0x7FFFFFFF;
            }
        }
        return;
    }

    __shared__ uint2   sm_x[kMaxM][513]; /* 28,728 B: [m][c4] padded stride 513 avoids 8-way bank conflict */
    __shared__ float   sm_vals[kWarps][kMaxM][kMaxK];
    __shared__ int32_t sm_ids[kWarps][kMaxM][kMaxK];
    __shared__ float   sm_kth[kWarps][kMaxM];
    __shared__ int32_t sm_kth_id[kWarps][kMaxM];
    __shared__ float   sm_bv[kWarps][8][16]; /* 2,048 B: per-warp 16-row TC batch output */
    __shared__ int32_t sm_br[kWarps][16];    /*   256 B: per-warp 16-row token IDs (-1 if skipped) */

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    /* Load pred_h[s, 0..num_pred-1, 0..2047] into sm_x via coalesced 128-bit uint4 loads */
    const uint4* src_u4 = (const uint4*)(pred_h + (uint64_t)s * num_pred * kK);
    const uint32_t total_u4 = num_pred * 256u;
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        const uint32_t m  = i >> 8;
        const uint32_t c8 = (i & 255u) << 1;
        const uint4 v = src_u4[i];
        sm_x[m][c8]      = make_uint2(v.x, v.y);
        sm_x[m][c8 + 1u] = make_uint2(v.z, v.w);
    }

    for (uint32_t m = 0u; m < num_pred; ++m) {
        if (lane < top_k) {
            sm_vals[warp][m][lane] = -INFINITY;
            sm_ids[warp][m][lane]  = 0x7FFFFFFF;
        }
        if (lane == 0u) {
            sm_kth[warp][m]    = -INFINITY;
            sm_kth_id[warp][m] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const int32_t* s_ids = supp_ids_all + (uint64_t)s * DFLASH2_MAX_SUPP;
    for (uint32_t idx_base = i0 + warp * 16u; idx_base < i1; idx_base += kWarps * 16u) {
        const uint32_t idx0 = idx_base + g;
        const uint32_t idx1 = idx0 + 8u;
        const int32_t raw0  = (idx0 < i1) ? s_ids[idx0] : -1;
        const int32_t raw1  = (idx1 < i1) ? s_ids[idx1] : -1;
        const bool valid0   = (raw0 >= 0 && (uint32_t)raw0 >= V_scan && (uint32_t)raw0 < full_V);
        const bool valid1   = (raw1 >= 0 && (uint32_t)raw1 >= V_scan && (uint32_t)raw1 < full_V);
        if (!__any_sync(0xFFFFFFFFu, valid0 || valid1)) continue;

        const int32_t r0 = valid0 ? raw0 : -1;
        const int32_t r1 = valid1 ? raw1 : -1;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        #pragma unroll 4
        for (uint32_t k0 = 0u; k0 < kK; k0 += 128u) {
            const uint32_t k_lane = k0 + t * 32u;
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            if (valid0) {
                const uint4* p0 = (const uint4*)(w_data + (uint64_t)r0 * kK + k_lane);
                w0a = __ldg(p0);
                w0b = __ldg(p0 + 1u);
            }
            if (valid1) {
                const uint4* p1 = (const uint4*)(w_data + (uint64_t)r1 * kK + k_lane);
                w1a = __ldg(p1);
                w1b = __ldg(p1 + 1u);
            }
            const uint32_t w0_arr[8] = {w0a.x, w0a.y, w0a.z, w0a.w, w0b.x, w0b.y, w0b.z, w0b.w};
            const uint32_t w1_arr[8] = {w1a.x, w1a.y, w1a.z, w1a.w, w1b.x, w1b.y, w1b.z, w1b.w};
            const uint32_t c_base = (k0 >> 2) + t * 8u;
            #pragma unroll
            for (uint32_t p = 0u; p < 8u; ++p) {
                uint32_t a0, a2, a1, a3;
                e4m3x4_to_bf16x2x2_sm121(w0_arr[p], a0, a2);
                e4m3x4_to_bf16x2x2_sm121(w1_arr[p], a1, a3);
                const uint2 xv = (g < num_pred) ? sm_x[g][c_base + p] : make_uint2(0u, 0u);
                mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
            }
        }

        const float sc0 = valid0 ? w_scales[r0] : 0.0f;
        const float sc1 = valid1 ? w_scales[r1] : 0.0f;
        if (t == 0u) {
            sm_br[warp][g]      = r0;
            sm_br[warp][g + 8u] = r1;
        }
        sm_bv[warp][2u * t][g]           = d0 * sc0;
        sm_bv[warp][2u * t + 1u][g]      = d1 * sc0;
        sm_bv[warp][2u * t][g + 8u]      = d2 * sc1;
        sm_bv[warp][2u * t + 1u][g + 8u] = d3 * sc1;
        __syncwarp();

        if (lane < num_pred) {
            const uint32_t m = lane;
            float kth_v    = sm_kth[warp][m];
            int32_t kth_id = sm_kth_id[warp][m];
            #pragma unroll
            for (uint32_t j = 0u; j < 16u; ++j) {
                const int32_t r = sm_br[warp][j];
                if (r >= 0) {
                    const float val = sm_bv[warp][m][j];
                    if (topk_better(val, r, kth_v, kth_id)) {
                        insert_topk_desc(sm_vals[warp][m], sm_ids[warp][m], (int)top_k, val, r);
                        kth_v  = sm_vals[warp][m][top_k - 1u];
                        kth_id = sm_ids[warp][m][top_k - 1u];
                    }
                }
            }
            sm_kth[warp][m]    = kth_v;
            sm_kth_id[warp][m] = kth_id;
        }
        __syncwarp();
    }
    __syncthreads();

    if (tid < num_pred) {
        const uint32_t m = tid;
        for (uint32_t w = 1u; w < kWarps; ++w) {
            for (uint32_t k = 0u; k < top_k; ++k) {
                const int32_t id = sm_ids[w][m][k];
                if (id != 0x7FFFFFFF) {
                    insert_topk_desc(sm_vals[0][m], sm_ids[0][m], (int)top_k, sm_vals[w][m][k], id);
                }
            }
        }
        const uint32_t m_glob = s * num_pred + m;
        const uint64_t base = ((uint64_t)m_glob * total_chunks + (stage2_s + ch)) * top_k;
        for (uint32_t k = 0u; k < top_k; ++k) {
            stage_vals[base + k] = sm_vals[0][m][k];
            stage_ids[base + k]  = sm_ids[0][m][k];
        }
    }
}

/* ============================================================================
 * Fused 7-Row LM Head + Per-CTA Top-K (FP8_ROW and BF16) + Stage-2 Merge
 * ============================================================================ */

template <bool IS_FP8>
__global__ void __launch_bounds__(128)
dflash2_lm_head_topk_d2048_kernel(
    const __nv_bfloat16* __restrict__ pred_h, /* [M, 2048] */
    const void* __restrict__ w_data,
    const float* __restrict__ w_scales,
    uint32_t M, uint32_t V, uint32_t top_k,
    float* __restrict__ stage_vals,    /* [M, kTopkBlocks, top_k] */
    int32_t* __restrict__ stage_ids)   /* [M, kTopkBlocks, top_k] */
{
    constexpr uint32_t kK = 2048u;
    constexpr uint32_t kWarps = 4u;
    constexpr uint32_t kMaxM = 7u;
    constexpr uint32_t kMaxK = 16u;

    __shared__ __nv_bfloat16 sm_x[kMaxM][kK];
    __shared__ float   sm_vals[kWarps][kMaxM][kMaxK];
    __shared__ int32_t sm_ids[kWarps][kMaxM][kMaxK];
    __shared__ float   sm_kth[kWarps][kMaxM];
    __shared__ int32_t sm_kth_id[kWarps][kMaxM];

    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    /* Cooperative load of pred_h [M, 2048] into 28 KB shared memory */
    const uint32_t total_u4 = (M * kK) >> 3;
    const uint4* src_u4 = (const uint4*)pred_h;
    uint4* dst_u4 = (uint4*)&sm_x[0][0];
    for (uint32_t i = tid; i < total_u4; i += 128u) {
        dst_u4[i] = src_u4[i];
    }

    for (uint32_t m = 0; m < M; ++m) {
        if (lane < top_k) {
            sm_vals[warp][m][lane] = -INFINITY;
            sm_ids[warp][m][lane]  = 0x7FFFFFFF;
        }
        if (lane == 0u) {
            sm_kth[warp][m]    = -INFINITY;
            sm_kth_id[warp][m] = 0x7FFFFFFF;
        }
    }
    __syncthreads();

    const uint32_t chunk = (V + kTopkBlocks - 1u) / kTopkBlocks;
    const uint32_t r0 = blockIdx.x * chunk;
    const uint32_t r1 = min(V, r0 + chunk);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t r = r0 + warp; r < r1; r += kWarps) {
        float acc[kMaxM];
        #pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) acc[m] = 0.0f;

        if constexpr (IS_FP8) {
            const uint4* w_row = (const uint4*)((const uint8_t*)w_data + (uint64_t)r * kK);
            /* 2048 / 16 = 128 uint4 loads -> 4 iterations per warp lane */
            #pragma unroll
            for (uint32_t it = 0; it < 4u; ++it) {
                const uint32_t k16 = it * 32u + lane;
                const uint4 wv = ld_evict_first_u4(w_row + k16, pol);
                const float4 fw0 = e4m3x4_to_f32x4(wv.x);
                const float4 fw1 = e4m3x4_to_f32x4(wv.y);
                const float4 fw2 = e4m3x4_to_f32x4(wv.z);
                const float4 fw3 = e4m3x4_to_f32x4(wv.w);
                const uint32_t k_off = k16 << 1;
                #pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m) {
                    if (m < M) {
                        const uint4* xp = (const uint4*)&sm_x[m][0] + k_off;
                        const uint4 xa = xp[0];
                        const uint4 xb = xp[1];
                        float p = fmaf(fw0.x, bf16x2_lo_f32(xa.x),
                                  fmaf(fw0.y, bf16x2_hi_f32(xa.x),
                                  fmaf(fw0.z, bf16x2_lo_f32(xa.y),
                                  fmaf(fw0.w, bf16x2_hi_f32(xa.y),
                                  fmaf(fw1.x, bf16x2_lo_f32(xa.z),
                                  fmaf(fw1.y, bf16x2_hi_f32(xa.z),
                                  fmaf(fw1.z, bf16x2_lo_f32(xa.w),
                                       fw1.w * bf16x2_hi_f32(xa.w))))))));
                        p = fmaf(fw2.x, bf16x2_lo_f32(xb.x),
                            fmaf(fw2.y, bf16x2_hi_f32(xb.x),
                            fmaf(fw2.z, bf16x2_lo_f32(xb.y),
                            fmaf(fw2.w, bf16x2_hi_f32(xb.y),
                            fmaf(fw3.x, bf16x2_lo_f32(xb.z),
                            fmaf(fw3.y, bf16x2_hi_f32(xb.z),
                            fmaf(fw3.z, bf16x2_lo_f32(xb.w),
                            fmaf(fw3.w, bf16x2_hi_f32(xb.w), p))))))));
                        acc[m] += p;
                    }
                }
            }
        } else {
            const uint4* w_row = (const uint4*)((const __nv_bfloat16*)w_data + (uint64_t)r * kK);
            /* 2048 / 8 = 256 uint4 loads -> 8 iterations per warp lane */
            #pragma unroll
            for (uint32_t it = 0; it < 8u; ++it) {
                const uint32_t k8 = it * 32u + lane;
                const uint4 wv = ld_evict_first_u4(w_row + k8, pol);
                const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
                const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
                const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
                const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
                #pragma unroll
                for (uint32_t m = 0; m < kMaxM; ++m) {
                    if (m < M) {
                        const uint4 xv = ((const uint4*)&sm_x[m][0])[k8];
                        acc[m] += fmaf(w0, bf16x2_lo_f32(xv.x),
                                  fmaf(w1, bf16x2_hi_f32(xv.x),
                                  fmaf(w2, bf16x2_lo_f32(xv.y),
                                  fmaf(w3, bf16x2_hi_f32(xv.y),
                                  fmaf(w4, bf16x2_lo_f32(xv.z),
                                  fmaf(w5, bf16x2_hi_f32(xv.z),
                                  fmaf(w6, bf16x2_lo_f32(xv.w),
                                       w7 * bf16x2_hi_f32(xv.w))))))));
                    }
                }
            }
        }

        const float sc = IS_FP8 ? w_scales[r] : 1.0f;
        #pragma unroll
        for (uint32_t m = 0; m < kMaxM; ++m) {
            if (m < M) {
                const float s = warp_sum(acc[m]) * sc;
                if (lane == 0u && topk_better(s, (int32_t)r, sm_kth[warp][m], sm_kth_id[warp][m])) {
                    insert_topk_desc(sm_vals[warp][m], sm_ids[warp][m], (int)top_k, s, (int32_t)r);
                    sm_kth[warp][m]    = sm_vals[warp][m][top_k - 1u];
                    sm_kth_id[warp][m] = sm_ids[warp][m][top_k - 1u];
                }
            }
        }
    }
    __syncthreads();

    /* Merge 4 warps per m into block's top-k slot (threads 0..M-1) */
    if (tid < M) {
        const uint32_t m = tid;
        for (uint32_t w = 1u; w < kWarps; ++w) {
            for (uint32_t k = 0; k < top_k; ++k) {
                const int32_t id = sm_ids[w][m][k];
                if (id != 0x7FFFFFFF) {
                    insert_topk_desc(sm_vals[0][m], sm_ids[0][m], (int)top_k, sm_vals[w][m][k], id);
                }
            }
        }
        const uint64_t base = ((uint64_t)m * kTopkBlocks + blockIdx.x) * top_k;
        for (uint32_t k = 0; k < top_k; ++k) {
            stage_vals[base + k] = sm_vals[0][m][k];
            stage_ids[base + k]  = sm_ids[0][m][k];
        }
    }
}

static __device__ __forceinline__ void df2_bitonic_cas(
    float& v, int32_t& id, uint32_t lane, int dist, bool want_desc)
{
    const float   ov  = __shfl_xor_sync(0xFFFFFFFFu, v,  dist);
    const int32_t oid = __shfl_xor_sync(0xFFFFFFFFu, id, dist);
    const bool is_hi  = ((lane & (uint32_t)dist) != 0u);
    const bool take_other = (is_hi != want_desc) ? topk_better(ov, oid, v, id)
                                                 : topk_better(v, id, ov, oid);
    if (take_other) { v = ov; id = oid; }
}

static __device__ __forceinline__ void df2_warp_bitonic_sort32_desc(
    float& v, int32_t& id, uint32_t lane)
{
    /* 5-stage warp bitonic sort (32 lanes -> descending-best with exact lowest-ID tie-break) */
    df2_bitonic_cas(v, id, lane, 1, (lane & 2u) == 0u);
    const bool d4 = ((lane & 4u) == 0u);
    df2_bitonic_cas(v, id, lane, 2, d4);
    df2_bitonic_cas(v, id, lane, 1, d4);
    const bool d8 = ((lane & 8u) == 0u);
    df2_bitonic_cas(v, id, lane, 4, d8);
    df2_bitonic_cas(v, id, lane, 2, d8);
    df2_bitonic_cas(v, id, lane, 1, d8);
    const bool d16 = ((lane & 16u) == 0u);
    df2_bitonic_cas(v, id, lane, 8, d16);
    df2_bitonic_cas(v, id, lane, 4, d16);
    df2_bitonic_cas(v, id, lane, 2, d16);
    df2_bitonic_cas(v, id, lane, 1, d16);
    df2_bitonic_cas(v, id, lane, 16, true);
    df2_bitonic_cas(v, id, lane, 8,  true);
    df2_bitonic_cas(v, id, lane, 4,  true);
    df2_bitonic_cas(v, id, lane, 2,  true);
    df2_bitonic_cas(v, id, lane, 1,  true);
}

static __device__ __forceinline__ void df2_warp_bitonic_merge32_desc(
    float& v, int32_t& id, uint32_t lane)
{
    df2_bitonic_cas(v, id, lane, 16, true);
    df2_bitonic_cas(v, id, lane, 8,  true);
    df2_bitonic_cas(v, id, lane, 4,  true);
    df2_bitonic_cas(v, id, lane, 2,  true);
    df2_bitonic_cas(v, id, lane, 1,  true);
}

__global__ void __launch_bounds__(256)
dflash2_topk_merge_kernel(
    const float* __restrict__ stage_vals,
    const int32_t* __restrict__ stage_ids,
    uint32_t num_chunks, uint32_t top_k,
    float output_multiplier, float pre_softcap,
    int32_t* __restrict__ cand_ids_out,
    float* __restrict__ unary_logits_out)
{
    const uint32_t row = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t total = num_chunks * top_k;

    __shared__ float   sm_vals[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_ids[DFLASH2_MAX_TOPK];
    __shared__ float   sm_cvals[256];
    __shared__ int32_t sm_cids[256];
    __shared__ int     sm_count;
    __shared__ float   sm_kth_val;
    __shared__ int32_t sm_kth_id;

    df2_pdl_wait();
    const uint64_t row_off = (uint64_t)row * total;

    if (total <= 256u && top_k <= 16u) {
        /* 5-stage warp bitonic topk16 merge: 2..3 __syncthreads() total (vs 33 serial), 100% bit-exact! */
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        int32_t my_id = (tid < total) ? stage_ids[row_off + tid] : 0x7FFFFFFF;
        float   my_v  = (tid < total && my_id != 0x7FFFFFFF) ? stage_vals[row_off + tid] : -INFINITY;
        if (my_v != my_v) { my_v = -INFINITY; my_id = 0x7FFFFFFF; }

        uint32_t base_off = 0u;
        if (total > 128u) {
            df2_warp_bitonic_sort32_desc(my_v, my_id, lane);
            if (lane < 16u) {
                sm_cvals[warp * 16u + lane] = my_v;
                sm_cids[warp * 16u + lane]  = my_id;
            }
            __syncthreads();

            if (warp < 4u) {
                const uint32_t src = (lane < 16u) ? (warp * 32u + lane) : (warp * 32u + 16u + (31u - lane));
                my_v  = sm_cvals[src];
                my_id = sm_cids[src];
                df2_warp_bitonic_merge32_desc(my_v, my_id, lane);
                if (lane < 16u) {
                    sm_cvals[128u + warp * 16u + lane] = my_v;
                    sm_cids[128u + warp * 16u + lane]  = my_id;
                }
            }
            __syncthreads();
            base_off = 128u;
        } else {
            if (warp < 4u) {
                df2_warp_bitonic_sort32_desc(my_v, my_id, lane);
                if (lane < 16u) {
                    sm_cvals[warp * 16u + lane] = my_v;
                    sm_cids[warp * 16u + lane]  = my_id;
                }
            }
            __syncthreads();
            base_off = 0u;
        }

        const uint32_t next_off = base_off ^ 128u;
        if (warp < 2u) {
            const uint32_t src = base_off + ((lane < 16u) ? (warp * 32u + lane) : (warp * 32u + 16u + (31u - lane)));
            my_v  = sm_cvals[src];
            my_id = sm_cids[src];
            df2_warp_bitonic_merge32_desc(my_v, my_id, lane);
            if (lane < 16u) {
                sm_cvals[next_off + warp * 16u + lane] = my_v;
                sm_cids[next_off + warp * 16u + lane]  = my_id;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            const uint32_t src = next_off + ((lane < 16u) ? lane : (16u + (31u - lane)));
            my_v  = sm_cvals[src];
            my_id = sm_cids[src];
            df2_warp_bitonic_merge32_desc(my_v, my_id, lane);
            df2_pdl_trigger();
            if (lane < top_k) {
                float v = my_v * output_multiplier;
                if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
                const uint64_t out_idx = (uint64_t)row * top_k + lane;
                cand_ids_out[out_idx]     = my_id;
                unary_logits_out[out_idx] = v;
            }
        } else {
            df2_pdl_trigger();
        }
        return;
    }

    if (tid < top_k) {
        sm_vals[tid] = -INFINITY;
        sm_ids[tid]  = 0x7FFFFFFF;
    }
    if (tid == 0u) {
        sm_count   = 0;
        sm_kth_val = -INFINITY;
        sm_kth_id  = 0x7FFFFFFF;
    }
    __syncthreads();

    if (total <= 256u) {
        /* Parallel warp+CTA argmax fast path (handles pruned stage1 total=96 -> 12x faster, bit-exact!) */
        __shared__ float    sm_wv[8];
        __shared__ int32_t  sm_wid[8];
        __shared__ uint32_t sm_wtid[8];
        __shared__ uint32_t sm_best_tid;

        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        int32_t my_id = (tid < total) ? stage_ids[row_off + tid] : 0x7FFFFFFF;
        float   my_v  = (tid < total && my_id != 0x7FFFFFFF) ? stage_vals[row_off + tid] : -INFINITY;

        for (uint32_t r = 0u; r < top_k; ++r) {
            float    bv   = my_v;
            int32_t  bid  = my_id;
            uint32_t btid = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float    ov   = __shfl_xor_sync(0xFFFFFFFFu, bv,   off);
                const int32_t  oid  = __shfl_xor_sync(0xFFFFFFFFu, bid,  off);
                const uint32_t otid = __shfl_xor_sync(0xFFFFFFFFu, btid, off);
                if (topk_better(ov, oid, bv, bid)) { bv = ov; bid = oid; btid = otid; }
            }
            if (lane == 0u) {
                sm_wv[warp]   = bv;
                sm_wid[warp]  = bid;
                sm_wtid[warp] = btid;
            }
            __syncthreads();
            if (warp == 0u) {
                float    wv   = (lane < 8u) ? sm_wv[lane]   : -INFINITY;
                int32_t  wid  = (lane < 8u) ? sm_wid[lane]  : 0x7FFFFFFF;
                uint32_t wtid = (lane < 8u) ? sm_wtid[lane] : 0xFFFFFFFFu;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    const float    ov   = __shfl_xor_sync(0xFFFFFFFFu, wv,   off);
                    const int32_t  oid  = __shfl_xor_sync(0xFFFFFFFFu, wid,  off);
                    const uint32_t otid = __shfl_xor_sync(0xFFFFFFFFu, wtid, off);
                    if (topk_better(ov, oid, wv, wid)) { wv = ov; wid = oid; wtid = otid; }
                }
                if (lane == 0u) {
                    sm_vals[r]  = wv;
                    sm_ids[r]   = wid;
                    sm_best_tid = wtid;
                }
            }
            __syncthreads();
            if (tid == sm_best_tid) {
                my_v  = -INFINITY;
                my_id = 0x7FFFFFFF;
            }
        }
    } else {
        for (uint32_t base = 0; base < total; base += 256u) {
            const uint32_t i = base + tid;
            const bool in_bounds = (i < total);
            const float v = in_bounds ? stage_vals[row_off + i] : -INFINITY;
            const int32_t id = in_bounds ? stage_ids[row_off + i] : 0x7FFFFFFF;
            const bool pass = in_bounds && (id != 0x7FFFFFFF) && topk_better(v, id, sm_kth_val, sm_kth_id);
            if (__syncthreads_or(pass)) {
                if (pass) {
                    const int slot = atomicAdd(&sm_count, 1);
                    sm_cvals[slot] = v;
                    sm_cids[slot]  = id;
                }
                __syncthreads();
                if (tid == 0u) {
                    const int n = sm_count;
                    for (int j = 0; j < n; ++j) {
                        insert_topk_desc(sm_vals, sm_ids, (int)top_k, sm_cvals[j], sm_cids[j]);
                    }
                    sm_kth_val = sm_vals[top_k - 1u];
                    sm_kth_id  = sm_ids[top_k - 1u];
                    sm_count   = 0;
                }
                __syncthreads();
            }
        }
    }

    df2_pdl_trigger();
    if (tid < top_k) {
        float v = sm_vals[tid] * output_multiplier;
        if (pre_softcap > 0.0f) v = pre_softcap * tanhf(v / pre_softcap);
        const uint64_t out_idx = (uint64_t)row * top_k + tid;
        cand_ids_out[out_idx]     = sm_ids[tid];
        unary_logits_out[out_idx] = v;
    }
}

static __device__ __forceinline__ float df2_tree_cost_ms(
    uint32_t k, float draft_delta_ms, bool gdn_bf16 = false, uint32_t cost_model = 1u)
{
    const uint32_t idx = (k < DFLASH2_MAX_TREE) ? k : (DFLASH2_MAX_TREE - 1u);
    const uint32_t gi  = gdn_bf16 ? 1u : 0u;
    if (cost_model != 0u) {
        return fmaxf(11.50f, kDf2TreeCostPost24B[gi][idx] + draft_delta_ms);
    }
    const float c0 = kDf2TreeCostLeg[gi][0] + draft_delta_ms;
    return fmaxf(12.50f, c0 + (kDf2TreeCostLeg[gi][idx] - kDf2TreeCostLeg[gi][0]) * 1.08f);
}

__global__ void __launch_bounds__(512)
dflash2_selector_walk_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    DFlash2DeviceParams* __restrict__ params,
    uint32_t slots, uint32_t top_k, uint32_t rank, float draft_delta_ms,
    const DFlash2DraftSampleCfg* __restrict__ lev_cfg = nullptr,
    DFlash2DraftDist* __restrict__ draft_dists = nullptr,
    uint32_t cost_model = 1u,
    uint32_t single_damp = 1u)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5;

    __shared__ float sm_ph[kMaxSelRank];
    __shared__ float sm_scores[DFLASH2_MAX_TOPK];
    __shared__ float sm_exp[DFLASH2_MAX_TOPK];
    __shared__ float sm_slot_p[DFLASH2_MAX_BLOCK];
    __shared__ int32_t sm_pred_tok;
    __shared__ uint32_t sm_do_branch;
    __shared__ float   sm_lev_s[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_id[DFLASH2_MAX_TOPK];
    __shared__ double  sm_lev_w[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_prev[DFLASH2_MAX_BATCH_W];
    /* Shared 51-node candidate tree in 2-checkpoint inline-fork DFS order:
     * 0:a1, 1:c1, 2:c2, 3:c'1, 4:a2, 5:d1, 6:d'1, 7:a3, 8:e1, 9:a4, 10:f1,
     * 11:a5, 12:g1, 13:a6, 14:h1, 15:a7,
     * [Step-2 chained extension: 16:i1, 17:a8, 18:j1, 19:a9, 20:k1, 21:a10,
     *  22:l1, 23:a11, 24:m1, 25:a12, 26:n1, 27:a13, 28:o1, 29:a14],
     * [Step-3 chained extension: 30:p1, 31:a15, 32:q1, 33:a16, 34:r1, 35:a17,
     *  36:s1, 37:a18, 38:t1, 39:a19, 40:u1, 41:a20, 42:v1, 43:a21],
     * 44:b1, 45:b2, 46:b3, 47:b4, 48:b'1, 49:b'2, 50:b''1 */
    __shared__ int32_t sm_ctok[DFLASH2_MAX_TREE_CANDS];
    __shared__ float   sm_cprob[DFLASH2_MAX_TREE_CANDS];
    __shared__ int8_t  sm_cpar[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint8_t sm_cdep[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint8_t sm_cord[64];
    __shared__ float   sm_cord_p[64];
    __shared__ int32_t sm_b_tok[3];
    __shared__ float   sm_b_p[3];

    df2_pdl_wait();
    const bool lev_active = (lev_cfg != nullptr && lev_cfg->active != 0u);
    if (draft_dists != nullptr && tid < DFLASH2_MAX_DRAFT_DISTS) {
        if (!lev_active || tid >= DFLASH2_MAX_DRAFT) {
            draft_dists[tid].k_eff = 0u;
        }
    }

    /* Sprint 32C: Prefetch slot-0 succ_codebook rows AND register-cache slots 1,2,3 for 0 extra DRAM reads on B/B'/C! */
    const bool use_sv_prefetch = (rank == 256u && top_k <= nwarps && slots > 0u);
    uint4 pref_sv = make_uint4(0u, 0u, 0u, 0u);
    uint4 sv_s1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sv_s2 = make_uint4(0u, 0u, 0u, 0u);
    uint4 sv_s3 = make_uint4(0u, 0u, 0u, 0u);
    if (use_sv_prefetch && warp < top_k) {
        const int32_t ctok0 = cand_ids[warp];
        pref_sv = *(const uint4*)(succ_codebook + (uint64_t)ctok0 * 256u + (lane << 3));
    }

    auto eval_slot = [&](uint32_t slot, bool has_pref_sv, int32_t next_pref_slot, bool use_reg_cache = false) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const uint64_t h_off = (uint64_t)slot * rank;
        const uint64_t p_off = (uint64_t)pred_tok * rank;

        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *(const uint4*)(pred_codebook + p_off + (tid << 3));
                const uint4 hv = *(const uint4*)(h_sel + h_off + (tid << 3));
                const uint32_t b0 = tid << 3;
                sm_ph[b0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[b0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[b0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[b0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[b0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[b0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[b0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[b0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            const uint64_t c_base = (uint64_t)slot * top_k;
            if (!use_reg_cache && !has_pref_sv && top_k <= nwarps && warp < top_k) {
                const int32_t cand_tok = cand_ids[c_base + warp];
                pref_sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
            }
            __syncthreads();

            const float4 ph0 = *(const float4*)(sm_ph + (lane << 3));
            const float4 ph1 = *(const float4*)(sm_ph + (lane << 3) + 4u);
            if (top_k <= nwarps) {
                if (warp < top_k) {
                    const uint4 sv = use_reg_cache
                        ? ((slot == 1u) ? sv_s1 : ((slot == 2u) ? sv_s2 : sv_s3))
                        : pref_sv;
                    if (!use_reg_cache) {
                        if (slot == 1u) sv_s1 = sv;
                        else if (slot == 2u) sv_s2 = sv;
                        else if (slot == 3u) sv_s3 = sv;
                        if (next_pref_slot >= 0) {
                            const int32_t next_tok = cand_ids[(uint64_t)(uint32_t)next_pref_slot * top_k + warp];
                            pref_sv = *(const uint4*)(succ_codebook + (uint64_t)next_tok * 256u + (lane << 3));
                        }
                    }
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[warp] = unary_logits[c_base + warp] + dot;
                }
            } else {
                for (uint32_t c = warp; c < top_k; c += nwarps) {
                    const int32_t cand_tok = cand_ids[c_base + c];
                    const uint4 sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
                }
            }
        } else {
            for (uint32_t r = tid; r < rank; r += blockDim.x) {
                sm_ph[r] = __bfloat162float(pred_codebook[p_off + r]) * __bfloat162float(h_sel[h_off + r]);
            }
            __syncthreads();

            const uint64_t c_base = (uint64_t)slot * top_k;
            for (uint32_t c = warp; c < top_k; c += nwarps) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint64_t s_off = (uint64_t)cand_tok * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    acc = fmaf(sm_ph[r], __bfloat162float(succ_codebook[s_off + r]), acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0u) {
                    sm_scores[c] = unary_logits[c_base + c] + dot;
                }
            }
        }
        __syncthreads();
    };

    __shared__ int32_t sm_idx4[4];
    __shared__ float   sm_val4[4];
    __shared__ int32_t sm_t4[4];
    __shared__ float   sm_p4[4];

    /* Bit-exact warp-0 parallel pick_top4 (all top_k <= 32 expf() in parallel, exact 0..top_k-1 sum order!) */
    auto pick_top4_w0 = [&](uint32_t slot) {
        if (warp != 0u) return;
        const bool in_range = (lane < top_k);
        const float lv = in_range ? sm_scores[lane] : -INFINITY;
        const bool is_nan = in_range && (lv != lv);
        const uint32_t nan_mask = __ballot_sync(0xFFFFFFFFu, is_nan);
        if (nan_mask == 0u && top_k <= 32u) {
            float vmax = lv;
            float vmin = in_range ? lv : INFINITY;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, off));
                vmin = fminf(vmin, __shfl_xor_sync(0xFFFFFFFFu, vmin, off));
            }
            if (in_range) sm_exp[lane] = expf(lv - vmax);
            __syncwarp();
            if (lane == 0u) {
                const uint64_t c_base = (uint64_t)slot * top_k;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) { sm_idx4[j] = -1; sm_val4[j] = -INFINITY; }
                float sum_exp = 0.0f;
                for (uint32_t c = 0u; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    sum_exp += sm_exp[c];
                    if (v > sm_val4[3]) {
                        int pos = 3;
                        while (pos > 0 && v > sm_val4[pos - 1]) {
                            sm_val4[pos] = sm_val4[pos - 1];
                            sm_idx4[pos] = sm_idx4[pos - 1];
                            --pos;
                        }
                        sm_val4[pos] = v;
                        sm_idx4[pos] = (int32_t)c;
                    }
                }
                sum_exp += 16.0f * expf(vmin - vmax);
                const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (sm_idx4[j] >= 0) {
                        sm_t4[j] = cand_ids[c_base + (uint32_t)sm_idx4[j]];
                        sm_p4[j] = sm_exp[sm_idx4[j]] * inv_sum;
                    } else {
                        sm_t4[j] = -1;
                        sm_p4[j] = 0.0f;
                    }
                }
            }
        } else if (lane == 0u) {
            const uint64_t c_base = (uint64_t)slot * top_k;
            for (uint32_t j = 0u; j < 4u; ++j) { sm_idx4[j] = -1; sm_val4[j] = -INFINITY; }
            float best_val = -INFINITY;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) { sm_idx4[0] = (int32_t)c; best_val = 0.0f; break; }
                if (c == 0u || v > best_val) best_val = v;
                if (v > sm_val4[3]) {
                    int pos = 3;
                    while (pos > 0 && v > sm_val4[pos - 1]) {
                        sm_val4[pos] = sm_val4[pos - 1];
                        sm_idx4[pos] = sm_idx4[pos - 1];
                        --pos;
                    }
                    sm_val4[pos] = v;
                    sm_idx4[pos] = (int32_t)c;
                }
            }
            float sum_exp = 0.0f, min_val = best_val;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v == v) { sum_exp += expf(v - best_val); if (v < min_val) min_val = v; }
            }
            sum_exp += 16.0f * expf(min_val - best_val);
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (sm_idx4[j] >= 0) {
                    sm_t4[j] = cand_ids[c_base + (uint32_t)sm_idx4[j]];
                    const float v = sm_scores[sm_idx4[j]];
                    sm_p4[j] = (v == v) ? (expf(v - best_val) * inv_sum) : 0.0f;
                } else { sm_t4[j] = -1; sm_p4[j] = 0.0f; }
            }
        }
    };

    if (tid < DFLASH2_MAX_TREE_CANDS) {
        sm_ctok[tid]  = -1;
        sm_cprob[tid] = 0.0f;
        sm_cpar[tid]  = -1;
        sm_cdep[tid]  = 1u;
    }
    if (tid == 0u) {
        sm_pred_tok = params->block_ids[0];
        sm_b_tok[0] = -1; sm_b_tok[1] = -1; sm_b_tok[2] = -1;
        sm_b_p[0]   = 0.0f; sm_b_p[1] = 0.0f; sm_b_p[2] = 0.0f;
    }

    /* 1. Main chain walk across slots [0..slots-1] + ALL 1-step forks off a1..a6 at ZERO extra eval_slot cost! */
    for (uint32_t slot = 0u; slot < slots; ++slot) {
        const int32_t next_slot = (use_sv_prefetch && slot + 1u < slots) ? (int32_t)(slot + 1u) : -1;
        eval_slot(slot, use_sv_prefetch, next_slot, false);
        if (!lev_active) {
            pick_top4_w0(slot);
        }
        if (tid == 0u) {
            if (lev_active) {
                DFlash2DraftDist* slot_dist =
                    (draft_dists != nullptr && slot < DFLASH2_MAX_DRAFT) ? (draft_dists + slot) : nullptr;
                const int32_t chosen = df2_shape_and_sample_slot_t0(
                    cand_ids + (uint64_t)slot * top_k, sm_scores, top_k, slot,
                    *lev_cfg, sm_lev_prev, sm_lev_s, sm_lev_id, sm_lev_w,
                    slot_dist, &sm_slot_p[slot]);
                params->draft_tokens[slot] = chosen;
                params->slot_prob[slot]    = sm_slot_p[slot];
                if (slot < DFLASH2_MAX_BATCH_W) sm_lev_prev[slot] = chosen;
                sm_pred_tok = chosen;
            } else {
                const int32_t chosen = (sm_t4[0] >= 0) ? sm_t4[0] : cand_ids[(uint64_t)slot * top_k];
                sm_slot_p[slot] = sm_p4[0];
                params->draft_tokens[slot] = chosen;
                params->slot_prob[slot]    = sm_p4[0];
                sm_pred_tok = chosen;

                const float sd1 = (single_damp != 0u) ? 1.0f : 0.95f;
                if (slot == 0u) {
                    sm_ctok[0]  = chosen;    sm_cpar[0]  = -1; sm_cdep[0]  = 1u; sm_cprob[0]  = sd1 * sm_p4[0];
                    sm_b_tok[0] = sm_t4[1];  sm_b_p[0]   = sd1 * sm_p4[1];
                    sm_b_tok[1] = sm_t4[2];  sm_b_p[1]   = sd1 * sm_p4[2];
                    sm_b_tok[2] = sm_t4[3];  sm_b_p[2]   = sd1 * sm_p4[3];
                } else if (slot == 1u) {
                    const float pa1 = sm_cprob[0];
                    sm_ctok[4]  = chosen;    sm_cpar[4]  = 0; sm_cdep[4]  = 2u; sm_cprob[4]  = pa1 * (sd1 * sm_p4[0]);
                    sm_ctok[1]  = sm_t4[1];  sm_cpar[1]  = 0; sm_cdep[1]  = 2u; sm_cprob[1]  = pa1 * (sd1 * sm_p4[1]);
                    sm_ctok[3]  = sm_t4[2];  sm_cpar[3]  = 0; sm_cdep[3]  = 2u; sm_cprob[3]  = pa1 * (sd1 * sm_p4[2]);
                } else if (slot == 2u) {
                    const float pa2 = sm_cprob[4];
                    sm_ctok[7]  = chosen;    sm_cpar[7]  = 4; sm_cdep[7]  = 3u; sm_cprob[7]  = pa2 * (sd1 * sm_p4[0]);
                    sm_ctok[5]  = sm_t4[1];  sm_cpar[5]  = 4; sm_cdep[5]  = 3u; sm_cprob[5]  = pa2 * (sd1 * sm_p4[1]);
                    sm_ctok[6]  = sm_t4[2];  sm_cpar[6]  = 4; sm_cdep[6]  = 3u; sm_cprob[6]  = pa2 * (sd1 * sm_p4[2]);
                } else if (slot == 3u) {
                    const float pa3 = sm_cprob[7];
                    sm_ctok[9]  = chosen;    sm_cpar[9]  = 7; sm_cdep[9]  = 4u; sm_cprob[9]  = pa3 * (sd1 * sm_p4[0]);
                    sm_ctok[8]  = sm_t4[1];  sm_cpar[8]  = 7; sm_cdep[8]  = 4u; sm_cprob[8]  = pa3 * (sd1 * sm_p4[1]);
                } else if (slot == 4u) {
                    const float pa4 = sm_cprob[9];
                    sm_ctok[11] = chosen;    sm_cpar[11] = 9; sm_cdep[11] = 5u; sm_cprob[11] = pa4 * (sd1 * sm_p4[0]);
                    sm_ctok[10] = sm_t4[1];  sm_cpar[10] = 9; sm_cdep[10] = 5u; sm_cprob[10] = pa4 * (sd1 * sm_p4[1]);
                } else if (slot == 5u) {
                    const float pa5 = sm_cprob[11];
                    sm_ctok[13] = chosen;    sm_cpar[13] = 11; sm_cdep[13] = 6u; sm_cprob[13] = pa5 * (sd1 * sm_p4[0]);
                    sm_ctok[12] = sm_t4[1];  sm_cpar[12] = 11; sm_cdep[12] = 6u; sm_cprob[12] = pa5 * (sd1 * sm_p4[1]);
                } else if (slot == 6u) {
                    const float pa6 = sm_cprob[13];
                    sm_ctok[15] = chosen;    sm_cpar[15] = 13; sm_cdep[15] = 7u; sm_cprob[15] = pa6 * (sd1 * sm_p4[0]);
                    sm_ctok[14] = sm_t4[1];  sm_cpar[14] = 13; sm_cdep[14] = 7u; sm_cprob[14] = pa6 * (sd1 * sm_p4[1]);
                }
            }
        }
    }

    /* 2. Secondary branch continuations (greedy tree mode only; skipped in sampled linear Leviathan mode!) */
    if (!lev_active && slots >= 2u && top_k >= 2u) {
        const float sd_br = (single_damp != 0u) ? 1.0f : 0.95f;
        /* 2a. Branch B: b1 -> b2 (-> b3 -> b4) at cids 44..47 */
        if (tid == 0u) {
            sm_ctok[44] = sm_b_tok[0]; sm_cprob[44] = sm_b_p[0]; sm_cpar[44] = -1; sm_cdep[44] = 1u;
            sm_do_branch = (sm_b_tok[0] >= 0 && sm_b_p[0] >= 0.06f) ? 1u : 0u;
            sm_pred_tok  = sm_b_tok[0];
        }
        __syncthreads();
        if (sm_do_branch) {
            eval_slot(1u, false, -1, use_sv_prefetch);
            pick_top4_w0(1u);
            if (tid == 0u) {
                sm_ctok[45]  = sm_t4[0];
                sm_cprob[45] = sm_cprob[44] * (sd_br * sm_p4[0]);
                sm_cpar[45]  = 44; sm_cdep[45] = 2u;
                sm_do_branch = (slots >= 3u && sm_ctok[45] >= 0 && sm_cprob[45] >= 0.06f) ? 1u : 0u;
                sm_pred_tok  = sm_ctok[45];
            }
            __syncthreads();
            if (sm_do_branch) {
                eval_slot(2u, false, -1, use_sv_prefetch);
                pick_top4_w0(2u);
                if (tid == 0u) {
                    sm_ctok[46]  = sm_t4[0];
                    sm_cprob[46] = sm_cprob[45] * (sd_br * sm_p4[0]);
                    sm_cpar[46]  = 45; sm_cdep[46] = 3u;
                    sm_do_branch = (slots >= 4u && sm_ctok[46] >= 0 && sm_cprob[46] >= 0.06f) ? 1u : 0u;
                    sm_pred_tok  = sm_ctok[46];
                }
                __syncthreads();
                if (sm_do_branch) {
                    eval_slot(3u, false, -1, use_sv_prefetch);
                    pick_top4_w0(3u);
                    if (tid == 0u) {
                        sm_ctok[47]  = sm_t4[0];
                        sm_cprob[47] = sm_cprob[46] * (sd_br * sm_p4[0]);
                        sm_cpar[47]  = 46; sm_cdep[47] = 4u;
                    }
                }
            }
        }
        /* 2b. Branch B': b'1 -> b'2 (cids 48..49), and leaf b''1 (cid 50) */
        __syncthreads();
        if (top_k >= 3u) {
            if (tid == 0u) {
                sm_ctok[48] = sm_b_tok[1]; sm_cprob[48] = sm_b_p[1]; sm_cpar[48] = -1; sm_cdep[48] = 1u;
                sm_ctok[50] = sm_b_tok[2]; sm_cprob[50] = sm_b_p[2]; sm_cpar[50] = -1; sm_cdep[50] = 1u;
                sm_do_branch = (sm_b_tok[1] >= 0 && sm_b_p[1] >= 0.06f) ? 1u : 0u;
                sm_pred_tok  = sm_b_tok[1];
            }
            __syncthreads();
            if (sm_do_branch) {
                eval_slot(1u, false, -1, use_sv_prefetch);
                pick_top4_w0(1u);
                if (tid == 0u) {
                    sm_ctok[49]  = sm_t4[0];
                    sm_cprob[49] = sm_cprob[48] * (sd_br * sm_p4[0]);
                    sm_cpar[49]  = 48; sm_cdep[49] = 2u;
                }
            }
        }
        /* 2c. Branch C continuation: c1 -> c2 (off a1) */
        __syncthreads();
        if (slots >= 3u) {
            if (tid == 0u) {
                sm_do_branch = (sm_ctok[1] >= 0 && sm_cprob[1] >= 0.06f) ? 1u : 0u;
                sm_pred_tok  = sm_ctok[1];
            }
            __syncthreads();
            if (sm_do_branch) {
                eval_slot(2u, false, -1, use_sv_prefetch);
                pick_top4_w0(2u);
                if (tid == 0u) {
                    sm_ctok[2]  = sm_t4[0];
                    sm_cprob[2] = sm_cprob[1] * (sd_br * sm_p4[0]);
                    sm_cpar[2]  = 1; sm_cdep[2] = 3u;
                }
            }
        }
    }

    __syncthreads();
    /* 3b-parallel. Write candidate arrays & bitonic-sort 51 candidates across 64 threads (100% bit-exact!) */
    if (!lev_active) {
        if (tid < DFLASH2_MAX_TREE_CANDS) {
            params->tree_cand_tok[tid]  = sm_ctok[tid];
            params->tree_cand_prob[tid] = sm_cprob[tid];
            params->tree_cand_par[tid]  = sm_cpar[tid];
            params->tree_cand_dep[tid]  = sm_cdep[tid];
            sm_cord[tid]   = (uint8_t)tid;
            sm_cord_p[tid] = sm_cprob[tid];
        } else if (tid < 64u) {
            sm_cord[tid]   = 255u;
            sm_cord_p[tid] = -INFINITY;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= 64u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                if (tid < 64u) {
                    const uint32_t ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint8_t ca = sm_cord[tid], cb = sm_cord[ixj];
                        const float   pa = sm_cord_p[tid], pb = sm_cord_p[ixj];
                        const bool asc = ((tid & k) == 0u);
                        /* Want descending prob, ascending cid in asc=true half */
                        const bool a_before_b = (pa > pb) || (pa == pb && ca < cb);
                        if (asc ? !a_before_b : a_before_b) {
                            sm_cord[tid] = cb;   sm_cord[ixj] = ca;
                            sm_cord_p[tid] = pb; sm_cord_p[ixj] = pa;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (tid < DFLASH2_MAX_TREE_CANDS) {
            params->tree_order[tid] = sm_cord[tid];
        }
    }

    if (tid == 0u) {
        /* 3a. Preserve exact linear policy fields for serving & linear/sampled mode */
        const bool gdn_bf16_est = (cost_model != 0u);
        float cum_p = 1.0f;
        float raw_p = 1.0f;
        float exp_toks = 1.0f;
        const float p0 = (slots > 0u) ? sm_slot_p[0] : 0.0f;
        const float c0 = df2_tree_cost_ms(0u, draft_delta_ms, gdn_bf16_est, cost_model);
        float best_rate = (p0 < 0.15f) ? (1.0f / c0) : 0.0f;
        uint32_t best_k = (p0 < 0.15f) ? 0u : 1u;
        float min_slot_p = p0;
        for (uint32_t k = 1u; k <= slots && k <= 7u; ++k) {
            const float sp = sm_slot_p[k - 1u];
            if (sp < min_slot_p) min_slot_p = sp;
            raw_p *= sp;
            cum_p *= 0.95f * sp;
            exp_toks += cum_p;
            const float ck = df2_tree_cost_ms(k, draft_delta_ms, gdn_bf16_est, cost_model);
            const float rate = exp_toks / ck;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        params->draft_count          = (int32_t)slots;
        params->recommended_kd       = best_k;
        params->slot0_prob           = p0;
        params->best_rate            = best_rate;
        params->step1_chain_prob     = (slots >= 7u) ? cum_p : 0.0f;
        params->step1_raw_chain_prob = (slots >= 7u) ? raw_p : 0.0f;
        params->step1_min_slot_p     = min_slot_p;
        params->chain_triggered      = 0u;
        params->chain3_triggered     = 0u;
        params->step2_chain_prob     = 0.0f;
        params->step2_raw_chain_prob = 0.0f;
        params->step2_min_slot_p     = 0.0f;
        if (lev_active) {
            params->tree_num_cands   = 0u;
            params->tree_opt_T       = 1u;
            params->tree_opt_rate    = best_rate;
            return;
        }

        uint32_t n_valid = 0u;
        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            if (sm_ctok[sm_cord[i]] >= 0 && sm_cprob[sm_cord[i]] > 0.0f) ++n_valid;
        }
        params->tree_num_cands = n_valid;

        /* Unconstrained optimal tree verify width T in [1..DFLASH2_MAX_TREE] */
        const float p0_top2 = sm_cprob[0] + sm_cprob[44];
        float tree_exp = 1.0f;
        float tree_best_rate = (p0_top2 < 0.22f) ? (1.0f / c0) : 0.0f;
        uint32_t tree_best_k = (p0_top2 < 0.22f) ? 0u : 1u;
        const uint32_t k_lim = min(n_valid, DFLASH2_MAX_TREE - 1u);
        for (uint32_t k = 1u; k <= k_lim; ++k) {
            tree_exp += sm_cprob[sm_cord[k - 1u]];
            const float rate = tree_exp / df2_tree_cost_ms(k, draft_delta_ms, gdn_bf16_est, cost_model);
            if (rate > tree_best_rate) {
                tree_best_rate = rate;
                tree_best_k = k;
            }
        }
        params->tree_opt_T    = tree_best_k + 1u;
        params->tree_opt_rate = tree_best_rate;
    }
}

/* Device-side Step-2 Chain Gate: decides in ~2 us whether Step-1 confidence warrants a chained Step-2 draft.
 * Works for BOTH greedy tree mode AND linear sampled c1 (T > 0) Leviathan mode! */
static __device__ __forceinline__ uint32_t dflash2_chain_gate_eval(
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain_thresh,
    float chain_min_p)
{
    uint32_t trig = 0u;
    if (params->chain_allowed != 0u) {
        params->chain_eval_count += 1ull;
        if (params->draft_count >= 7 &&
            params->draft_tokens[6] >= 0 &&
            params->step1_chain_prob >= chain_thresh &&
            params->step1_min_slot_p >= chain_min_p) {
            params->chain_block_ids[0] = params->block_ids[0];
            for (uint32_t i = 0u; i < 7u; ++i) {
                params->chain_block_ids[1u + i] = params->draft_tokens[i];
            }
            for (uint32_t i = 8u; i < 16u; ++i) {
                params->chain_block_ids[i] = mask_token_id;
            }
            trig = 1u;
            params->chain_trigger_count += 1ull;
        }
    }
    params->chain_triggered = trig;
    return trig;
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_chain_gate_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain_thresh,
    float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t trig = dflash2_chain_gate_eval(params, mask_token_id, chain_thresh, chain_min_p);
    cudaGraphSetConditional(cond_handle, trig);
}
#endif

__global__ void __launch_bounds__(32)
dflash2_chain_gate_eager_kernel(
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain_thresh,
    float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    (void)dflash2_chain_gate_eval(params, mask_token_id, chain_thresh, chain_min_p);
}

/* Device-side Step-3 Chain Gate: decides in ~1.5 us whether Step-2 confidence warrants a 3rd chained pass (gamma=21). */
static __device__ __forceinline__ uint32_t dflash2_chain3_gate_eval(
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain3_thresh,
    float chain_min_p)
{
    uint32_t trig = 0u;
    if (params->chain3_allowed != 0u && params->chain_triggered != 0u) {
        params->chain3_eval_count += 1ull;
        if (params->draft_count >= 14 &&
            params->tree_cand_tok[29] >= 0 &&
            params->tree_cand_prob[29] >= 0.05f &&
            params->step2_chain_prob >= chain3_thresh &&
            params->step2_min_slot_p >= chain_min_p) {
            params->chain_block_ids[0] = params->block_ids[0];
            for (uint32_t i = 0u; i < 14u; ++i) {
                params->chain_block_ids[1u + i] = params->draft_tokens[i];
            }
            for (uint32_t i = 15u; i < 22u; ++i) {
                params->chain_block_ids[i] = mask_token_id;
            }
            trig = 1u;
            params->chain3_trigger_count += 1ull;
        }
    }
    params->chain3_triggered = trig;
    return trig;
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_chain3_gate_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain3_thresh,
    float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t trig = dflash2_chain3_gate_eval(params, mask_token_id, chain3_thresh, chain_min_p);
    cudaGraphSetConditional(cond_handle, trig);
}
#endif

__global__ void __launch_bounds__(32)
dflash2_chain3_gate_eager_kernel(
    DFlash2DeviceParams* __restrict__ params,
    int32_t mask_token_id,
    float chain3_thresh,
    float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    (void)dflash2_chain3_gate_eval(params, mask_token_id, chain3_thresh, chain_min_p);
}

__global__ void __launch_bounds__(32)
dflash2_reset_chain_stats_kernel(DFlash2DeviceParams* __restrict__ params) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    params->chain_trigger_count  = 0ull;
    params->chain_eval_count     = 0ull;
    params->chain3_trigger_count = 0ull;
    params->chain3_eval_count    = 0ull;
}

/* Chained Step-2 Selector Walk:
 * - Greedy tree mode: extends main chain a7 (cid 15) to a8..a14 + 1-step forks i1..o1 (cids 16..29),
 *   records Step-2 chain confidence for Step-3 gate, and merges/sorts all 51 tree candidates.
 * - Sampled c1 Leviathan mode (lev_cfg->active != 0): samples slots 7..13 with exact Top-Kd q_j
 *   written to draft_dists[7..13] and updates recommended_kd across k in [1..14]! */
__global__ void __launch_bounds__(512)
dflash2_selector_walk_step2_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    DFlash2DeviceParams* __restrict__ params,
    uint32_t slots, uint32_t top_k, uint32_t rank,
    float draft_delta_ms, float step2_damp,
    uint32_t cost_model = 1u,
    const DFlash2DraftSampleCfg* __restrict__ lev_cfg = nullptr,
    DFlash2DraftDist* __restrict__ draft_dists = nullptr,
    uint32_t single_damp = 1u)
{
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5;

    __shared__ float   sm_ph[kMaxSelRank];
    __shared__ float   sm_scores[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_pred_tok;
    __shared__ int32_t sm_ctok[DFLASH2_MAX_TREE_CANDS];
    __shared__ float   sm_cprob[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint8_t sm_cord[DFLASH2_MAX_TREE_CANDS];
    __shared__ float   sm_lev_s[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_id[DFLASH2_MAX_TOPK];
    __shared__ double  sm_lev_w[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_prev[DFLASH2_MAX_BATCH_W];

    df2_pdl_wait();
    const bool lev_active = (lev_cfg != nullptr && lev_cfg->active != 0u);

    const uint32_t n_ext = min(slots, 7u);
    const bool use_sv_prefetch = (rank == 256u && top_k <= nwarps && n_ext > 0u);
    uint4 pref_sv = make_uint4(0u, 0u, 0u, 0u);
    if (use_sv_prefetch && warp < top_k) {
        const int32_t ctok0 = cand_ids[warp];
        pref_sv = *(const uint4*)(succ_codebook + (uint64_t)ctok0 * 256u + (lane << 3));
    }

    auto eval_slot = [&](uint32_t slot, int32_t next_pref_slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const uint64_t h_off = (uint64_t)slot * rank;
        const uint64_t p_off = (uint64_t)pred_tok * rank;

        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *(const uint4*)(pred_codebook + p_off + (tid << 3));
                const uint4 hv = *(const uint4*)(h_sel + h_off + (tid << 3));
                const uint32_t b0 = tid << 3;
                sm_ph[b0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[b0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[b0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[b0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[b0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[b0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[b0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[b0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            __syncthreads();

            const uint64_t c_base = (uint64_t)slot * top_k;
            const float4 ph0 = *(const float4*)(sm_ph + (lane << 3));
            const float4 ph1 = *(const float4*)(sm_ph + (lane << 3) + 4u);
            if (top_k <= nwarps) {
                if (warp < top_k) {
                    const uint4 sv = pref_sv;
                    if (next_pref_slot >= 0) {
                        const int32_t next_tok = cand_ids[(uint64_t)(uint32_t)next_pref_slot * top_k + warp];
                        pref_sv = *(const uint4*)(succ_codebook + (uint64_t)next_tok * 256u + (lane << 3));
                    }
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[warp] = unary_logits[c_base + warp] + dot;
                }
            } else {
                for (uint32_t c = warp; c < top_k; c += nwarps) {
                    const int32_t cand_tok = cand_ids[c_base + c];
                    const uint4 sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
                }
            }
        } else {
            for (uint32_t r = tid; r < rank; r += blockDim.x) {
                sm_ph[r] = __bfloat162float(pred_codebook[p_off + r]) * __bfloat162float(h_sel[h_off + r]);
            }
            __syncthreads();

            const uint64_t c_base = (uint64_t)slot * top_k;
            for (uint32_t c = warp; c < top_k; c += nwarps) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint64_t s_off = (uint64_t)cand_tok * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    acc = fmaf(sm_ph[r], __bfloat162float(succ_codebook[s_off + r]), acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        }
        __syncthreads();
    };

    if (tid == 0u) {
        sm_pred_tok = params->draft_tokens[6]; /* a7 */
    }
    if (lev_active) {
        if (tid < 7u) {
            sm_lev_prev[tid] = params->draft_tokens[tid];
        }
    } else if (tid < DFLASH2_MAX_TREE_CANDS) {
        sm_ctok[tid]  = params->tree_cand_tok[tid];
        sm_cprob[tid] = params->tree_cand_prob[tid];
    }

    float cur_joint = (tid == 0u && !lev_active) ? params->tree_cand_prob[15] : 0.0f;
    float s2_damped_prod = 1.0f;
    float s2_raw_prod    = 1.0f;
    float s2_min_p       = 1.0f;
    int8_t cur_par  = 15;
    const float eff_damp = (step2_damp > 0.0f) ? step2_damp : ((params->step1_raw_chain_prob >= 0.65f) ? 0.965f : 0.94f);
    const float tree_sd2 = (single_damp != 0u) ? 1.0f : eff_damp;
    for (uint32_t slot = 0u; slot < n_ext; ++slot) {
        const int32_t next_slot = (use_sv_prefetch && slot + 1u < n_ext) ? (int32_t)(slot + 1u) : -1;
        eval_slot(slot, next_slot);
        if (tid == 0u) {
            const uint64_t c_base = (uint64_t)slot * top_k;
            const uint32_t gslot  = 7u + slot;
            if (lev_active) {
                DFlash2DraftDist* slot_dist =
                    (draft_dists != nullptr && gslot < DFLASH2_MAX_DRAFT_DISTS) ? (draft_dists + gslot) : nullptr;
                float p_slot = 0.0f;
                const int32_t chosen = df2_shape_and_sample_slot_t0(
                    cand_ids + c_base, sm_scores, top_k, gslot,
                    *lev_cfg, sm_lev_prev, sm_lev_s, sm_lev_id, sm_lev_w,
                    slot_dist, &p_slot);
                params->draft_tokens[gslot] = chosen;
                params->slot_prob[gslot]    = p_slot;
                if (gslot < DFLASH2_MAX_BATCH_W) sm_lev_prev[gslot] = chosen;
                sm_pred_tok = chosen;
            } else {
                int32_t idx0 = -1, idx1 = -1;
                float val0 = -INFINITY, val1 = -INFINITY;
                for (uint32_t c = 0u; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    if (v != v) { idx0 = (int32_t)c; val0 = 0.0f; break; }
                    if (v > val0) {
                        val1 = val0; idx1 = idx0;
                        val0 = v;    idx0 = (int32_t)c;
                    } else if (v > val1) {
                        val1 = v;    idx1 = (int32_t)c;
                    }
                }
                float sum_exp = 0.0f;
                float min_val = val0;
                for (uint32_t c = 0u; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    if (v == v) {
                        sum_exp += expf(v - val0);
                        if (v < min_val) min_val = v;
                    }
                }
                sum_exp += 16.0f * expf(min_val - val0);
                const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

                const int32_t tok0 = (idx0 >= 0) ? cand_ids[c_base + (uint32_t)idx0] : cand_ids[c_base];
                const int32_t tok1 = (idx1 >= 0) ? cand_ids[c_base + (uint32_t)idx1] : -1;
                const float   p0   = (idx0 >= 0 && val0 == val0) ? (expf(val0 - val0) * inv_sum) : 0.0f;
                const float   p1   = (idx1 >= 0 && val1 == val1) ? (expf(val1 - val0) * inv_sum) : 0.0f;

                const uint32_t cid_alt  = 16u + 2u * slot;
                const uint32_t cid_main = 17u + 2u * slot;
                const uint8_t  dep      = (uint8_t)(8u + slot);
                const float    jp_alt   = cur_joint * (tree_sd2 * p1);
                const float    jp_main  = cur_joint * (tree_sd2 * p0);

                params->draft_tokens[gslot] = tok0;
                params->slot_prob[gslot]    = p0;
                s2_raw_prod    *= p0;
                s2_damped_prod *= (eff_damp * p0);
                if (p0 < s2_min_p) s2_min_p = p0;

                sm_ctok[cid_alt]               = tok1;
                sm_cprob[cid_alt]              = jp_alt;
                params->tree_cand_tok[cid_alt] = tok1;
                params->tree_cand_prob[cid_alt]= jp_alt;
                params->tree_cand_par[cid_alt] = cur_par;
                params->tree_cand_dep[cid_alt] = dep;

                sm_ctok[cid_main]                = tok0;
                sm_cprob[cid_main]               = jp_main;
                params->tree_cand_tok[cid_main]  = tok0;
                params->tree_cand_prob[cid_main] = jp_main;
                params->tree_cand_par[cid_main]  = cur_par;
                params->tree_cand_dep[cid_main]  = dep;

                cur_joint   = jp_main;
                cur_par     = (int8_t)cid_main;
                sm_pred_tok = tok0;
            }
        }
    }

    if (tid == 0u) {
        const bool gdn_bf16_est = (cost_model != 0u);
        const uint32_t tot_slots = 7u + n_ext;
        params->draft_count = (int32_t)tot_slots;
        if (lev_active) {
            /* Update linear recommended_kd across k in [1..14] for lossless chained sampled c1! */
            float cum_p = 1.0f;
            float exp_toks = 1.0f;
            const float p0 = params->slot_prob[0];
            const float c0 = df2_tree_cost_ms(0u, draft_delta_ms, gdn_bf16_est, cost_model);
            float best_rate = (p0 < 0.15f) ? (1.0f / c0) : 0.0f;
            uint32_t best_k = (p0 < 0.15f) ? 0u : 1u;
            for (uint32_t k = 1u; k <= tot_slots && k <= DFLASH2_MAX_BATCH_DRAFT; ++k) {
                const float sp = params->slot_prob[k - 1u];
                const float damp = (k <= 7u) ? 0.95f : eff_damp;
                cum_p *= (damp * sp);
                exp_toks += cum_p;
                const float ck = df2_tree_cost_ms(k, draft_delta_ms, gdn_bf16_est, cost_model);
                const float rate = exp_toks / ck;
                if (rate > best_rate) {
                    best_rate = rate;
                    best_k = k;
                }
            }
            params->recommended_kd       = best_k;
            params->best_rate            = best_rate;
            params->tree_opt_rate        = best_rate;
            params->step2_chain_prob     = 0.0f;
            params->step2_raw_chain_prob = 0.0f;
            params->step2_min_slot_p     = 0.0f;
            return;
        }

        params->step2_chain_prob     = (n_ext >= 7u) ? s2_damped_prod : 0.0f;
        params->step2_raw_chain_prob = (n_ext >= 7u) ? s2_raw_prod : 0.0f;
        params->step2_min_slot_p     = (n_ext > 0u) ? s2_min_p : 0.0f;

        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) sm_cord[i] = (uint8_t)i;
        for (uint32_t i = 1u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            const uint8_t key = sm_cord[i];
            const float   kp  = sm_cprob[key];
            int j = (int)i - 1;
            while (j >= 0) {
                const uint8_t cur = sm_cord[j];
                const float   cp  = sm_cprob[cur];
                if (kp > cp || (kp == cp && key < cur)) {
                    sm_cord[j + 1] = cur;
                    --j;
                } else {
                    break;
                }
            }
            sm_cord[j + 1] = key;
        }
        uint32_t n_valid = 0u;
        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            params->tree_order[i] = sm_cord[i];
            if (sm_ctok[sm_cord[i]] >= 0 && sm_cprob[sm_cord[i]] > 0.0f) ++n_valid;
        }
        params->tree_num_cands = n_valid;

        const float c0 = df2_tree_cost_ms(0u, draft_delta_ms, gdn_bf16_est, cost_model);
        const float p0_top2 = sm_cprob[0] + sm_cprob[44];
        float tree_exp = 1.0f;
        float tree_best_rate = (p0_top2 < 0.22f) ? (1.0f / c0) : 0.0f;
        uint32_t tree_best_k = (p0_top2 < 0.22f) ? 0u : 1u;
        const uint32_t k_lim = min(n_valid, DFLASH2_MAX_TREE - 1u);
        for (uint32_t k = 1u; k <= k_lim; ++k) {
            tree_exp += sm_cprob[sm_cord[k - 1u]];
            const float rate = tree_exp / df2_tree_cost_ms(k, draft_delta_ms, gdn_bf16_est, cost_model);
            if (rate > tree_best_rate) {
                tree_best_rate = rate;
                tree_best_k = k;
            }
        }
        params->tree_opt_T    = tree_best_k + 1u;
        params->tree_opt_rate = tree_best_rate;
    }
}

/* Chained Step-3 Selector Walk: extends main chain a14 (cid 29) to a15..a21 + 1-step forks p1..v1 (cids 30..43),
 * then merges & re-sorts all 51 tree candidates by descending joint probability (depth <= 21, T <= 24)! */
__global__ void __launch_bounds__(512)
dflash2_selector_walk_step3_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    DFlash2DeviceParams* __restrict__ params,
    uint32_t slots, uint32_t top_k, uint32_t rank,
    float draft_delta_ms, float step2_damp,
    uint32_t cost_model = 1u,
    uint32_t single_damp = 1u)
{
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5;

    __shared__ float   sm_ph[kMaxSelRank];
    __shared__ float   sm_scores[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_pred_tok;
    __shared__ int32_t sm_ctok[DFLASH2_MAX_TREE_CANDS];
    __shared__ float   sm_cprob[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint8_t sm_cord[DFLASH2_MAX_TREE_CANDS];

    df2_pdl_wait();

    const uint32_t n_ext = min(slots, 7u);
    const bool use_sv_prefetch = (rank == 256u && top_k <= nwarps && n_ext > 0u);
    uint4 pref_sv = make_uint4(0u, 0u, 0u, 0u);
    if (use_sv_prefetch && warp < top_k) {
        const int32_t ctok0 = cand_ids[warp];
        pref_sv = *(const uint4*)(succ_codebook + (uint64_t)ctok0 * 256u + (lane << 3));
    }

    auto eval_slot = [&](uint32_t slot, int32_t next_pref_slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const uint64_t h_off = (uint64_t)slot * rank;
        const uint64_t p_off = (uint64_t)pred_tok * rank;

        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *(const uint4*)(pred_codebook + p_off + (tid << 3));
                const uint4 hv = *(const uint4*)(h_sel + h_off + (tid << 3));
                const uint32_t b0 = tid << 3;
                sm_ph[b0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[b0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[b0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[b0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[b0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[b0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[b0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[b0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            __syncthreads();

            const uint64_t c_base = (uint64_t)slot * top_k;
            const float4 ph0 = *(const float4*)(sm_ph + (lane << 3));
            const float4 ph1 = *(const float4*)(sm_ph + (lane << 3) + 4u);
            if (top_k <= nwarps) {
                if (warp < top_k) {
                    const uint4 sv = pref_sv;
                    if (next_pref_slot >= 0) {
                        const int32_t next_tok = cand_ids[(uint64_t)(uint32_t)next_pref_slot * top_k + warp];
                        pref_sv = *(const uint4*)(succ_codebook + (uint64_t)next_tok * 256u + (lane << 3));
                    }
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[warp] = unary_logits[c_base + warp] + dot;
                }
            } else {
                for (uint32_t c = warp; c < top_k; c += nwarps) {
                    const int32_t cand_tok = cand_ids[c_base + c];
                    const uint4 sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
                }
            }
        } else {
            for (uint32_t r = tid; r < rank; r += blockDim.x) {
                sm_ph[r] = __bfloat162float(pred_codebook[p_off + r]) * __bfloat162float(h_sel[h_off + r]);
            }
            __syncthreads();

            const uint64_t c_base = (uint64_t)slot * top_k;
            for (uint32_t c = warp; c < top_k; c += nwarps) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint64_t s_off = (uint64_t)cand_tok * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    acc = fmaf(sm_ph[r], __bfloat162float(succ_codebook[s_off + r]), acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        }
        __syncthreads();
    };

    if (tid == 0u) {
        sm_pred_tok = params->draft_tokens[13]; /* a14 */
    }
    if (tid < DFLASH2_MAX_TREE_CANDS) {
        sm_ctok[tid]  = params->tree_cand_tok[tid];
        sm_cprob[tid] = params->tree_cand_prob[tid];
    }

    float cur_joint = (tid == 0u) ? params->tree_cand_prob[29] : 0.0f;
    int8_t cur_par  = 29;
    const float eff_damp = (step2_damp > 0.0f) ? step2_damp : ((params->step2_raw_chain_prob >= 0.65f) ? 0.965f : 0.94f);
    const float tree_sd3 = (single_damp != 0u) ? 1.0f : eff_damp;
    for (uint32_t slot = 0u; slot < n_ext; ++slot) {
        const int32_t next_slot = (use_sv_prefetch && slot + 1u < n_ext) ? (int32_t)(slot + 1u) : -1;
        eval_slot(slot, next_slot);
        if (tid == 0u) {
            const uint64_t c_base = (uint64_t)slot * top_k;
            int32_t idx0 = -1, idx1 = -1;
            float val0 = -INFINITY, val1 = -INFINITY;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) { idx0 = (int32_t)c; val0 = 0.0f; break; }
                if (v > val0) {
                    val1 = val0; idx1 = idx0;
                    val0 = v;    idx0 = (int32_t)c;
                } else if (v > val1) {
                    val1 = v;    idx1 = (int32_t)c;
                }
            }
            float sum_exp = 0.0f;
            float min_val = val0;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v == v) {
                    sum_exp += expf(v - val0);
                    if (v < min_val) min_val = v;
                }
            }
            sum_exp += 16.0f * expf(min_val - val0);
            const float inv_sum = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;

            const int32_t tok0 = (idx0 >= 0) ? cand_ids[c_base + (uint32_t)idx0] : cand_ids[c_base];
            const int32_t tok1 = (idx1 >= 0) ? cand_ids[c_base + (uint32_t)idx1] : -1;
            const float   p0   = (idx0 >= 0 && val0 == val0) ? (expf(val0 - val0) * inv_sum) : 0.0f;
            const float   p1   = (idx1 >= 0 && val1 == val1) ? (expf(val1 - val0) * inv_sum) : 0.0f;

            const uint32_t cid_alt  = 30u + 2u * slot;
            const uint32_t cid_main = 31u + 2u * slot;
            const uint8_t  dep      = (uint8_t)(15u + slot);
            const float    jp_alt   = cur_joint * (tree_sd3 * p1);
            const float    jp_main  = cur_joint * (tree_sd3 * p0);

            params->draft_tokens[14u + slot] = tok0;
            params->slot_prob[14u + slot]    = p0;

            sm_ctok[cid_alt]               = tok1;
            sm_cprob[cid_alt]              = jp_alt;
            params->tree_cand_tok[cid_alt] = tok1;
            params->tree_cand_prob[cid_alt]= jp_alt;
            params->tree_cand_par[cid_alt] = cur_par;
            params->tree_cand_dep[cid_alt] = dep;

            sm_ctok[cid_main]                = tok0;
            sm_cprob[cid_main]               = jp_main;
            params->tree_cand_tok[cid_main]  = tok0;
            params->tree_cand_prob[cid_main] = jp_main;
            params->tree_cand_par[cid_main]  = cur_par;
            params->tree_cand_dep[cid_main]  = dep;

            cur_joint   = jp_main;
            cur_par     = (int8_t)cid_main;
            sm_pred_tok = tok0;
        }
    }

    if (tid == 0u) {
        params->draft_count = (int32_t)(14u + n_ext);
        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) sm_cord[i] = (uint8_t)i;
        for (uint32_t i = 1u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            const uint8_t key = sm_cord[i];
            const float   kp  = sm_cprob[key];
            int j = (int)i - 1;
            while (j >= 0) {
                const uint8_t cur = sm_cord[j];
                const float   cp  = sm_cprob[cur];
                if (kp > cp || (kp == cp && key < cur)) {
                    sm_cord[j + 1] = cur;
                    --j;
                } else {
                    break;
                }
            }
            sm_cord[j + 1] = key;
        }
        uint32_t n_valid = 0u;
        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            params->tree_order[i] = sm_cord[i];
            if (sm_ctok[sm_cord[i]] >= 0 && sm_cprob[sm_cord[i]] > 0.0f) ++n_valid;
        }
        params->tree_num_cands = n_valid;

        const bool gdn_bf16_est = (cost_model != 0u);
        const float c0 = df2_tree_cost_ms(0u, draft_delta_ms, gdn_bf16_est, cost_model);
        const float p0_top2 = sm_cprob[0] + sm_cprob[44];
        float tree_exp = 1.0f;
        float tree_best_rate = (p0_top2 < 0.22f) ? (1.0f / c0) : 0.0f;
        uint32_t tree_best_k = (p0_top2 < 0.22f) ? 0u : 1u;
        const uint32_t k_lim = min(n_valid, DFLASH2_MAX_TREE - 1u);
        for (uint32_t k = 1u; k <= k_lim; ++k) {
            tree_exp += sm_cprob[sm_cord[k - 1u]];
            const float rate = tree_exp / df2_tree_cost_ms(k, draft_delta_ms, gdn_bf16_est, cost_model);
            if (rate > tree_best_rate) {
                tree_best_rate = rate;
                tree_best_k = k;
            }
        }
        params->tree_opt_T    = tree_best_k + 1u;
        params->tree_opt_rate = tree_best_rate;
    }
}

__global__ void __launch_bounds__(256)
dflash2_selector_walk_batch_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t B, uint32_t blk, uint32_t slots, uint32_t top_k, uint32_t rank,
    const DFlash2DraftSampleCfg* __restrict__ lev_cfgs = nullptr,
    DFlash2DraftDist* __restrict__ batch_draft_dists = nullptr,
    uint32_t cost_model = 1u)
{
    const uint32_t s = blockIdx.x;
    if (s >= B) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float sm_ph[kMaxSelRank];
    __shared__ float sm_scores[DFLASH2_MAX_TOPK];
    __shared__ float sm_slot_p[DFLASH2_MAX_BLOCK];
    __shared__ int32_t sm_pred_tok;
    __shared__ float   sm_lev_s[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_id[DFLASH2_MAX_TOPK];
    __shared__ double  sm_lev_w[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_lev_prev[DFLASH2_MAX_BATCH_W];

    const bool lev_active = (lev_cfgs != nullptr && lev_cfgs[s].active != 0u);
    if (batch_draft_dists != nullptr && tid < DFLASH2_MAX_DRAFT_DISTS) {
        if (!lev_active || tid >= DFLASH2_MAX_DRAFT) {
            batch_draft_dists[(size_t)s * DFLASH2_MAX_DRAFT_DISTS + tid].k_eff = 0u;
        }
    }

    if (tid == 0u) sm_pred_tok = bparams->block_ids[s * blk];

    for (uint32_t slot = 0; slot < slots; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const uint32_t g_slot  = s * slots + slot;
        const uint64_t h_off   = (uint64_t)g_slot * rank;
        const uint64_t p_off   = (uint64_t)pred_tok * rank;

        const uint64_t c_base = (uint64_t)g_slot * top_k;
        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *(const uint4*)(pred_codebook + p_off + (tid << 3));
                const uint4 hv = *(const uint4*)(h_sel + h_off + (tid << 3));
                const uint32_t b0 = tid << 3;
                sm_ph[b0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[b0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[b0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[b0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[b0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[b0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[b0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[b0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            __syncthreads();
            const float4 ph0 = *(const float4*)(sm_ph + (lane << 3));
            const float4 ph1 = *(const float4*)(sm_ph + (lane << 3) + 4u);
            for (uint32_t c = warp; c < top_k; c += 8u) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint4 sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
                const float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                  fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                  fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                  fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                  fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                  fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                  fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                       ph1.w * bf16x2_hi_f32(sv.w))))))));
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        } else {
            for (uint32_t r = tid; r < rank; r += 256u) {
                sm_ph[r] = __bfloat162float(pred_codebook[p_off + r]) * __bfloat162float(h_sel[h_off + r]);
            }
            __syncthreads();
            for (uint32_t c = warp; c < top_k; c += 8u) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint64_t s_off   = (uint64_t)cand_tok * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    acc = fmaf(sm_ph[r], __bfloat162float(succ_codebook[s_off + r]), acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            if (lev_active) {
                DFlash2DraftDist* slot_dist =
                    (batch_draft_dists != nullptr && slot < DFLASH2_MAX_DRAFT_DISTS)
                    ? (batch_draft_dists + (size_t)s * DFLASH2_MAX_DRAFT_DISTS + slot) : nullptr;
                const int32_t chosen = df2_shape_and_sample_slot_t0(
                    cand_ids + c_base, sm_scores, top_k, slot,
                    lev_cfgs[s], sm_lev_prev, sm_lev_s, sm_lev_id, sm_lev_w,
                    slot_dist, &sm_slot_p[slot]);
                bparams->draft_tokens[s * DFLASH2_MAX_BATCH_W + slot] = chosen;
                bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + slot]    = sm_slot_p[slot];
                if (slot < DFLASH2_MAX_BATCH_W) sm_lev_prev[slot] = chosen;
                sm_pred_tok = chosen;
            } else {
                uint32_t best_idx = 0u;
                float best_val = -INFINITY;
                for (uint32_t c = 0; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    if (v != v) { best_idx = c; break; }
                    if (c == 0u || v > best_val) { best_val = v; best_idx = c; }
                }
                float sum_exp = 0.0f;
                float min_val = best_val;
                for (uint32_t c = 0; c < top_k; ++c) {
                    const float v = sm_scores[c];
                    if (v == v) {
                        sum_exp += expf(v - best_val);
                        if (v < min_val) min_val = v;
                    }
                }
                sum_exp += 16.0f * expf(min_val - best_val);
                sm_slot_p[slot] = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
                const int32_t chosen = cand_ids[c_base + best_idx];
                bparams->draft_tokens[s * DFLASH2_MAX_BATCH_W + slot] = chosen;
                bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + slot]    = sm_slot_p[slot];
                sm_pred_tok = chosen;
            }
        }
    }
    if (tid == 0u) {
        for (uint32_t j = slots; j < DFLASH2_MAX_BATCH_W; ++j) {
            bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + j] = 0.0f;
        }
        /* Calibrated GB10 batched cost curve (post-24B Q2 default, legacy if SPARKLES_DF2_COST_MODEL=0) */
        const bool post24b = (cost_model != 0u);
        float cum_p = 1.0f;
        float exp_toks = 1.0f;
        const float p0 = (slots > 0u) ? sm_slot_p[0] : 0.0f;
        float best_rate = 0.0f;
        uint32_t best_k = 1u;
        for (uint32_t k = 1u; k <= slots && k <= 7u; ++k) {
            cum_p *= 0.95f * sm_slot_p[k - 1u];
            exp_toks += cum_p;
            const float ck = df2_batch_cost_ms_dev(B, k, true, post24b);
            const float rate = exp_toks / ck;
            if (rate > best_rate) {
                best_rate = rate;
                best_k = k;
            }
        }
        bparams->recommended_kd[s] = best_k;
        bparams->slot0_prob[s]     = p0;
        bparams->best_rate[s]      = best_rate;
        if (s == 0u) bparams->chain_triggered = 0u;
    }
}

static __device__ __forceinline__ uint32_t dflash2_batch_chain_gate_eval(
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t B, uint32_t blk, int32_t mask_token_id,
    float chain_thresh, float chain_min_p)
{
    uint32_t trig = 0u;
    if (bparams->chain_allowed != 0u) {
        bparams->chain_eval_count += 1ull;
        float sum_p7 = 0.0f;
        float min_all = 1.0f;
        for (uint32_t s = 0u; s < B; ++s) {
            float cp = 1.0f;
            for (uint32_t j = 0u; j < 7u; ++j) {
                const float sp = bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + j];
                cp *= (0.95f * sp);
                if (sp < min_all) min_all = sp;
            }
            sum_p7 += cp;
        }
        const float mean_p7 = (B > 0u) ? (sum_p7 / (float)B) : 0.0f;
        if (mean_p7 >= chain_thresh && min_all >= chain_min_p) {
            for (uint32_t s = 0u; s < B; ++s) {
                const uint32_t dst = s * DFLASH2_MAX_BATCH_W;
                bparams->chain_block_ids[dst] = bparams->block_ids[s * blk];
                for (uint32_t j = 0u; j < 7u; ++j) {
                    bparams->chain_block_ids[dst + 1u + j] = bparams->draft_tokens[dst + j];
                }
                for (uint32_t j = 8u; j < DFLASH2_MAX_BATCH_W; ++j) {
                    bparams->chain_block_ids[dst + j] = mask_token_id;
                }
            }
            trig = 1u;
            bparams->chain_trigger_count += 1ull;
        }
    }
    bparams->chain_triggered = trig;
    return trig;
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_batch_chain_gate_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t B, uint32_t blk, int32_t mask_token_id,
    float chain_thresh, float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t trig = dflash2_batch_chain_gate_eval(bparams, B, blk, mask_token_id, chain_thresh, chain_min_p);
    cudaGraphSetConditional(cond_handle, trig);
}
#endif

__global__ void __launch_bounds__(32)
dflash2_batch_chain_gate_eager_kernel(
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t B, uint32_t blk, int32_t mask_token_id,
    float chain_thresh, float chain_min_p)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    (void)dflash2_batch_chain_gate_eval(bparams, B, blk, mask_token_id, chain_thresh, chain_min_p);
}

__global__ void __launch_bounds__(32)
dflash2_reset_batch_chain_stats_kernel(DFlash2BatchParams* __restrict__ bparams) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    bparams->chain_trigger_count = 0ull;
    bparams->chain_eval_count    = 0ull;
}

__global__ void __launch_bounds__(256)
dflash2_selector_walk_batch_step2_kernel(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ unary_logits,
    const __nv_bfloat16* __restrict__ h_sel,
    const __nv_bfloat16* __restrict__ pred_codebook,
    const __nv_bfloat16* __restrict__ succ_codebook,
    DFlash2BatchParams* __restrict__ bparams,
    uint32_t B, uint32_t slots, uint32_t top_k, uint32_t rank)
{
    const uint32_t s = blockIdx.x;
    if (s >= B) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float sm_ph[kMaxSelRank];
    __shared__ float sm_scores[DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_pred_tok;

    if (tid == 0u) sm_pred_tok = bparams->draft_tokens[s * DFLASH2_MAX_BATCH_W + 6u];

    const uint32_t n_ext = min(slots, 7u);
    for (uint32_t slot = 0u; slot < n_ext; ++slot) {
        __syncthreads();
        const int32_t pred_tok = sm_pred_tok;
        const uint32_t g_slot  = s * slots + slot;
        const uint64_t h_off   = (uint64_t)g_slot * rank;
        const uint64_t p_off   = (uint64_t)pred_tok * rank;
        const uint64_t c_base  = (uint64_t)g_slot * top_k;

        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *(const uint4*)(pred_codebook + p_off + (tid << 3));
                const uint4 hv = *(const uint4*)(h_sel + h_off + (tid << 3));
                const uint32_t b0 = tid << 3;
                sm_ph[b0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[b0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[b0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[b0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[b0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[b0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[b0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[b0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            __syncthreads();
            const float4 ph0 = *(const float4*)(sm_ph + (lane << 3));
            const float4 ph1 = *(const float4*)(sm_ph + (lane << 3) + 4u);
            for (uint32_t c = warp; c < top_k; c += 8u) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint4 sv = *(const uint4*)(succ_codebook + (uint64_t)cand_tok * 256u + (lane << 3));
                const float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                  fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                  fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                  fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                  fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                  fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                  fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                       ph1.w * bf16x2_hi_f32(sv.w))))))));
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        } else {
            for (uint32_t r = tid; r < rank; r += 256u) {
                sm_ph[r] = __bfloat162float(pred_codebook[p_off + r]) * __bfloat162float(h_sel[h_off + r]);
            }
            __syncthreads();
            for (uint32_t c = warp; c < top_k; c += 8u) {
                const int32_t cand_tok = cand_ids[c_base + c];
                const uint64_t s_off   = (uint64_t)cand_tok * rank;
                float acc = 0.0f;
                for (uint32_t r = lane; r < rank; r += 32u) {
                    acc = fmaf(sm_ph[r], __bfloat162float(succ_codebook[s_off + r]), acc);
                }
                const float dot = warp_sum(acc);
                if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
            }
        }
        __syncthreads();

        if (tid == 0u) {
            uint32_t best_idx = 0u;
            float best_val = -INFINITY;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v != v) { best_idx = c; break; }
                if (c == 0u || v > best_val) { best_val = v; best_idx = c; }
            }
            float sum_exp = 0.0f;
            float min_val = best_val;
            for (uint32_t c = 0u; c < top_k; ++c) {
                const float v = sm_scores[c];
                if (v == v) {
                    sum_exp += expf(v - best_val);
                    if (v < min_val) min_val = v;
                }
            }
            sum_exp += 16.0f * expf(min_val - best_val);
            const float p = (sum_exp > 0.0f) ? (1.0f / sum_exp) : 0.0f;
            const int32_t chosen = cand_ids[c_base + best_idx];
            bparams->draft_tokens[s * DFLASH2_MAX_BATCH_W + 7u + slot] = chosen;
            bparams->slot_prob[s * DFLASH2_MAX_BATCH_W + 7u + slot]    = p;
            sm_pred_tok = chosen;
        }
    }
}

/* ============================================================================
 * Target Engine Tap-Extraction & T<=8 Verify/Commit Kernels
 * ============================================================================ */

template <bool R_BF16>
__global__ void __launch_bounds__(256)
dflash2_hc_contract_to_tap_kernel(
    const void* __restrict__ d_R,
    __nv_bfloat16* __restrict__ d_taps,
    uint32_t T, uint32_t E, uint32_t hc,
    uint32_t num_taps, uint32_t tap_slot)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)T * E;
    if (idx >= total) return;
    const uint32_t t = (uint32_t)(idx / E);
    const uint32_t d = (uint32_t)(idx % E);
    const uint64_t base = (uint64_t)t * hc * E + d;
    float sum = 0.0f;
    if constexpr (R_BF16) {
        const __nv_bfloat16* r_bf = (const __nv_bfloat16*)d_R;
        for (uint32_t s = 0; s < hc; ++s) {
            sum += __bfloat162float(r_bf[base + (uint64_t)s * E]);
        }
    } else {
        const float* r_f32 = (const float*)d_R;
        for (uint32_t s = 0; s < hc; ++s) {
            sum += r_f32[base + (uint64_t)s * E];
        }
    }
    const uint64_t tap_off = ((uint64_t)t * num_taps + tap_slot) * E + d;
    d_taps[tap_off] = __float2bfloat16_rn(sum / (float)hc);
}

__global__ void __launch_bounds__(32)
dflash2_ple_hash_verify_kernel(
    uint64_t* __restrict__ row_ids,
    const int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id)
{
    __shared__ int32_t s_prev[8];
    __shared__ int32_t s_ctx[8];
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    for (uint32_t s = 0; s < ngram_size; ++s) s_prev[s] = ple_prev[s];

    for (uint32_t ti = 0; ti < T; ++ti) {
        bool cut = false;
        const int32_t tok = tokens[ti];
        s_ctx[0] = tok;
        for (uint32_t s = 1u; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : s_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2u; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1u; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                row_ids[(uint64_t)ti * n_heads + h] =
                    (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) s_prev[s] = s_prev[s - 1];
        s_prev[0] = tok;
    }
    /* Read-only: does NOT mutate ple_prev! */
}

template <int PLE_FMT>
__global__ void __launch_bounds__(256)
dflash2_ple_gather_verify_kernel(
    float* __restrict__ ple_emb,
    const void* __restrict__ ple_table,
    const void* __restrict__ ple_scales,
    const float* __restrict__ q4_lut,
    const uint64_t* __restrict__ row_ids,
    uint32_t T, uint32_t n_heads, uint32_t row_dim)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = row_ids[(uint64_t)t * n_heads + h];
        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc = __half2float(((const __half*)ple_scales)[r]);
            ple_emb[(uint64_t)t * E + i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP8) {
            ple_emb[(uint64_t)t * E + i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r, c, row_dim);
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP16) {
            ple_emb[(uint64_t)t * E + i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, q4_lut, r, c, row_dim);
        } else {
            ple_emb[(uint64_t)t * E + i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

__global__ void __launch_bounds__(256)
dflash2_ple_conv_verify_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ history,
    float* __restrict__ saved_normed,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
    float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
    float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];

    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        saved_normed[p] = cur;
        const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        R[p] += gated[p] + dev_silu(v);
    }
    /* Read-only: does NOT mutate history! */
}

__global__ void __launch_bounds__(256)
dflash2_gdn_conv_silu_verify_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ history,
    float* __restrict__ saved_raw,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    float h0 = history[0ull * C + c];
    float h1 = history[1ull * C + c];
    float h2 = history[2ull * C + c];

    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = qkv[p];
        saved_raw[p] = raw;
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        qkv[p] = dev_silu(v);
    }
    /* Read-only: does NOT mutate history! */
}

__global__ void __launch_bounds__(32)
dflash2_set_verify_ctrl_kernel(DecodeControl* __restrict__ ctrl, const DFlash2VerifyState* __restrict__ vst) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        ctrl->token_id   = vst->vtoks[0];
        ctrl->pos        = vst->pos0;
        ctrl->rope_delta = vst->rope_delta;
    }
}

__global__ void __launch_bounds__(32)
dflash2_prep_verify_from_draft_kernel(
    DFlash2VerifyState* __restrict__ vst,
    const int32_t* __restrict__ draft_tokens,
    int32_t anchor_token, uint32_t pos0, uint32_t kd, int32_t rope_delta, uint32_t ignore_eos,
    int32_t spec_stop_tok)
{
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        vst->vtoks[0]      = anchor_token;
        vst->pos0          = pos0;
        vst->kd            = kd;
        vst->n_acc         = 0u;
        vst->rope_delta    = rope_delta;
        vst->ignore_eos    = ignore_eos;
        vst->spec_stop_tok = spec_stop_tok;
    } else if (tid <= kd) {
        vst->vtoks[tid] = draft_tokens[tid - 1u];
    }
}

__global__ void __launch_bounds__(32)
dflash2_eval_accept_kernel(DFlash2VerifyState* __restrict__ vst, uint32_t* __restrict__ d_n_acc,
                           uint32_t kd, int32_t eos0, int32_t eos1) {
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const bool ignore_eos = (vst->ignore_eos != 0u);
    const int32_t spec_stop = vst->spec_stop_tok;
    uint32_t n_acc = 0u;
    for (uint32_t i = 0; i < kd; ++i) {
        const int32_t vt = vst->ver_argmax[i];
        const bool hit_eos = !ignore_eos && ((eos0 >= 0 && vt == eos0) || (eos1 >= 0 && vt == eos1));
        const bool hit_stop = (spec_stop >= 0 && vt == spec_stop);
        if (vt == vst->vtoks[i + 1u] && !hit_eos && !hit_stop) {
            n_acc = i + 1u;
        } else {
            break;
        }
    }
    vst->n_acc     = n_acc;
    vst->bonus_tok = vst->ver_argmax[n_acc];
    d_n_acc[0]     = n_acc;
}

__global__ void __launch_bounds__(32)
dflash2_eval_accept_linear64_kernel(
    DFlash2Linear64VerifyState* __restrict__ vst64,
    uint32_t* __restrict__ d_n_acc,
    uint32_t kd,
    int32_t eos0,
    int32_t eos1)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    uint32_t eff_kd = (kd < DFLASH2_SUFFIX_BIGJUMP_MAX_T) ? kd : (DFLASH2_SUFFIX_BIGJUMP_MAX_T - 1u);
    if (vst64->kd > 0u && vst64->kd < eff_kd) eff_kd = vst64->kd;
    const bool ignore_eos = (vst64->ignore_eos != 0u);
    const int32_t spec_stop = vst64->spec_stop_tok;
    uint32_t n_acc = 0u;
    for (uint32_t i = 0u; i < eff_kd; ++i) {
        const int32_t vt = vst64->ver_argmax[i];
        const bool hit_eos = !ignore_eos && ((eos0 >= 0 && vt == eos0) || (eos1 >= 0 && vt == eos1));
        const bool hit_stop = (spec_stop >= 0 && vt == spec_stop);
        if (vt == vst64->vtoks[i + 1u] && !hit_eos && !hit_stop) {
            n_acc = i + 1u;
        } else {
            break;
        }
    }
    vst64->kd        = eff_kd;
    vst64->n_acc     = n_acc;
    vst64->bonus_tok = vst64->ver_argmax[n_acc];
    if (d_n_acc) d_n_acc[0] = n_acc;
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
dflash2_gdn_commit_recovery_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, rec_stride, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, rec_stride, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, rec_stride, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t Hk, uint32_t Hv,
    uint32_t rec_stride = DFLASH2_MAX_BLOCK)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    const uint32_t g = blockIdx.y / Hv;
    const uint32_t h = blockIdx.y % Hv;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t npt = D >> 5;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[0] + 1u;

    void* state = state_ptrs[g];
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state + idx;
        if constexpr (npt == 4u) {
            const uint2 sv = *(const uint2*)sp;
            s[0] = bf16x2_lo_f32(sv.x); s[1] = bf16x2_hi_f32(sv.x);
            s[2] = bf16x2_lo_f32(sv.y); s[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) s[i] = __bfloat162float(sp[i]);
        }
    } else {
        const float* sp = (const float*)state + idx;
        if constexpr (npt == 4u) {
            const float4 sv = *(const float4*)sp;
            s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) s[i] = sp[i];
        }
    }

    const uint64_t dec_base = (uint64_t)g * rec_stride * Hv;
    const uint64_t del_base = (uint64_t)g * rec_stride * Hv * D;
    const uint64_t k_base   = (uint64_t)g * rec_stride * Hk * D;

    for (uint32_t t = 0; t < n_commit; ++t) {
        const float decay = rec_decay[dec_base + (uint64_t)t * Hv + h];
        const float delta = rec_delta[del_base + ((uint64_t)t * Hv + h) * D + dv];
        const float* kp   = rec_k + k_base + ((uint64_t)t * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            s[0] = fmaf(kv.x, delta, __fmul_rn(s[0], decay));
            s[1] = fmaf(kv.y, delta, __fmul_rn(s[1], decay));
            s[2] = fmaf(kv.z, delta, __fmul_rn(s[2], decay));
            s[3] = fmaf(kv.w, delta, __fmul_rn(s[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[i] = fmaf(kp[i], delta, __fmul_rn(s[i], decay));
            }
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) s[i] = __bfloat162float(__float2bfloat16_rn(s[i]));
        }
    }

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
        if constexpr (npt == 4u) {
            *(uint2*)sp = pack_bf16x4(make_float4(s[0], s[1], s[2], s[3]));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = __float2bfloat16_rn(s[i]);
        }
    } else {
        float* sp = (float*)state + idx;
        if constexpr (npt == 4u) {
            *(float4*)sp = make_float4(s[0], s[1], s[2], s[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = s[i];
        }
    }
}

/* ============================================================================
 * Lossless Lazy Double-Buffered GDN Scan, Mark, Clear & Boundary Flush Kernels
 * for c1 DFlash2 Verify (Linear + 37-Node Tree + Conditional SWITCH/IF Graphs)
 * ============================================================================ */

template <uint32_t D, bool STATE_BF16 = false, bool COMMIT_INPLACE = false>
__global__ void __launch_bounds__(128)
dflash2_gdn_scan_verify_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [2, DFLASH2_MAX_TREE, Hv, D] */
    float* __restrict__ rec_k_layer,     /* [2, DFLASH2_MAX_TREE, Hk, D] */
    float* __restrict__ rec_decay_layer, /* [2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2LazyGdnState* __restrict__ lazy_gdn,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t h       = blockIdx.y;
    if (h >= Hv) return;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * D;

    const uint32_t n_pend  = (lazy_gdn != nullptr) ? lazy_gdn->pending : 0u;
    const uint32_t rd_bank = (lazy_gdn != nullptr) ? (lazy_gdn->bank & 1u) : 0u;
    const uint32_t is_tree = (lazy_gdn != nullptr) ? lazy_gdn->is_tree : 0u;
    const uint32_t wr_bank = (lazy_gdn != nullptr) ? (rd_bank ^ 1u) : 0u;

    const uint64_t rd_dec_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t rd_del_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv * D;
    const uint64_t rd_k_base   = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hk * D;
    const uint64_t wr_dec_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t wr_del_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv * D;
    const uint64_t wr_k_base   = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hk * D;

    if constexpr (D == 128u) {
        /* 8 half-warps (16 lanes x 8 dk = 128-bit uint4 BF16 / 2x float4 FP32 state I/O) */
        const uint32_t subwarp = threadIdx.x >> 4;   /* 0..7 */
        const uint32_t hlane   = threadIdx.x & 15u;  /* 0..15 */
        const uint32_t dv      = blockIdx.x * 8u + subwarp;
        if (dv >= 128u) return;
        const uint32_t k0  = hlane * 8u;
        const uint64_t idx = ((uint64_t)h * 128u + dv) * 128u + k0;

        float st[8];
        if constexpr (STATE_BF16) {
            df2_unpack_bf16_x8(st, df2_load_raw_bf16_x8((const __nv_bfloat16*)state + idx));
        } else {
            const float* sp = (const float*)state + idx;
            const float4 sv0 = __ldcs((const float4*)sp);
            const float4 sv1 = __ldcs((const float4*)(sp + 4u));
            st[0] = sv0.x; st[1] = sv0.y; st[2] = sv0.z; st[3] = sv0.w;
            st[4] = sv1.x; st[5] = sv1.y; st[6] = sv1.z; st[7] = sv1.w;
        }

        if (n_pend > 0u) {
            for (uint32_t d = 0u; d < n_pend; ++d) {
                const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d] : d;
                const float decay  = rec_decay_layer[rd_dec_base + (uint64_t)row * Hv + h];
                const float delta  = rec_delta_layer[rd_del_base + ((uint64_t)row * Hv + h) * 128u + dv];
                const float* kp    = rec_k_layer + rd_k_base + ((uint64_t)row * Hk + kh) * 128u + k0;
                const float4 k0v   = *(const float4*)kp;
                const float4 k1v   = *(const float4*)(kp + 4u);
                st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
                st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
                st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
                st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
                st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
                st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
                st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
                st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
                if constexpr (STATE_BF16) {
                    df2_round_bf16_x8(st);
                }
            }
            if constexpr (!COMMIT_INPLACE) {
                if constexpr (STATE_BF16) {
                    df2_store_bf16_x8((__nv_bfloat16*)state + idx, st, false);
                } else {
                    float* sp = (float*)state + idx;
                    __stcs((float4*)sp,       make_float4(st[0], st[1], st[2], st[3]));
                    __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
                }
            }
        }

        const bool write_k = (!COMMIT_INPLACE) && (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
        #pragma unroll 1
        for (uint32_t t = 0u; t < T; ++t) {
            const float* q = qkv + (uint64_t)t * C + kh * 128u + k0;
            const float* k = q + Hk * 128u;
            const float decay = a[(uint64_t)t * Hv + h];
            const float beta  = b[(uint64_t)t * Hv + h];
            const float4 q0v = *(const float4*)q;
            const float4 q1v = *(const float4*)(q + 4u);
            const float4 k0v = *(const float4*)k;
            const float4 k1v = *(const float4*)(k + 4u);
            if constexpr (!COMMIT_INPLACE) {
                if (write_k) {
                    float* rkp = rec_k_layer + wr_k_base + ((uint64_t)t * Hk + kh) * 128u + k0;
                    *(float4*)rkp       = k0v;
                    *(float4*)(rkp + 4u) = k1v;
                }
                if (dv == 0u && hlane == 0u) {
                    rec_decay_layer[wr_dec_base + (uint64_t)t * Hv + h] = decay;
                }
            }
            const float v = qkv[(uint64_t)t * C + 2u * Hk * 128u + h * 128u + dv];
            st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
            st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
            st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
            st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);
            const float u_lo = fmaf(st[3], k0v.w, fmaf(st[2], k0v.z, fmaf(st[1], k0v.y, fmaf(st[0], k0v.x, 0.0f))));
            const float u_hi = fmaf(st[7], k1v.w, fmaf(st[6], k1v.z, fmaf(st[5], k1v.y, fmaf(st[4], k1v.x, 0.0f))));
            const float delta = (v - df2_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

            st[0] = fmaf(k0v.x, delta, st[0]); st[1] = fmaf(k0v.y, delta, st[1]);
            st[2] = fmaf(k0v.z, delta, st[2]); st[3] = fmaf(k0v.w, delta, st[3]);
            st[4] = fmaf(k1v.x, delta, st[4]); st[5] = fmaf(k1v.y, delta, st[5]);
            st[6] = fmaf(k1v.z, delta, st[6]); st[7] = fmaf(k1v.w, delta, st[7]);
            const float o_lo = fmaf(st[3], q0v.w, fmaf(st[2], q0v.z, fmaf(st[1], q0v.y, fmaf(st[0], q0v.x, 0.0f))));
            const float o_hi = fmaf(st[7], q1v.w, fmaf(st[6], q1v.z, fmaf(st[5], q1v.y, fmaf(st[4], q1v.x, 0.0f))));
            const float o = df2_halfwarp_sum_bitexact(o_lo, o_hi);
            if (hlane == 0u) {
                out[((uint64_t)t * Hv + h) * 128u + dv] = o;
                if constexpr (!COMMIT_INPLACE) {
                    rec_delta_layer[wr_del_base + ((uint64_t)t * Hv + h) * 128u + dv] = delta;
                }
            }
            if constexpr (!COMMIT_INPLACE && STATE_BF16) {
                df2_round_bf16_x8(st);
            }
        }
        if constexpr (COMMIT_INPLACE) {
            if constexpr (STATE_BF16) {
                df2_store_bf16_x8((__nv_bfloat16*)state + idx, st, false);
            } else {
                float* sp = (float*)state + idx;
                __stcs((float4*)sp,       make_float4(st[0], st[1], st[2], st[3]));
                __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
            }
        }
        return;
    }

    /* Fallback path for synthetic head dims D in {32, 64, 96} */
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * npt;
    const uint64_t idx  = ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
    } else {
        const float* sp = (const float*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = sp[i];
    }

    if (n_pend > 0u) {
        for (uint32_t d = 0u; d < n_pend; ++d) {
            const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d] : d;
            const float decay  = rec_decay_layer[rd_dec_base + (uint64_t)row * Hv + h];
            const float delta  = rec_delta_layer[rd_del_base + ((uint64_t)row * Hv + h) * D + dv];
            const float* kp    = rec_k_layer + rd_k_base + ((uint64_t)row * Hk + kh) * D + k0;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) {
                st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
                if constexpr (STATE_BF16) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
            }
        }
        if constexpr (!COMMIT_INPLACE) {
            if constexpr (STATE_BF16) {
                __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
                #pragma unroll
                for (uint32_t i = 0u; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
            } else {
                float* sp = (float*)state + idx;
                #pragma unroll
                for (uint32_t i = 0u; i < npt; ++i) sp[i] = st[i];
            }
        }
    }

    const bool write_k = (!COMMIT_INPLACE) && (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    for (uint32_t t = 0u; t < T; ++t) {
        const float* q = qkv + (uint64_t)t * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h];
        const float beta  = b[(uint64_t)t * Hv + h];
        float qv[npt], kv[npt];
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            qv[i] = q[i]; kv[i] = k[i];
            if constexpr (!COMMIT_INPLACE) {
                if (write_k) rec_k_layer[wr_k_base + ((uint64_t)t * Hk + kh) * D + k0 + i] = kv[i];
            }
        }
        if constexpr (!COMMIT_INPLACE) {
            if (dv == 0u && lane == 0u) rec_decay_layer[wr_dec_base + (uint64_t)t * Hv + h] = decay;
        }
        const float v = qkv[(uint64_t)t * C + 2u * Hk * D + h * D + dv];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            st[i] = __fmul_rn(st[i], decay);
            u = fmaf(st[i], kv[i], u);
        }
        const float delta = (v - warp_sum(u)) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            st[i] = fmaf(kv[i], delta, st[i]);
            o = fmaf(st[i], qv[i], o);
        }
        o = warp_sum(o);
        if (lane == 0u) {
            out[((uint64_t)t * Hv + h) * D + dv] = o;
            if constexpr (!COMMIT_INPLACE) {
                rec_delta_layer[wr_del_base + ((uint64_t)t * Hv + h) * D + dv] = delta;
            }
        }
        if constexpr (!COMMIT_INPLACE && STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }
    if constexpr (COMMIT_INPLACE) {
        if constexpr (STATE_BF16) {
            __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
        } else {
            float* sp = (float*)state + idx;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = st[i];
        }
    }
}

__global__ void __launch_bounds__(32)
dflash2_mark_gdn_pending_linear_kernel(
    DFlash2LazyGdnState* __restrict__ lazy_gdn,
    const uint32_t* __restrict__ d_n_acc)
{
    if (threadIdx.x == 0u) {
        const uint32_t new_bank = (lazy_gdn->bank & 1u) ^ 1u;
        uint32_t n_commit = d_n_acc[0] + 1u;
        if (n_commit > DFLASH2_MAX_TREE) n_commit = DFLASH2_MAX_TREE;
        lazy_gdn->bank    = new_bank;
        lazy_gdn->is_tree = 0u;
        lazy_gdn->pending = n_commit;
    }
}

__global__ void __launch_bounds__(32)
dflash2_mark_gdn_pending_tree_kernel(
    DFlash2LazyGdnState* __restrict__ lazy_gdn,
    const DFlash2TreeVerifyState* __restrict__ tvst)
{
    const uint32_t tid      = threadIdx.x;
    const uint32_t new_bank = (lazy_gdn->bank & 1u) ^ 1u;
    uint32_t n_commit = tvst->n_acc + 1u;
    if (n_commit > DFLASH2_MAX_TREE) n_commit = DFLASH2_MAX_TREE;
    if (tid < n_commit) {
        lazy_gdn->path[new_bank][tid] = tvst->commit_rows[tid];
    }
    __syncwarp();
    if (tid == 0u) {
        lazy_gdn->bank    = new_bank;
        lazy_gdn->is_tree = 1u;
        lazy_gdn->pending = n_commit;
    }
}

__global__ void __launch_bounds__(32)
dflash2_clear_gdn_pending_kernel(DFlash2LazyGdnState* __restrict__ lazy_gdn) {
    if (threadIdx.x == 0u) {
        lazy_gdn->pending = 0u;
    }
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
dflash2_gdn_flush_pending_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2LazyGdnState* __restrict__ lazy_gdn,
    uint32_t Hk, uint32_t Hv)
{
    const uint32_t n_commit = lazy_gdn->pending;
    if (n_commit == 0u) return;

    const uint32_t g       = blockIdx.y / Hv;
    const uint32_t h       = blockIdx.y % Hv;
    const uint32_t rd_bank = lazy_gdn->bank & 1u;
    const uint32_t is_tree = lazy_gdn->is_tree;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint64_t gb      = (uint64_t)g * 2ull + rd_bank;
    const uint64_t dec_base = gb * DFLASH2_MAX_TREE * Hv;
    const uint64_t del_base = gb * DFLASH2_MAX_TREE * Hv * D;
    const uint64_t k_base   = gb * DFLASH2_MAX_TREE * Hk * D;
    void* state = state_ptrs[g];

    if constexpr (D == 128u) {
        const uint32_t subwarp = threadIdx.x >> 4;
        const uint32_t hlane   = threadIdx.x & 15u;
        const uint32_t dv      = blockIdx.x * 8u + subwarp;
        if (dv >= 128u) return;
        const uint32_t k0  = hlane * 8u;
        const uint64_t idx = ((uint64_t)h * 128u + dv) * 128u + k0;

        float st[8];
        if constexpr (STATE_BF16) {
            df2_unpack_bf16_x8(st, df2_load_raw_bf16_x8((const __nv_bfloat16*)state + idx));
        } else {
            const float* sp = (const float*)state + idx;
            const float4 sv0 = __ldcs((const float4*)sp);
            const float4 sv1 = __ldcs((const float4*)(sp + 4u));
            st[0] = sv0.x; st[1] = sv0.y; st[2] = sv0.z; st[3] = sv0.w;
            st[4] = sv1.x; st[5] = sv1.y; st[6] = sv1.z; st[7] = sv1.w;
        }
        for (uint32_t d = 0u; d < n_commit; ++d) {
            const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d] : d;
            const float decay  = rec_decay[dec_base + (uint64_t)row * Hv + h];
            const float delta  = rec_delta[del_base + ((uint64_t)row * Hv + h) * 128u + dv];
            const float* kp    = rec_k + k_base + ((uint64_t)row * Hk + kh) * 128u + k0;
            const float4 k0v   = *(const float4*)kp;
            const float4 k1v   = *(const float4*)(kp + 4u);
            st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
            st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
            st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
            st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
            st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
            st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
            st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
            st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
            if constexpr (STATE_BF16) {
                df2_round_bf16_x8(st);
            }
        }
        if constexpr (STATE_BF16) {
            df2_store_bf16_x8((__nv_bfloat16*)state + idx, st, false);
        } else {
            float* sp = (float*)state + idx;
            __stcs((float4*)sp,       make_float4(st[0], st[1], st[2], st[3]));
            __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
        }
        return;
    }

    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * npt;
    const uint64_t idx  = ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
    } else {
        const float* sp = (const float*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = sp[i];
    }
    for (uint32_t d = 0u; d < n_commit; ++d) {
        const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d] : d;
        const float decay  = rec_decay[dec_base + (uint64_t)row * Hv + h];
        const float delta  = rec_delta[del_base + ((uint64_t)row * Hv + h) * D + dv];
        const float* kp    = rec_k + k_base + ((uint64_t)row * Hk + kh) * D + k0;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
            if constexpr (STATE_BF16) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }
    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
    } else {
        float* sp = (float*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) sp[i] = st[i];
    }
}

__global__ void __launch_bounds__(256)
dflash2_commit_conv_ple_kernel(
    float* const* __restrict__ gdn_hist_ptrs,
    const float* __restrict__ gdn_saved_raw, /* [num_gdn_layers, gdn_saved_stride, conv_dim] */
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_hist_frames, /* lin_conv_k - 1 = 3 */
    float* __restrict__ ple_hist,
    const float* __restrict__ ple_saved_normed, /* [gdn_saved_stride, hc_dim] */
    uint32_t hc_dim,
    uint32_t ple_hist_frames, /* 9 */
    int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ d_vtoks,
    uint32_t ple_ngram_size,
    const uint32_t* __restrict__ d_n_acc,
    uint32_t gdn_saved_stride = DFLASH2_MAX_BLOCK)
{
    const uint32_t n_commit = d_n_acc[0] + 1u;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    /* 1. Slide GDN conv1d history for all GDN layers */
    const uint64_t total_gdn_c = (uint64_t)num_gdn_layers * conv_dim;
    for (uint64_t i = tid; i < total_gdn_c; i += stride) {
        const uint32_t g = (uint32_t)(i / conv_dim);
        const uint32_t c = (uint32_t)(i % conv_dim);
        float* hist = gdn_hist_ptrs[g];
        const float* raw = gdn_saved_raw + (uint64_t)g * gdn_saved_stride * conv_dim;
        for (uint32_t j = 0; j < lin_hist_frames; ++j) {
            const uint32_t back = (lin_hist_frames - 1u) - j;
            hist[(uint64_t)j * conv_dim + c] =
                (back < n_commit) ? raw[(uint64_t)(n_commit - 1u - back) * conv_dim + c]
                                  : hist[(uint64_t)(j + n_commit) * conv_dim + c];
        }
    }

    /* 2. Slide PLE dilated conv history */
    if (ple_hist && ple_saved_normed && ple_hist_frames > 0u) {
        for (uint64_t c = tid; c < (uint64_t)hc_dim; c += stride) {
            for (uint32_t j = 0; j < ple_hist_frames; ++j) {
                const uint32_t back = (ple_hist_frames - 1u) - j;
                ple_hist[(uint64_t)j * hc_dim + c] =
                    (back < n_commit) ? ple_saved_normed[(uint64_t)(n_commit - 1u - back) * hc_dim + c]
                                      : ple_hist[(uint64_t)(j + n_commit) * hc_dim + c];
            }
        }
    }

    /* 3. Slide PLE prev token history (thread 0, shared temp -> 0 local-memory spill) */
    __shared__ int32_t s_tmp[8];
    if (tid == 0u && ple_prev && d_vtoks && ple_ngram_size > 0u) {
        for (uint32_t s = 0; s < ple_ngram_size; ++s) {
            s_tmp[s] = (s < n_commit) ? d_vtoks[n_commit - 1u - s] : ple_prev[s - n_commit];
        }
        for (uint32_t s = 0; s < ple_ngram_size; ++s) ple_prev[s] = s_tmp[s];
    }
}

/* ============================================================================
 * Batched B in [2, 4] Target Engine Verify & Commit Kernels (step-major row = d*B + s)
 * ============================================================================ */

__global__ void __launch_bounds__(32)
batch_df_prep_verify_ctrls_kernel(
    BatchDecodeControl* __restrict__ bctrls,
    const DFlash2BatchVerifyState* __restrict__ bvst,
    uint32_t B, uint32_t kd)
{
    const uint32_t W   = kd + 1u;
    const uint32_t tot = B * W;
    for (uint32_t tid = threadIdx.x; tid < tot; tid += 32u) {
        const uint32_t d = tid / B;
        const uint32_t s = tid % B;
        bctrls[d].token_ids[s]  = bvst->vtoks[tid];
        bctrls[d].pos[s]        = bvst->pos0[s] + d;
        bctrls[d].slot_ids[s]   = s;
        bctrls[d].rope_delta[s] = bvst->rope_delta[s];
    }
}

__global__ void __launch_bounds__(32)
batch_df_ple_hash_verify_kernel(
    uint64_t* __restrict__ row_ids,
    const int32_t* __restrict__ ple_prev_all,
    const int32_t* __restrict__ vtoks,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t B, uint32_t W, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id)
{
    const uint32_t s = blockIdx.x;
    if (s >= B || threadIdx.x != 0u) return;
    __shared__ int32_t s_prev[8];
    __shared__ int32_t s_ctx[8];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    const int32_t* ple_prev = ple_prev_all + (uint64_t)s * ple_prev_stride;
    for (uint32_t i = 0; i < ngram_size; ++i) s_prev[i] = ple_prev[i];

    for (uint32_t d = 0; d < W; ++d) {
        const uint32_t row = d * B + s;
        bool cut = false;
        const int32_t tok = vtoks[row];
        s_ctx[0] = tok;
        for (uint32_t i = 1u; i < ngram_size; ++i) {
            const int32_t t = cut ? ple_eos_id : s_prev[i - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[i] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2u; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1u; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                row_ids[(uint64_t)row * n_heads + h] =
                    (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (uint32_t i = ngram_size - 1u; i > 0u; --i) s_prev[i] = s_prev[i - 1u];
        s_prev[0] = tok;
    }
}

__global__ void __launch_bounds__(256)
batch_df_ple_conv_verify_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ history_all,
    float* __restrict__ saved_normed, /* [B, 8, C] */
    const float* __restrict__ w,
    uint32_t B, uint32_t W, uint32_t C, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C || s >= B) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float* history = history_all + (uint64_t)s * hist_stride;
    float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
    float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
    float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];

    for (uint32_t d = 0u; d < W; ++d) {
        const uint64_t p = (uint64_t)(d * B + s) * C + c;
        const float cur = normed[p];
        saved_normed[((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * C + c] = cur;
        const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        R[p] += gated[p] + dev_silu(v);
    }
}

__global__ void __launch_bounds__(256)
batch_df_gdn_conv_silu_verify_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ history_all,
    float* __restrict__ saved_raw_layer, /* [B_stride, 8, C] */
    const float* __restrict__ w,
    uint32_t B, uint32_t W, uint32_t C, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s = blockIdx.y;
    if (c >= C || s >= B) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float* history = history_all + (uint64_t)s * hist_stride;
    float h0 = history[0ull * C + c];
    float h1 = history[1ull * C + c];
    float h2 = history[2ull * C + c];

    for (uint32_t d = 0u; d < W; ++d) {
        const uint64_t p = (uint64_t)(d * B + s) * C + c;
        const float raw = qkv[p];
        saved_raw_layer[((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * C + c] = raw;
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        qkv[p] = dev_silu(v);
    }
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
batch_df_gdn_scan_verify_kernel(
    float* __restrict__ out,
    const void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [B_stride, 8, Hv, D] */
    float* __restrict__ rec_k_layer,     /* [B_stride, 8, Hk, D] */
    float* __restrict__ rec_decay_layer, /* [B_stride, 8, Hv] */
    uint32_t B, uint32_t W, uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t lin_state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h  = blockIdx.y;
    const uint32_t s  = blockIdx.z;
    if (dv >= D || h >= Hv || s >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k0      = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * D;
    const uint64_t idx     = (uint64_t)s * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state_all + idx;
        if constexpr (npt == 4u) {
            const uint2 sv = *(const uint2*)sp;
            st[0] = bf16x2_lo_f32(sv.x); st[1] = bf16x2_hi_f32(sv.x);
            st[2] = bf16x2_lo_f32(sv.y); st[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
        }
    } else {
        const float* sp = (const float*)state_all + idx;
        if constexpr (npt == 4u) {
            const float4 sv = *(const float4*)sp;
            st[0] = sv.x; st[1] = sv.y; st[2] = sv.z; st[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = sp[i];
        }
    }

    const bool write_k = (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    for (uint32_t d = 0u; d < W; ++d) {
        const uint32_t row = d * B + s;
        const float* q = qkv + (uint64_t)row * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)row * Hv + h];
        const float beta  = b[(uint64_t)row * Hv + h];
        float qv[npt], kv[npt];
        if constexpr (npt == 4u) {
            const float4 q4 = *(const float4*)q;
            const float4 k4 = *(const float4*)k;
            qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
            if (write_k) {
                *(float4*)(rec_k_layer + (((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * D + k0) = k4;
            }
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                qv[i] = q[i]; kv[i] = k[i];
                if (write_k) rec_k_layer[(((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * D + k0 + i] = kv[i];
            }
        }
        if (dv == 0u && lane == 0u) {
            rec_decay_layer[((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hv + h] = decay;
        }

        const float v = qkv[(uint64_t)row * C + 2u * Hk * D + h * D + dv];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = __fmul_rn(st[i], decay);
            u = fmaf(st[i], kv[i], u);
        }
        const float delta = (v - warp_sum(u)) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = fmaf(kv[i], delta, st[i]);
            o = fmaf(st[i], qv[i], o);
        }
        o = warp_sum(o);
        if (lane == 0u) {
            out[((uint64_t)row * Hv + h) * D + dv] = o;
            rec_delta_layer[(((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hv + h) * D + dv] = delta;
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }
}

__global__ void __launch_bounds__(32)
batch_df_eval_accept_kernel(DFlash2BatchVerifyState* __restrict__ bvst, uint32_t B, uint32_t kd,
                            int32_t eos0, int32_t eos1) {
    const uint32_t s = threadIdx.x;
    if (s >= B) return;
    const bool slot_ignore_eos = ((bvst->ignore_eos_mask >> s) & 1u) != 0u;
    const int32_t spec_stop = bvst->spec_stop_tok;
    uint32_t n_acc = 0u;
    for (uint32_t d = 0u; d < kd; ++d) {
        const int32_t vt = bvst->ver_argmax[d * B + s];
        const bool hit_eos = !slot_ignore_eos && ((eos0 >= 0 && vt == eos0) || (eos1 >= 0 && vt == eos1));
        const bool hit_stop = (spec_stop >= 0 && vt == spec_stop);
        if (vt == bvst->vtoks[(d + 1u) * B + s] && !hit_eos && !hit_stop) {
            n_acc = d + 1u;
        } else {
            break;
        }
    }
    bvst->n_acc[s]     = n_acc;
    bvst->bonus_tok[s] = bvst->ver_argmax[n_acc * B + s];
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
batch_df_gdn_commit_recovery_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, B_stride, 8, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, B_stride, 8, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, B_stride, 8, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t B, uint32_t B_stride, uint32_t Hk, uint32_t Hv, uint64_t lin_state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t g  = blockIdx.y / Hv;
    const uint32_t h  = blockIdx.y % Hv;
    const uint32_t s  = blockIdx.z;
    if (dv >= D || s >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k0      = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[s] + 1u;

    void* state_all = state_ptrs[g];
    const uint64_t idx = (uint64_t)s * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state_all + idx;
        if constexpr (npt == 4u) {
            const uint2 sv = *(const uint2*)sp;
            st[0] = bf16x2_lo_f32(sv.x); st[1] = bf16x2_hi_f32(sv.x);
            st[2] = bf16x2_lo_f32(sv.y); st[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
        }
    } else {
        const float* sp = (const float*)state_all + idx;
        if constexpr (npt == 4u) {
            const float4 sv = *(const float4*)sp;
            st[0] = sv.x; st[1] = sv.y; st[2] = sv.z; st[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = sp[i];
        }
    }

    const uint64_t gs = (uint64_t)g * B_stride + s;
    const uint64_t dec_base = gs * DFLASH2_MAX_BATCH_W * Hv;
    const uint64_t del_base = gs * DFLASH2_MAX_BATCH_W * Hv * D;
    const uint64_t k_base   = gs * DFLASH2_MAX_BATCH_W * Hk * D;

    for (uint32_t d = 0u; d < n_commit; ++d) {
        const float decay = rec_decay[dec_base + (uint64_t)d * Hv + h];
        const float delta = rec_delta[del_base + ((uint64_t)d * Hv + h) * D + dv];
        const float* kp   = rec_k + k_base + ((uint64_t)d * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            st[0] = fmaf(kv.x, delta, __fmul_rn(st[0], decay));
            st[1] = fmaf(kv.y, delta, __fmul_rn(st[1], decay));
            st[2] = fmaf(kv.z, delta, __fmul_rn(st[2], decay));
            st[3] = fmaf(kv.w, delta, __fmul_rn(st[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = (__nv_bfloat16*)state_all + idx;
        if constexpr (npt == 4u) {
            *(uint2*)sp = pack_bf16x4(make_float4(st[0], st[1], st[2], st[3]));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
        }
    } else {
        float* sp = (float*)state_all + idx;
        if constexpr (npt == 4u) {
            *(float4*)sp = make_float4(st[0], st[1], st[2], st[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = st[i];
        }
    }
}

/* Sprint 33C: Dedicated D=128 16-lane half-warp (npt=8) Batched GDN Scan-Verify with
 * 128-bit L2::evict_first state loads, SMEM q/k broadcast (8x less q/k global loads),
 * and 100% bit-exact df2_halfwarp_sum_bitexact reduction! */
template <bool STATE_BF16>
__global__ void __launch_bounds__(128, 8)
batch_df_gdn_scan_verify_d128_kernel(
    float* __restrict__ out,
    const void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [B_stride, W_max, Hv, 128] */
    float* __restrict__ rec_k_layer,     /* [B_stride, W_max, Hk, 128] */
    float* __restrict__ rec_decay_layer, /* [B_stride, W_max, Hv] */
    uint32_t B, uint32_t W, uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t lin_state_stride)
{
    constexpr uint32_t T_CHUNK = 4u;
    __shared__ float4 s_q_lo[T_CHUNK][16];
    __shared__ float4 s_q_hi[T_CHUNK][16];
    __shared__ float4 s_k_lo[T_CHUNK][16];
    __shared__ float4 s_k_hi[T_CHUNK][16];

    const uint32_t h = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (h >= Hv || s >= B) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t subwarp = tid >> 4;
    const uint32_t hlane   = tid & 15u;
    const uint32_t dv      = blockIdx.x * 8u + subwarp;
    const uint32_t k0      = hlane * 8u;

    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint64_t idx     = (uint64_t)s * lin_state_stride + ((uint64_t)h * 128u + dv) * 128u + k0;
    const uint64_t l2_pol  = l2_evict_first_policy();

    float st[8];
    if constexpr (STATE_BF16) {
        df2_unpack_bf16_x8(st, df2_load_state_evict_first_u4((const __nv_bfloat16*)state_all + idx, l2_pol));
    } else {
        const float* sp = (const float*)state_all + idx;
        const uint4 raw0 = df2_load_state_evict_first_u4(sp, l2_pol);
        const uint4 raw1 = df2_load_state_evict_first_u4(sp + 4u, l2_pol);
        st[0] = __uint_as_float(raw0.x); st[1] = __uint_as_float(raw0.y);
        st[2] = __uint_as_float(raw0.z); st[3] = __uint_as_float(raw0.w);
        st[4] = __uint_as_float(raw1.x); st[5] = __uint_as_float(raw1.y);
        st[6] = __uint_as_float(raw1.z); st[7] = __uint_as_float(raw1.w);
    }

    const bool write_k_cta = (blockIdx.x == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    #pragma unroll 1
    for (uint32_t d0 = 0u; d0 < W; d0 += T_CHUNK) {
        const uint32_t cn = min(T_CHUNK, W - d0);
        if (warp < cn) {
            const uint32_t d   = d0 + warp;
            const uint32_t row = d * B + s;
            const float4 qv = *(const float4*)(qkv + (uint64_t)row * C + kh * 128u + (lane << 2));
            const float4 kv = *(const float4*)(qkv + (uint64_t)row * C + (Hk + kh) * 128u + (lane << 2));
            if ((lane & 1u) == 0u) {
                s_q_lo[warp][lane >> 1] = qv;
                s_k_lo[warp][lane >> 1] = kv;
            } else {
                s_q_hi[warp][lane >> 1] = qv;
                s_k_hi[warp][lane >> 1] = kv;
            }
            if (write_k_cta) {
                *(float4*)(rec_k_layer + (((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * 128u + (lane << 2)) = kv;
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (uint32_t ld = 0u; ld < cn; ++ld) {
            const uint32_t d     = d0 + ld;
            const uint32_t row   = d * B + s;
            const float    decay = a[(uint64_t)row * Hv + h];
            const float    beta  = b[(uint64_t)row * Hv + h];
            if (blockIdx.x == 0u && tid == 0u) {
                rec_decay_layer[((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hv + h] = decay;
            }

            const float4 q0v = s_q_lo[ld][hlane];
            const float4 q1v = s_q_hi[ld][hlane];
            const float4 k0v = s_k_lo[ld][hlane];
            const float4 k1v = s_k_hi[ld][hlane];
            const float  v   = qkv[(uint64_t)row * C + 2u * Hk * 128u + h * 128u + dv];

            st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
            st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
            st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
            st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);

            float u_lo = fmaf(st[0], k0v.x, 0.0f);
            u_lo = fmaf(st[1], k0v.y, u_lo);
            u_lo = fmaf(st[2], k0v.z, u_lo);
            u_lo = fmaf(st[3], k0v.w, u_lo);
            float u_hi = fmaf(st[4], k1v.x, 0.0f);
            u_hi = fmaf(st[5], k1v.y, u_hi);
            u_hi = fmaf(st[6], k1v.z, u_hi);
            u_hi = fmaf(st[7], k1v.w, u_hi);

            const float delta = (v - df2_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

            st[0] = fmaf(k0v.x, delta, st[0]); st[1] = fmaf(k0v.y, delta, st[1]);
            st[2] = fmaf(k0v.z, delta, st[2]); st[3] = fmaf(k0v.w, delta, st[3]);
            st[4] = fmaf(k1v.x, delta, st[4]); st[5] = fmaf(k1v.y, delta, st[5]);
            st[6] = fmaf(k1v.z, delta, st[6]); st[7] = fmaf(k1v.w, delta, st[7]);

            float o_lo = fmaf(st[0], q0v.x, 0.0f);
            o_lo = fmaf(st[1], q0v.y, o_lo);
            o_lo = fmaf(st[2], q0v.z, o_lo);
            o_lo = fmaf(st[3], q0v.w, o_lo);
            float o_hi = fmaf(st[4], q1v.x, 0.0f);
            o_hi = fmaf(st[5], q1v.y, o_hi);
            o_hi = fmaf(st[6], q1v.z, o_hi);
            o_hi = fmaf(st[7], q1v.w, o_hi);

            const float o = df2_halfwarp_sum_bitexact(o_lo, o_hi);
            if (hlane == 0u) {
                out[((uint64_t)row * Hv + h) * 128u + dv] = o;
                rec_delta_layer[(((uint64_t)s * DFLASH2_MAX_BATCH_W + d) * Hv + h) * 128u + dv] = delta;
            }
            if constexpr (STATE_BF16) {
                df2_round_bf16_x8(st);
            }
        }
        __syncthreads();
    }
}

/* Sprint 33C: Dedicated D=128 16-lane half-warp (npt=8) Batched GDN Commit Recovery with
 * 128-bit L2::evict_first state RMW + 4-warp T_CHUNK=4 SMEM rec_k broadcast (4x fewer barriers)! */
template <bool STATE_BF16>
__global__ void __launch_bounds__(128, 8)
batch_df_gdn_commit_recovery_d128_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, B_stride, W_max, Hv, 128] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, B_stride, W_max, Hk, 128] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, B_stride, W_max, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t B, uint32_t B_stride, uint32_t Hk, uint32_t Hv, uint64_t lin_state_stride)
{
    constexpr uint32_t T_CHUNK = 4u;
    __shared__ float4 s_k_lo[T_CHUNK][16];
    __shared__ float4 s_k_hi[T_CHUNK][16];

    const uint32_t g = blockIdx.y / Hv;
    const uint32_t h = blockIdx.y % Hv;
    const uint32_t s = blockIdx.z;
    if (s >= B) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t subwarp  = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t dv       = blockIdx.x * 8u + subwarp;
    const uint32_t k0       = hlane * 8u;

    const uint32_t v_per_k  = Hv / Hk;
    const uint32_t kh       = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[s] + 1u;

    void* state_all         = state_ptrs[g];
    const uint64_t idx      = (uint64_t)s * lin_state_stride + ((uint64_t)h * 128u + dv) * 128u + k0;
    const uint64_t l2_pol   = l2_evict_first_policy();

    float st[8];
    if constexpr (STATE_BF16) {
        df2_unpack_bf16_x8(st, df2_load_state_evict_first_u4((const __nv_bfloat16*)state_all + idx, l2_pol));
    } else {
        const float* sp = (const float*)state_all + idx;
        const uint4 raw0 = df2_load_state_evict_first_u4(sp, l2_pol);
        const uint4 raw1 = df2_load_state_evict_first_u4(sp + 4u, l2_pol);
        st[0] = __uint_as_float(raw0.x); st[1] = __uint_as_float(raw0.y);
        st[2] = __uint_as_float(raw0.z); st[3] = __uint_as_float(raw0.w);
        st[4] = __uint_as_float(raw1.x); st[5] = __uint_as_float(raw1.y);
        st[6] = __uint_as_float(raw1.z); st[7] = __uint_as_float(raw1.w);
    }

    const uint64_t gs       = (uint64_t)g * B_stride + s;
    const uint64_t dec_base = gs * DFLASH2_MAX_BATCH_W * Hv;
    const uint64_t del_base = gs * DFLASH2_MAX_BATCH_W * Hv * 128u;
    const uint64_t k_base   = gs * DFLASH2_MAX_BATCH_W * Hk * 128u;

    #pragma unroll 1
    for (uint32_t d0 = 0u; d0 < n_commit; d0 += T_CHUNK) {
        const uint32_t cn = min(T_CHUNK, n_commit - d0);
        if (warp < cn) {
            const uint32_t d = d0 + warp;
            const float4 kv = *(const float4*)(rec_k + k_base + ((uint64_t)d * Hk + kh) * 128u + (lane << 2));
            if ((lane & 1u) == 0u) s_k_lo[warp][lane >> 1] = kv;
            else                   s_k_hi[warp][lane >> 1] = kv;
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t ld = 0u; ld < cn; ++ld) {
            const uint32_t d     = d0 + ld;
            const float    decay = rec_decay[dec_base + (uint64_t)d * Hv + h];
            const float    delta = rec_delta[del_base + ((uint64_t)d * Hv + h) * 128u + dv];
            const float4   k0v   = s_k_lo[ld][hlane];
            const float4   k1v   = s_k_hi[ld][hlane];
            st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
            st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
            st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
            st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
            st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
            st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
            st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
            st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
            if constexpr (STATE_BF16) {
                df2_round_bf16_x8(st);
            }
        }
        __syncthreads();
    }

    if constexpr (STATE_BF16) {
        df2_store_state_evict_first_u4((__nv_bfloat16*)state_all + idx, df2_pack_bf16_x8(st), l2_pol);
    } else {
        float* sp = (float*)state_all + idx;
        __stcs((float4*)sp,        make_float4(st[0], st[1], st[2], st[3]));
        __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
    }
}

/* ============================================================================
 * Sprint 34A: Batched Per-Session Ping-Pong Double-Buffered Lazy GDN Commit
 * (B=1..4, zero PDL, 100% bit-exact BF16/FP32 parity, eliminates -1.26 ms/rd
 *  batch_df_gdn_commit_recovery at B=4 and -0.62 ms/rd at B=2!)
 * ============================================================================ */

template <bool STATE_BF16, uint32_t W_CAP>
__global__ void __launch_bounds__(128)
batch_df_gdn_scan_verify_d128_lazy_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [2, B_stride, DFLASH2_MAX_BATCH_W, Hv, 128] */
    float* __restrict__ rec_k_layer,     /* [2, B_stride, DFLASH2_MAX_BATCH_W, Hk, 128] */
    float* __restrict__ rec_decay_layer, /* [2, B_stride, DFLASH2_MAX_BATCH_W, Hv] */
    const DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    const uint32_t* __restrict__ slot_ids,
    uint32_t B, uint32_t B_stride, uint32_t W, uint32_t Hk, uint32_t Hv,
    bool vhead_tiled, uint64_t lin_state_stride)
{
    constexpr uint32_t DV_PER_CTA = 16u;
    constexpr uint32_t PEND_SMEM  = 8u;
    __shared__ float4 s_q_lo[W_CAP][16];
    __shared__ float4 s_q_hi[W_CAP][16];
    __shared__ float4 s_k_lo[W_CAP][16];
    __shared__ float4 s_k_hi[W_CAP][16];
    __shared__ float4 s_pk_lo[PEND_SMEM][16];
    __shared__ float4 s_pk_hi[PEND_SMEM][16];
    __shared__ float  s_v[W_CAP][DV_PER_CTA];
    __shared__ float  s_out[W_CAP][DV_PER_CTA];
    __shared__ float  s_del[W_CAP][DV_PER_CTA];
    __shared__ float  s_pdel[PEND_SMEM][DV_PER_CTA];
    __shared__ float  s_decay[W_CAP];
    __shared__ float  s_beta[W_CAP];
    __shared__ float  s_pdec[PEND_SMEM];

    const uint32_t h = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (h >= Hv || s >= B) return;

    const uint32_t dv_base = blockIdx.x * DV_PER_CTA;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t subwarp = tid >> 4;
    const uint32_t hlane   = tid & 15u;
    const uint32_t k0      = hlane * 8u;

    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint32_t slot    = (slot_ids != nullptr) ? slot_ids[s] : s;
    const uint64_t row0_idx = (uint64_t)slot * lin_state_stride + ((uint64_t)h * 128u + dv_base + subwarp) * 128u + k0;
    const uint64_t l2_pol  = l2_evict_first_policy();

    /* Prefetch c=0 BF16 state BEFORE filling SMEM so DRAM read latency hides behind SMEM setup! */
    uint4 cur_raw = make_uint4(0u, 0u, 0u, 0u);
    if constexpr (STATE_BF16) {
        cur_raw = df2_load_state_evict_first_u4((const __nv_bfloat16*)state_all + row0_idx, l2_pol);
    }

    const uint32_t n_pend      = (lazy_gdn != nullptr) ? min(lazy_gdn->pending[s], DFLASH2_MAX_BATCH_W) : 0u;
    const uint32_t n_pend_smem = min(n_pend, PEND_SMEM);
    const uint32_t rd_bank     = (lazy_gdn != nullptr) ? (lazy_gdn->bank[s] & 1u) : 0u;
    const uint32_t wr_bank     = (lazy_gdn != nullptr) ? (rd_bank ^ 1u) : 0u;

    const uint64_t rd_bs       = (uint64_t)rd_bank * B_stride + s;
    const uint64_t wr_bs       = (uint64_t)wr_bank * B_stride + s;
    const uint64_t rd_dec_base = rd_bs * DFLASH2_MAX_BATCH_W * Hv;
    const uint64_t rd_del_base = rd_bs * DFLASH2_MAX_BATCH_W * Hv * 128u;
    const uint64_t rd_k_base   = rd_bs * DFLASH2_MAX_BATCH_W * Hk * 128u;
    const uint64_t wr_dec_base = wr_bs * DFLASH2_MAX_BATCH_W * Hv;
    const uint64_t wr_del_base = wr_bs * DFLASH2_MAX_BATCH_W * Hv * 128u;
    const uint64_t wr_k_base   = wr_bs * DFLASH2_MAX_BATCH_W * Hk * 128u;

    const bool write_k_cta = (blockIdx.x == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    #pragma unroll 1
    for (uint32_t d = warp; d < W; d += 4u) {
        const uint32_t row = d * B + s;
        const float4 qv = *(const float4*)(qkv + (uint64_t)row * C + kh * 128u + (lane << 2));
        const float4 kv = *(const float4*)(qkv + (uint64_t)row * C + (Hk + kh) * 128u + (lane << 2));
        if ((lane & 1u) == 0u) {
            s_q_lo[d][lane >> 1] = qv;
            s_k_lo[d][lane >> 1] = kv;
        } else {
            s_q_hi[d][lane >> 1] = qv;
            s_k_hi[d][lane >> 1] = kv;
        }
        if (write_k_cta) {
            *(float4*)(rec_k_layer + wr_k_base + ((uint64_t)d * Hk + kh) * 128u + (lane << 2)) = kv;
        }
        if (lane == 0u) {
            const float dec = a[(uint64_t)row * Hv + h];
            s_decay[d] = dec;
            s_beta[d]  = b[(uint64_t)row * Hv + h];
            if (blockIdx.x == 0u) {
                rec_decay_layer[wr_dec_base + (uint64_t)d * Hv + h] = dec;
            }
        }
        if (lane < DV_PER_CTA) {
            s_v[d][lane] = qkv[(uint64_t)row * C + 2u * Hk * 128u + h * 128u + dv_base + lane];
        }
    }
    if (n_pend_smem > 0u) {
        #pragma unroll 1
        for (uint32_t d = warp; d < n_pend_smem; d += 4u) {
            const float4 pkv = *(const float4*)(rec_k_layer + rd_k_base + ((uint64_t)d * Hk + kh) * 128u + (lane << 2));
            if ((lane & 1u) == 0u) s_pk_lo[d][lane >> 1] = pkv;
            else                   s_pk_hi[d][lane >> 1] = pkv;
            if (lane == 0u) {
                s_pdec[d] = rec_decay_layer[rd_dec_base + (uint64_t)d * Hv + h];
            }
            if (lane < DV_PER_CTA) {
                s_pdel[d][lane] = rec_delta_layer[rd_del_base + ((uint64_t)d * Hv + h) * 128u + dv_base + lane];
            }
        }
    }
    __syncthreads();

    /* Software-pipelined DV_PER_CTA=16 loop (c=0, 8): ZERO barriers inside! */
    #pragma unroll 1
    for (uint32_t c = 0u; c < DV_PER_CTA; c += 8u) {
        const uint32_t dv_local = c + subwarp;
        const uint64_t idx      = row0_idx + (uint64_t)c * 128u;
        float st[8];
        if constexpr (STATE_BF16) {
            uint4 next_raw = make_uint4(0u, 0u, 0u, 0u);
            if (c + 8u < DV_PER_CTA) {
                next_raw = df2_load_state_evict_first_u4((const __nv_bfloat16*)state_all + row0_idx + (uint64_t)(c + 8u) * 128u, l2_pol);
            }
            df2_unpack_bf16_x8(st, cur_raw);
            cur_raw = next_raw;
        } else {
            const float* sp = (const float*)state_all + idx;
            const uint4 raw0 = df2_load_state_evict_first_u4(sp, l2_pol);
            const uint4 raw1 = df2_load_state_evict_first_u4(sp + 4u, l2_pol);
            st[0] = __uint_as_float(raw0.x); st[1] = __uint_as_float(raw0.y);
            st[2] = __uint_as_float(raw0.z); st[3] = __uint_as_float(raw0.w);
            st[4] = __uint_as_float(raw1.x); st[5] = __uint_as_float(raw1.y);
            st[6] = __uint_as_float(raw1.z); st[7] = __uint_as_float(raw1.w);
        }

        /* Phase 1: Fold previous round's pending commit in FP32 registers and store ONCE! */
        if (n_pend > 0u) {
            #pragma unroll 1
            for (uint32_t d = 0u; d < n_pend_smem; ++d) {
                const float  decay = s_pdec[d];
                const float  delta = s_pdel[d][dv_local];
                const float4 k0v   = s_pk_lo[d][hlane];
                const float4 k1v   = s_pk_hi[d][hlane];
                st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
                st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
                st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
                st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
                st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
                st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
                st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
                st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
                if constexpr (STATE_BF16) {
                    df2_round_bf16_x8(st);
                }
            }
            if (n_pend > PEND_SMEM) {
                const uint32_t dv_g = dv_base + dv_local;
                #pragma unroll 1
                for (uint32_t d = PEND_SMEM; d < n_pend; ++d) {
                    const float  decay = __ldg(rec_decay_layer + rd_dec_base + (uint64_t)d * Hv + h);
                    const float  delta = __ldg(rec_delta_layer + rd_del_base + ((uint64_t)d * Hv + h) * 128u + dv_g);
                    const float* kp    = rec_k_layer + rd_k_base + ((uint64_t)d * Hk + kh) * 128u + k0;
                    const float4 k0v   = __ldg(reinterpret_cast<const float4*>(kp));
                    const float4 k1v   = __ldg(reinterpret_cast<const float4*>(kp + 4u));
                    st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
                    st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
                    st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
                    st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
                    st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
                    st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
                    st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
                    st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
                    if constexpr (STATE_BF16) {
                        df2_round_bf16_x8(st);
                    }
                }
            }
            if constexpr (STATE_BF16) {
                df2_store_state_evict_first_u4((__nv_bfloat16*)state_all + idx, df2_pack_bf16_x8(st), l2_pol);
            } else {
                float* sp = (float*)state_all + idx;
                __stcs((float4*)sp,        make_float4(st[0], st[1], st[2], st[3]));
                __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
            }
        }

        /* Phase 2: Speculative scan of W steps purely in registers + SMEM */
        #pragma unroll 1
        for (uint32_t d = 0u; d < W; ++d) {
            const float  decay = s_decay[d];
            const float  beta  = s_beta[d];
            const float  v     = s_v[d][dv_local];
            const float4 q0v   = s_q_lo[d][hlane];
            const float4 q1v   = s_q_hi[d][hlane];
            const float4 k0v   = s_k_lo[d][hlane];
            const float4 k1v   = s_k_hi[d][hlane];

            st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
            st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
            st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
            st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);

            const float u_lo = fmaf(st[3], k0v.w, fmaf(st[2], k0v.z, fmaf(st[1], k0v.y, fmaf(st[0], k0v.x, 0.0f))));
            const float u_hi = fmaf(st[7], k1v.w, fmaf(st[6], k1v.z, fmaf(st[5], k1v.y, fmaf(st[4], k1v.x, 0.0f))));
            const float delta = (v - df2_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

            st[0] = fmaf(k0v.x, delta, st[0]); st[1] = fmaf(k0v.y, delta, st[1]);
            st[2] = fmaf(k0v.z, delta, st[2]); st[3] = fmaf(k0v.w, delta, st[3]);
            st[4] = fmaf(k1v.x, delta, st[4]); st[5] = fmaf(k1v.y, delta, st[5]);
            st[6] = fmaf(k1v.z, delta, st[6]); st[7] = fmaf(k1v.w, delta, st[7]);

            const float o_lo = fmaf(st[3], q0v.w, fmaf(st[2], q0v.z, fmaf(st[1], q0v.y, fmaf(st[0], q0v.x, 0.0f))));
            const float o_hi = fmaf(st[7], q1v.w, fmaf(st[6], q1v.z, fmaf(st[5], q1v.y, fmaf(st[4], q1v.x, 0.0f))));
            const float o    = df2_halfwarp_sum_bitexact(o_lo, o_hi);
            if (hlane == 0u) {
                s_out[d][dv_local] = o;
                s_del[d][dv_local] = delta;
            }
            if constexpr (STATE_BF16) {
                if (d + 1u < W) df2_round_bf16_x8(st);
            }
        }
    }

    __syncthreads();
    /* 100% coalesced 32-lane stores: lanes 0..15 write out, lanes 16..31 write rec_delta_layer! */
    #pragma unroll 1
    for (uint32_t d = warp; d < W; d += 4u) {
        const uint32_t c_lane = lane & 15u;
        if (lane < 16u) {
            const uint32_t row = d * B + s;
            out[((uint64_t)row * Hv + h) * 128u + dv_base + c_lane] = s_out[d][c_lane];
        } else {
            rec_delta_layer[wr_del_base + ((uint64_t)d * Hv + h) * 128u + dv_base + c_lane] = s_del[d][c_lane];
        }
    }
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
batch_df_gdn_scan_verify_lazy_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer,
    float* __restrict__ rec_k_layer,
    float* __restrict__ rec_decay_layer,
    const DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    const uint32_t* __restrict__ slot_ids,
    uint32_t B, uint32_t B_stride, uint32_t W, uint32_t Hk, uint32_t Hv,
    bool vhead_tiled, uint64_t lin_state_stride)
{
    const uint32_t h  = blockIdx.y;
    const uint32_t s  = blockIdx.z;
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (h >= Hv || s >= B || dv >= D) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k0      = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * D;
    const uint32_t slot    = (slot_ids != nullptr) ? slot_ids[s] : s;
    const uint64_t idx     = (uint64_t)slot * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;

    const uint32_t n_pend  = (lazy_gdn != nullptr) ? min(lazy_gdn->pending[s], DFLASH2_MAX_BATCH_W) : 0u;
    const uint32_t rd_bank = (lazy_gdn != nullptr) ? (lazy_gdn->bank[s] & 1u) : 0u;
    const uint32_t wr_bank = (lazy_gdn != nullptr) ? (rd_bank ^ 1u) : 0u;
    const uint64_t rd_bs   = (uint64_t)rd_bank * B_stride + s;
    const uint64_t wr_bs   = (uint64_t)wr_bank * B_stride + s;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state_all + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
    } else {
        const float* sp = (const float*)state_all + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) st[i] = sp[i];
    }

    if (n_pend > 0u) {
        for (uint32_t d = 0u; d < n_pend; ++d) {
            const float decay = rec_decay_layer[(rd_bs * DFLASH2_MAX_BATCH_W + d) * Hv + h];
            const float delta = rec_delta_layer[((rd_bs * DFLASH2_MAX_BATCH_W + d) * Hv + h) * D + dv];
            const float* kp   = rec_k_layer + ((rd_bs * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * D + k0;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
                if constexpr (STATE_BF16) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
            }
        }
        if constexpr (STATE_BF16) {
            __nv_bfloat16* sp = (__nv_bfloat16*)state_all + idx;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
        } else {
            float* sp = (float*)state_all + idx;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) sp[i] = st[i];
        }
    }

    const bool write_k = (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    for (uint32_t d = 0u; d < W; ++d) {
        const uint32_t row = d * B + s;
        const float* q = qkv + (uint64_t)row * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)row * Hv + h];
        const float beta  = b[(uint64_t)row * Hv + h];
        float qv[npt], kv[npt];
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            qv[i] = q[i];
            kv[i] = k[i];
            if (write_k) rec_k_layer[((wr_bs * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * D + k0 + i] = kv[i];
        }
        if (dv == 0u && lane == 0u) {
            rec_decay_layer[(wr_bs * DFLASH2_MAX_BATCH_W + d) * Hv + h] = decay;
        }
        const float v = qkv[(uint64_t)row * C + 2u * Hk * D + h * D + dv];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = __fmul_rn(st[i], decay);
            u = fmaf(st[i], kv[i], u);
        }
        const float delta = (v - warp_sum(u)) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = fmaf(kv[i], delta, st[i]);
            o = fmaf(st[i], qv[i], o);
        }
        o = warp_sum(o);
        if (lane == 0u) {
            out[((uint64_t)row * Hv + h) * D + dv] = o;
            rec_delta_layer[((wr_bs * DFLASH2_MAX_BATCH_W + d) * Hv + h) * D + dv] = delta;
        }
        if constexpr (STATE_BF16) {
            if (d + 1u < W) {
                #pragma unroll
                for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
            }
        }
    }
}

__global__ void __launch_bounds__(32)
batch_df_gdn_lazy_mark_pending_kernel(
    DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    const uint32_t* __restrict__ d_n_acc,
    const uint32_t* __restrict__ slot_ids,
    uint32_t B)
{
    const uint32_t s = threadIdx.x;
    if (s < B && s < DFLASH2_MAX_BATCH) {
        const uint32_t new_bank = (lazy_gdn->bank[s] & 1u) ^ 1u;
        uint32_t n_commit = d_n_acc[s] + 1u;
        if (n_commit > DFLASH2_MAX_BATCH_W) n_commit = DFLASH2_MAX_BATCH_W;
        lazy_gdn->bank[s]       = new_bank;
        lazy_gdn->pending[s]    = n_commit;
        lazy_gdn->owner_slot[s] = (slot_ids != nullptr) ? (int32_t)slot_ids[s] : (int32_t)s;
    }
    if (s == 0u) {
        lazy_gdn->active_mask = (B >= DFLASH2_MAX_BATCH) ? ((1u << DFLASH2_MAX_BATCH) - 1u) : ((1u << B) - 1u);
    }
}

__global__ void __launch_bounds__(32)
batch_df_gdn_lazy_clear_kernel(
    DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    uint32_t lane_mask,
    uint32_t reset_owner)
{
    const uint32_t s = threadIdx.x;
    if (s < DFLASH2_MAX_BATCH && ((lane_mask >> s) & 1u) != 0u) {
        lazy_gdn->pending[s] = 0u;
        if (reset_owner != 0u) {
            lazy_gdn->owner_slot[s] = -1;
        }
    }
}

template <bool STATE_BF16>
__global__ void __launch_bounds__(128, 8)
batch_df_gdn_lazy_materialize_d128_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, 2, B_stride, DFLASH2_MAX_BATCH_W, Hv, 128] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, 2, B_stride, DFLASH2_MAX_BATCH_W, Hk, 128] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, 2, B_stride, DFLASH2_MAX_BATCH_W, Hv] */
    const DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    uint32_t B_stride, uint32_t Hk, uint32_t Hv, uint64_t lin_state_stride, uint32_t lane_mask)
{
    constexpr uint32_t T_CHUNK = 4u;
    __shared__ float4 s_k_lo[T_CHUNK][16];
    __shared__ float4 s_k_hi[T_CHUNK][16];

    const uint32_t s = blockIdx.z;
    if (s >= B_stride || s >= DFLASH2_MAX_BATCH || ((lane_mask >> s) & 1u) == 0u) return;
    const uint32_t n_commit = min(lazy_gdn->pending[s], DFLASH2_MAX_BATCH_W);
    if (n_commit == 0u) return;

    const uint32_t g        = blockIdx.y / Hv;
    const uint32_t h        = blockIdx.y % Hv;
    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t subwarp  = tid >> 4;
    const uint32_t hlane    = tid & 15u;
    const uint32_t dv       = blockIdx.x * 8u + subwarp;
    const uint32_t k0       = hlane * 8u;

    const uint32_t v_per_k  = Hv / Hk;
    const uint32_t kh       = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t rd_bank  = lazy_gdn->bank[s] & 1u;
    const uint32_t slot     = (lazy_gdn->owner_slot[s] >= 0) ? (uint32_t)lazy_gdn->owner_slot[s] : s;

    void* state_all         = state_ptrs[g];
    const uint64_t idx      = (uint64_t)slot * lin_state_stride + ((uint64_t)h * 128u + dv) * 128u + k0;
    const uint64_t l2_pol   = l2_evict_first_policy();

    float st[8];
    if constexpr (STATE_BF16) {
        df2_unpack_bf16_x8(st, df2_load_state_evict_first_u4((const __nv_bfloat16*)state_all + idx, l2_pol));
    } else {
        const float* sp = (const float*)state_all + idx;
        const uint4 raw0 = df2_load_state_evict_first_u4(sp, l2_pol);
        const uint4 raw1 = df2_load_state_evict_first_u4(sp + 4u, l2_pol);
        st[0] = __uint_as_float(raw0.x); st[1] = __uint_as_float(raw0.y);
        st[2] = __uint_as_float(raw0.z); st[3] = __uint_as_float(raw0.w);
        st[4] = __uint_as_float(raw1.x); st[5] = __uint_as_float(raw1.y);
        st[6] = __uint_as_float(raw1.z); st[7] = __uint_as_float(raw1.w);
    }

    const uint64_t gbs      = ((uint64_t)g * 2ull + rd_bank) * B_stride + s;
    const uint64_t dec_base = gbs * DFLASH2_MAX_BATCH_W * Hv;
    const uint64_t del_base = gbs * DFLASH2_MAX_BATCH_W * Hv * 128u;
    const uint64_t k_base   = gbs * DFLASH2_MAX_BATCH_W * Hk * 128u;

    #pragma unroll 1
    for (uint32_t d0 = 0u; d0 < n_commit; d0 += T_CHUNK) {
        const uint32_t cn = min(T_CHUNK, n_commit - d0);
        if (warp < cn) {
            const uint32_t d = d0 + warp;
            const float4 kv = *(const float4*)(rec_k + k_base + ((uint64_t)d * Hk + kh) * 128u + (lane << 2));
            if ((lane & 1u) == 0u) s_k_lo[warp][lane >> 1] = kv;
            else                   s_k_hi[warp][lane >> 1] = kv;
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t ld = 0u; ld < cn; ++ld) {
            const uint32_t d     = d0 + ld;
            const float    decay = rec_decay[dec_base + (uint64_t)d * Hv + h];
            const float    delta = rec_delta[del_base + ((uint64_t)d * Hv + h) * 128u + dv];
            const float4   k0v   = s_k_lo[ld][hlane];
            const float4   k1v   = s_k_hi[ld][hlane];
            st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
            st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
            st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
            st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
            st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
            st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
            st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
            st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
            if constexpr (STATE_BF16) {
                df2_round_bf16_x8(st);
            }
        }
        __syncthreads();
    }

    if constexpr (STATE_BF16) {
        df2_store_state_evict_first_u4((__nv_bfloat16*)state_all + idx, df2_pack_bf16_x8(st), l2_pol);
    } else {
        float* sp = (float*)state_all + idx;
        __stcs((float4*)sp,        make_float4(st[0], st[1], st[2], st[3]));
        __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
    }
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
batch_df_gdn_lazy_materialize_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta,
    const float* __restrict__ rec_k,
    const float* __restrict__ rec_decay,
    const DFlash2BatchLazyGdnState* __restrict__ lazy_gdn,
    uint32_t B_stride, uint32_t Hk, uint32_t Hv, uint64_t lin_state_stride, uint32_t lane_mask)
{
    const uint32_t s = blockIdx.z;
    if (s >= B_stride || s >= DFLASH2_MAX_BATCH || ((lane_mask >> s) & 1u) == 0u) return;
    const uint32_t n_commit = min(lazy_gdn->pending[s], DFLASH2_MAX_BATCH_W);
    if (n_commit == 0u) return;

    const uint32_t g  = blockIdx.y / Hv;
    const uint32_t h  = blockIdx.y % Hv;
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k0      = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t rd_bank = lazy_gdn->bank[s] & 1u;
    const uint32_t slot    = (lazy_gdn->owner_slot[s] >= 0) ? (uint32_t)lazy_gdn->owner_slot[s] : s;
    const uint64_t idx     = (uint64_t)slot * lin_state_stride + ((uint64_t)h * D + dv) * D + k0;
    const uint64_t gbs     = ((uint64_t)g * 2ull + rd_bank) * B_stride + s;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state_ptrs[g] + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
    } else {
        const float* sp = (const float*)state_ptrs[g] + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) st[i] = sp[i];
    }

    for (uint32_t d = 0u; d < n_commit; ++d) {
        const float decay = rec_decay[(gbs * DFLASH2_MAX_BATCH_W + d) * Hv + h];
        const float delta = rec_delta[((gbs * DFLASH2_MAX_BATCH_W + d) * Hv + h) * D + dv];
        const float* kp   = rec_k + ((gbs * DFLASH2_MAX_BATCH_W + d) * Hk + kh) * D + k0;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) {
            st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
            if constexpr (STATE_BF16) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }
    }

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = (__nv_bfloat16*)state_ptrs[g] + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
    } else {
        float* sp = (float*)state_ptrs[g] + idx;
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) sp[i] = st[i];
    }
}

struct BatchDfCommitArgs {
    float* const*  gdn_hist_ptrs;
    const float*   gdn_saved_raw;
    float*         ple_hist_all;
    const float*   ple_saved_normed;
    int32_t*       ple_prev_all;
    const int32_t* d_vtoks;
    const uint32_t* d_n_acc;
    uint64_t       lin_hist_stride;
    uint64_t       ple_hist_stride;
    uint64_t       ple_prev_stride;
    uint32_t       num_gdn_layers;
    uint32_t       conv_dim;
    uint32_t       lin_hist_frames;
    uint32_t       hc_dim;
    uint32_t       ple_hist_frames;
    uint32_t       ple_ngram_size;
    uint32_t       B;
    uint32_t       B_stride;
};

__global__ void __launch_bounds__(256)
batch_df_commit_conv_ple_kernel(BatchDfCommitArgs a)
{
    const uint32_t s = blockIdx.y;
    if (s >= a.B) return;
    const uint32_t n_commit = a.d_n_acc[s] + 1u;
    const uint32_t tid      = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride   = gridDim.x * blockDim.x;

    const uint32_t total_gdn_c = a.num_gdn_layers * a.conv_dim;
    for (uint32_t i = tid; i < total_gdn_c; i += stride) {
        const uint32_t g = i / a.conv_dim;
        const uint32_t c = i % a.conv_dim;
        float* hist      = a.gdn_hist_ptrs[g] + (uint64_t)s * a.lin_hist_stride;
        const float* raw = a.gdn_saved_raw + ((uint64_t)g * a.B_stride + s) * DFLASH2_MAX_BATCH_W * a.conv_dim;
        for (uint32_t j = 0; j < a.lin_hist_frames; ++j) {
            const uint32_t back = (a.lin_hist_frames - 1u) - j;
            hist[(uint64_t)j * a.conv_dim + c] =
                (back < n_commit) ? raw[(uint64_t)(n_commit - 1u - back) * a.conv_dim + c]
                                  : hist[(uint64_t)(j + n_commit) * a.conv_dim + c];
        }
    }

    if (a.ple_hist_all && a.ple_saved_normed && a.ple_hist_frames > 0u) {
        float* ple_hist       = a.ple_hist_all + (uint64_t)s * a.ple_hist_stride;
        const float* ple_save = a.ple_saved_normed + (uint64_t)s * DFLASH2_MAX_BATCH_W * a.hc_dim;
        for (uint32_t c = tid; c < a.hc_dim; c += stride) {
            for (uint32_t j = 0; j < a.ple_hist_frames; ++j) {
                const uint32_t back = (a.ple_hist_frames - 1u) - j;
                ple_hist[(uint64_t)j * a.hc_dim + c] =
                    (back < n_commit) ? ple_save[(uint64_t)(n_commit - 1u - back) * a.hc_dim + c]
                                      : ple_hist[(uint64_t)(j + n_commit) * a.hc_dim + c];
            }
        }
    }

    __shared__ int32_t s_tmp[8];
    if (tid == 0u && a.ple_prev_all && a.d_vtoks && a.ple_ngram_size > 0u) {
        int32_t* ple_prev = a.ple_prev_all + (uint64_t)s * a.ple_prev_stride;
        for (uint32_t i = 0; i < a.ple_ngram_size; ++i) {
            s_tmp[i] = (i < n_commit) ? a.d_vtoks[(n_commit - 1u - i) * a.B + s] : ple_prev[i - n_commit];
        }
        for (uint32_t i = 0; i < a.ple_ngram_size; ++i) ple_prev[i] = s_tmp[i];
    }
}

/* ============================================================================
 * Lossless Multi-Branch / Forked Tree Verify, QSA & Commit Kernels (T <= 16)
 * ============================================================================ */

static __device__ __forceinline__ uint8_t df2_f32x2_to_e2m1x2_rn(float lo, float hi) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest);
}

static __device__ __forceinline__ void df2_tree_write_kv_nvfp4_warp(
    void* __restrict__ kc, void* __restrict__ vc,
    float* __restrict__ k_scale, float* __restrict__ v_scale,
    uint8_t* __restrict__ k_bscale, uint8_t* __restrict__ v_bscale,
    const float* __restrict__ k_row, const float* __restrict__ v_src,
    uint64_t head_slot, uint32_t D, uint32_t lane)
{
    float mx_k = 0.0f, mx_v = 0.0f;
    for (uint32_t i = lane; i < D; i += 32u) {
        mx_k = fmaxf(mx_k, fabsf(k_row[i]));
        mx_v = fmaxf(mx_v, fabsf(v_src[i]));
    }
    const float gk = fmaxf(warp_max(mx_k) * (1.0f / (6.0f * 448.0f)), 1e-30f);
    const float gv = fmaxf(warp_max(mx_v) * (1.0f / (6.0f * 448.0f)), 1e-30f);
    const float inv_6gk = 1.0f / (6.0f * gk);
    const float inv_6gv = 1.0f / (6.0f * gv);
    if (lane == 0u) {
        k_scale[head_slot] = gk;
        v_scale[head_slot] = gv;
    }
    const uint32_t n_blks = D >> 4;
    uint8_t* kc4 = (uint8_t*)kc + head_slot * (uint64_t)(D >> 1);
    uint8_t* vc4 = (uint8_t*)vc + head_slot * (uint64_t)(D >> 1);
    uint8_t* kbs = k_bscale + head_slot * (uint64_t)n_blks;
    uint8_t* vbs = v_bscale + head_slot * (uint64_t)n_blks;
    const uint32_t half = lane >> 4;
    const uint32_t sub  = lane & 15u;

    for (uint32_t b0 = 0u; b0 < n_blks; b0 += 2u) {
        const uint32_t blk = b0 + half;
        const bool valid = (blk < n_blks);
        const uint32_t elem = (blk << 4) + sub;
        const float kv = valid ? k_row[elem] : 0.0f;
        const float vv = valid ? v_src[elem] : 0.0f;
        float bkm = fabsf(kv), bvm = fabsf(vv);
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            bkm = fmaxf(bkm, __shfl_xor_sync(0xffffffffu, bkm, off));
            bvm = fmaxf(bvm, __shfl_xor_sync(0xffffffffu, bvm, off));
        }
        const uint8_t sbk_u8 = dev_float_to_ue4m3_rn(bkm * inv_6gk);
        const uint8_t sbv_u8 = dev_float_to_ue4m3_rn(bvm * inv_6gv);
        const float sbk_f = e4m3_to_f32(sbk_u8);
        const float sbv_f = e4m3_to_f32(sbv_u8);
        const float inv_k = (sbk_f > 0.0f) ? (1.0f / (gk * sbk_f)) : 0.0f;
        const float inv_v = (sbv_f > 0.0f) ? (1.0f / (gv * sbv_f)) : 0.0f;
        if (valid && sub == 0u) {
            kbs[blk] = sbk_u8;
            vbs[blk] = sbv_u8;
        }
        const float kq = kv * inv_k;
        const float vq = vv * inv_v;
        const float kq_hi = __shfl_xor_sync(0xffffffffu, kq, 1);
        const float vq_hi = __shfl_xor_sync(0xffffffffu, vq, 1);
        if (valid && (sub & 1u) == 0u) {
            kc4[elem >> 1] = df2_f32x2_to_e2m1x2_rn(kq, kq_hi);
            vc4[elem >> 1] = df2_f32x2_to_e2m1x2_rn(vq, vq_hi);
        }
    }
}

/* Shared GPU-side optimal tree selection & topological layout (used by BOTH sparse 17-branch SWITCH graph and eager mode!) */
static __device__ uint32_t dflash2_tree_select_prep_common(
    DFlash2TreeVerifyState* __restrict__ tvst,
    const DFlash2DeviceParams* __restrict__ params,
    const DFlash2TreeSwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl,
    BatchDecodeControl* __restrict__ bctrl,
    float draft_delta_ms,
    uint32_t cost_model,
    bool use_sparse_switch,
    uint32_t single_damp,
    float step2_damp_override,
    uint32_t cal8_active,
    uint32_t cal_sqrt_active = 0u,
    uint32_t df2_tree_cap = DFLASH2_MAX_TREE)
{
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t t_min = max(1u, min(sw_in->tree_T_min, DFLASH2_MAX_TREE));
    const uint32_t t_max = max(t_min, min(sw_in->tree_T_max, DFLASH2_MAX_TREE));

    auto pad_sparse_tail = [&](uint32_t row) {
        if (!use_sparse_switch) return;
        const uint32_t br   = dflash2_tree_T_to_switch_branch(row);
        const uint32_t T_br = dflash2_tree_switch_branch_to_T(br);
        const uint32_t r = row + lane;
        if (r < T_br) {
            tvst->vtoks[r]            = sw_in->anchor_token;
            tvst->parent[r]           = -1;
            tvst->depth[r]            = 0u;
            tvst->anc_row[r][0]       = (uint8_t)r;
            tvst->gdn_save_slot[r]    = 255u;
            tvst->gdn_restore_slot[r] = -1;
            bctrl->token_ids[r]       = sw_in->anchor_token;
            bctrl->pos[r]             = sw_in->pos0;
            bctrl->slot_ids[r]        = 0u;
            bctrl->rope_delta[r]      = sw_in->rope_delta;
        }
    };

    /* Extended SuffixIndex linear burst mode (kd <= 31 inside sparse 17-branch SWITCH graph!) */
    if (sw_in->suffix_kd > 0u) {
        const uint32_t skd = min(sw_in->suffix_kd, min(DFLASH2_MAX_TREE - 1u, t_max - 1u));
        const uint32_t row = skd + 1u;
        if (lane < row) {
            const int32_t tok = (lane == 0u) ? sw_in->anchor_token : sw_in->suffix_toks[lane - 1u];
            tvst->vtoks[lane]            = tok;
            tvst->parent[lane]           = (lane == 0u) ? (int8_t)-1 : (int8_t)(lane - 1u);
            tvst->depth[lane]            = (uint8_t)lane;
            for (uint32_t d = 0u; d <= lane; ++d) {
                tvst->anc_row[lane][d] = (uint8_t)d;
            }
            tvst->gdn_save_slot[lane]    = 255u;
            tvst->gdn_restore_slot[lane] = -1;
            bctrl->token_ids[lane]       = tok;
            bctrl->pos[lane]             = sw_in->pos0 + lane;
            bctrl->slot_ids[lane]        = 0u;
            bctrl->rope_delta[lane]      = sw_in->rope_delta;
        }
        if (lane == 0u) {
            tvst->pos0            = sw_in->pos0;
            tvst->T_tot           = row;
            tvst->n_acc           = 0u;
            tvst->bonus_tok       = 0;
            tvst->pred_exp_acc    = 0.0f;
            tvst->rope_delta      = sw_in->rope_delta;
            tvst->ignore_eos      = sw_in->ignore_eos;
            tvst->tree_T_max_cap  = t_max;
            tvst->is_linear_chain = 1u;
            tvst->spec_stop_tok   = sw_in->spec_stop_tok;
            ctrl->token_id        = sw_in->anchor_token;
            ctrl->pos             = sw_in->pos0;
            ctrl->rope_delta      = sw_in->rope_delta;
        }
        pad_sparse_tail(row);
        __syncwarp();
        return row;
    }

    __shared__ float   cal_pow[DFLASH2_MAX_TREE];
    __shared__ uint8_t filt[DFLASH2_MAX_TREE_CANDS];
    __shared__ float   filt_p[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint8_t chosen[DFLASH2_MAX_TREE_CANDS];
    __shared__ int8_t  cid_to_row[DFLASH2_MAX_TREE_CANDS];
    __shared__ uint32_t s_row_out;

    for (uint32_t i = lane; i < DFLASH2_MAX_TREE_CANDS; i += 32u) {
        chosen[i]     = 0u;
        cid_to_row[i] = -1;
    }
    __syncwarp();

    if (lane == 0u) {
        const uint32_t kd_max = min(sw_in->kd_max, DFLASH2_MAX_TREE - 1u);
        const bool gdn_bf16   = (sw_in->gdn_state_bf16 != 0u);
        float pcal            = (sw_in->prob_cal > 0.25f) ? fminf(1.00f, sw_in->prob_cal) : 1.0f;
        if (cal8_active != 0u) {
            const float sp0 = fminf(fmaxf(params->slot0_prob, 0.0f), 1.0f);
            const uint32_t b8 = min(DFLASH2_CAL8_BINS - 1u, (uint32_t)(sp0 * (float)DFLASH2_CAL8_BINS));
            pcal = fminf(1.00f, fmaxf(0.55f, kDf2Cal8MultDev[b8]));
        }

        cal_pow[0] = 1.0f;
        bool need_resort = (pcal < 0.999f);
        if (single_damp != 0u) {
            if (params->chain_triggered == 0u) {
                const float step_d = (cal_sqrt_active != 0u)
                    ? fminf(0.965f, sqrtf(pcal))
                    : fminf(0.95f, pcal);
                for (uint32_t d = 1u; d < DFLASH2_MAX_TREE; ++d) {
                    cal_pow[d] = cal_pow[d - 1u] * step_d;
                }
                need_resort = true;
            } else {
                float step_d = (step2_damp_override > 0.0f)
                    ? step2_damp_override
                    : ((params->step1_raw_chain_prob >= 0.75f || params->step2_raw_chain_prob >= 0.65f) ? 0.99f : 0.975f);
                if (cal_sqrt_active != 0u) {
                    const float p_tok = sqrtf(pcal);
                    step_d = fminf(step_d, 0.50f + 0.50f * p_tok);
                    cal_pow[1] = p_tok * step_d;
                } else {
                    if (pcal < 0.88f) {
                        step_d = fminf(step_d, 0.50f + 0.50f * pcal);
                    }
                    cal_pow[1] = pcal * step_d;
                }
                for (uint32_t d = 2u; d < DFLASH2_MAX_TREE; ++d) {
                    cal_pow[d] = cal_pow[d - 1u] * step_d;
                }
                need_resort = true;
            }
        } else {
            for (uint32_t d = 1u; d < DFLASH2_MAX_TREE; ++d) {
                cal_pow[d] = cal_pow[d - 1u] * pcal;
            }
        }

        uint32_t n_filt = 0u;
        for (uint32_t i = 0u; i < DFLASH2_MAX_TREE_CANDS; ++i) {
            const uint8_t cid = params->tree_order[i];
            if (cid < DFLASH2_MAX_TREE_CANDS &&
                params->tree_cand_tok[cid] >= 0 &&
                params->tree_cand_prob[cid] > 0.0f &&
                params->tree_cand_dep[cid] <= kd_max) {
                const uint32_t dep = min((uint32_t)params->tree_cand_dep[cid], DFLASH2_MAX_TREE - 1u);
                filt[n_filt]   = cid;
                filt_p[n_filt] = params->tree_cand_prob[cid] * cal_pow[dep];
                ++n_filt;
            }
        }
        if (need_resort) {
            for (uint32_t i = 1u; i < n_filt; ++i) {
                const uint8_t key = filt[i];
                const float   kp  = filt_p[i];
                int j = (int)i - 1;
                while (j >= 0 && (kp > filt_p[j] || (kp == filt_p[j] && key < filt[j]))) {
                    filt[j + 1]   = filt[j];
                    filt_p[j + 1] = filt_p[j];
                    --j;
                }
                filt[j + 1]   = key;
                filt_p[j + 1] = kp;
            }
        }

        const uint32_t eff_t_max = max(t_min, min(t_max, df2_tree_cap));
        const uint32_t k_lo = (t_min > 1u) ? (t_min - 1u) : 0u;
        const uint32_t k_hi = min(n_filt, eff_t_max - 1u);
        const float c0 = df2_tree_cost_ms(0u, draft_delta_ms, gdn_bf16, cost_model);

        float raw_sum = 0.0f;
        float cal_sum = 0.0f;
        float best_raw_sum = 0.0f;
        float best_rate = (k_lo == 0u) ? (1.0f / c0) : -1.0f;
        uint32_t best_k = (k_lo == 0u) ? 0u : min(max(1u, k_lo), k_hi);
        if (k_hi == 0u) best_k = 0u;

        for (uint32_t k = 1u; k <= k_hi; ++k) {
            raw_sum += params->tree_cand_prob[filt[k - 1u]];
            cal_sum += filt_p[k - 1u];
            const float exp_toks = 1.0f + cal_sum;
            if (k >= k_lo) {
                const uint32_t k_cost = use_sparse_switch
                    ? (dflash2_tree_switch_branch_to_T(dflash2_tree_T_to_switch_branch(k + 1u)) - 1u)
                    : k;
                const float rate = exp_toks / df2_tree_cost_ms(k_cost, draft_delta_ms, gdn_bf16, cost_model);
                if (rate > best_rate) {
                    best_rate    = rate;
                    best_k       = k;
                    best_raw_sum = raw_sum;
                }
            }
        }

        for (uint32_t k = 0u; k < best_k; ++k) chosen[filt[k]] = 1u;
        for (uint32_t cid = 0u; cid < DFLASH2_MAX_TREE_CANDS; ++cid) {
            if (chosen[cid]) {
                int8_t p = params->tree_cand_par[cid];
                while (p >= 0) {
                    chosen[(uint32_t)p] = 1u;
                    p = params->tree_cand_par[(uint32_t)p];
                }
            }
        }

        tvst->vtoks[0]            = sw_in->anchor_token;
        tvst->parent[0]           = -1;
        tvst->depth[0]            = 0u;
        tvst->anc_row[0][0]       = 0u;
        tvst->gdn_save_slot[0]    = 0u;
        tvst->gdn_restore_slot[0] = -1;

        uint32_t row = 1u;
        bool is_linear = true;
        for (uint32_t cid = 0u; cid < DFLASH2_MAX_TREE_CANDS && row < t_max; ++cid) {
            if (!chosen[cid]) continue;
            const int8_t par_cid = params->tree_cand_par[cid];
            const int8_t par_row = (par_cid < 0) ? (int8_t)0 : cid_to_row[(uint32_t)par_cid];
            if (par_row < 0) continue;

            cid_to_row[cid] = (int8_t)row;
            tvst->vtoks[row]  = params->tree_cand_tok[cid];
            tvst->parent[row] = par_row;
            if ((uint32_t)par_row != row - 1u) is_linear = false;
            const uint8_t dep = (uint8_t)(tvst->depth[(uint32_t)par_row] + 1u);
            tvst->depth[row]  = dep;
            for (uint8_t d = 0u; d < dep; ++d) {
                tvst->anc_row[row][d] = tvst->anc_row[(uint32_t)par_row][d];
            }
            tvst->anc_row[row][dep] = (uint8_t)row;

            const bool is_main_fork_pt =
                (cid == 0u  || cid == 4u  || cid == 7u  || cid == 9u  || cid == 11u || cid == 13u ||
                 cid == 15u || cid == 17u || cid == 19u || cid == 21u || cid == 23u || cid == 25u ||
                 cid == 27u || cid == 29u || cid == 31u || cid == 33u || cid == 35u || cid == 37u ||
                 cid == 39u || cid == 41u);
            tvst->gdn_save_slot[row] = is_main_fork_pt ? (uint8_t)1u : (uint8_t)255u;
            tvst->gdn_restore_slot[row] =
                ((uint32_t)par_row == row - 1u) ? (int8_t)-1 : (int8_t)tvst->gdn_save_slot[(uint32_t)par_row];
            ++row;
        }

        tvst->pos0            = sw_in->pos0;
        tvst->T_tot           = row;
        tvst->n_acc           = 0u;
        tvst->bonus_tok       = 0;
        tvst->pred_exp_acc    = best_raw_sum;
        tvst->rope_delta      = sw_in->rope_delta;
        tvst->ignore_eos      = sw_in->ignore_eos;
        tvst->tree_T_max_cap  = t_max;
        tvst->is_linear_chain = is_linear ? 1u : 0u;
        tvst->spec_stop_tok   = sw_in->spec_stop_tok;

        ctrl->token_id   = sw_in->anchor_token;
        ctrl->pos        = sw_in->pos0;
        ctrl->rope_delta = sw_in->rope_delta;
        s_row_out = row;
    }
    __syncwarp();

    const uint32_t row = s_row_out;
    if (lane < row) {
        bctrl->token_ids[lane]  = tvst->vtoks[lane];
        bctrl->pos[lane]        = sw_in->pos0 + (uint32_t)tvst->depth[lane];
        bctrl->slot_ids[lane]   = 0u;
        bctrl->rope_delta[lane] = sw_in->rope_delta;
    }
    pad_sparse_tail(row);
    __syncwarp();
    return row;
}

#if CUDART_VERSION >= 12080
__global__ void __launch_bounds__(32)
dflash2_tree_switch_select_prep_kernel(
    cudaGraphConditionalHandle cond_handle,
    DFlash2TreeVerifyState* __restrict__ tvst,
    const DFlash2DeviceParams* __restrict__ params,
    const DFlash2TreeSwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl,
    BatchDecodeControl* __restrict__ bctrl,
    float draft_delta_ms,
    uint32_t cost_model,
    uint32_t single_damp,
    float step2_damp_override,
    uint32_t cal8_active,
    uint32_t cal_sqrt_active = 0u,
    uint32_t df2_tree_cap = DFLASH2_MAX_TREE)
{
    if (blockIdx.x != 0u) return;
    const uint32_t T_tot = dflash2_tree_select_prep_common(
        tvst, params, sw_in, ctrl, bctrl, draft_delta_ms, cost_model, true,
        single_damp, step2_damp_override, cal8_active, cal_sqrt_active, df2_tree_cap);
    if (threadIdx.x == 0u) {
        cudaGraphSetConditional(cond_handle, dflash2_tree_T_to_switch_branch(T_tot));
    }
}
#endif

__global__ void __launch_bounds__(32)
dflash2_tree_prep_eager_kernel(
    DFlash2TreeVerifyState* __restrict__ tvst,
    const DFlash2DeviceParams* __restrict__ params,
    const DFlash2TreeSwitchInput* __restrict__ sw_in,
    DecodeControl* __restrict__ ctrl,
    BatchDecodeControl* __restrict__ bctrl,
    float draft_delta_ms,
    uint32_t cost_model,
    uint32_t single_damp,
    float step2_damp_override,
    uint32_t cal8_active,
    uint32_t cal_sqrt_active = 0u,
    uint32_t df2_tree_cap = DFLASH2_MAX_TREE)
{
    if (blockIdx.x != 0u) return;
    (void)dflash2_tree_select_prep_common(
        tvst, params, sw_in, ctrl, bctrl, draft_delta_ms, cost_model, false,
        single_damp, step2_damp_override, cal8_active, cal_sqrt_active, df2_tree_cap);
}

/* Sprint 32C: 256-thread parallel tree PLE hash verify (+84.3%, 26us -> 3us, 100% bit-exact!) */
__global__ void __launch_bounds__(256)
dflash2_tree_ple_hash_verify_kernel(
    uint64_t* __restrict__ row_ids,
    const int32_t* __restrict__ ple_prev,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id)
{
    __shared__ int32_t s_ctx[DFLASH2_MAX_TREE][8];
    __shared__ uint64_t s_mult[8];
    __shared__ uint64_t s_mixed[DFLASH2_MAX_TREE][8];
    const uint32_t tid = threadIdx.x;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;

    if (tid < ngram_size) {
        s_mult[tid] = (uint64_t)multipliers[tid];
    }
    __syncthreads();

    /* Step 1: T parallel threads reconstruct each tree node's n-gram context & prefix-XOR hashes */
    if (tid < T && tid < DFLASH2_MAX_TREE) {
        bool cut = false;
        s_ctx[tid][0] = tvst->vtoks[tid];
        int32_t p = (int32_t)tvst->parent[tid];
        uint32_t hist_i = 0u;
        for (uint32_t s = 1u; s < ngram_size; ++s) {
            int32_t t;
            if (p >= 0) {
                t = tvst->vtoks[p];
                p = (int32_t)tvst->parent[p];
            } else {
                t = ple_prev[hist_i++];
            }
            if (cut) t = ple_eos_id;
            cut = cut || (t == ple_eos_id);
            s_ctx[tid][s] = cut ? ple_eos_id : t;
        }
        uint64_t mixed = (uint64_t)(int64_t)s_ctx[tid][0] * s_mult[0];
        for (uint32_t n = 2u; n <= ngram_size; ++n) {
            mixed ^= (uint64_t)(int64_t)s_ctx[tid][n - 1u] * s_mult[n - 1u];
            s_mixed[tid][n - 2u] = mixed;
        }
    }
    __syncthreads();

    /* Step 2: All 256 threads compute modulo + offset in parallel across all T * n_heads outputs */
    const uint32_t total = T * n_heads;
    for (uint32_t idx = tid; idx < total; idx += blockDim.x) {
        const uint32_t ti = idx / n_heads;
        const uint32_t h  = idx - ti * n_heads;
        const uint32_t ni = h / heads_per_ngram;
        row_ids[(uint64_t)ti * n_heads + h] =
            (s_mixed[ti][ni] % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
    }
}

__global__ void __launch_bounds__(256)
dflash2_tree_ple_conv_verify_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ history,
    float* __restrict__ saved_normed,
    const float* __restrict__ w,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);

    /* Read-only tree dilated conv (dilation=3, k=4, depth <= 15):
     * -9 is normed[anc[depth-9]] if depth>=9 else history[depth];
     * -6 is normed[anc[depth-6]] if depth>=6 else history[depth+3];
     * -3 is normed[anc[depth-3]] if depth>=3 else history[depth+6]. */
    for (uint32_t t = 0u; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        saved_normed[p] = cur;
        const uint32_t dep = tvst->depth[t];
        const float x_m9 = (dep >= 9u) ? normed[(uint64_t)tvst->anc_row[t][dep - 9u] * C + c]
                                       : history[(uint64_t)dep * C + c];
        const float x_m6 = (dep >= 6u) ? normed[(uint64_t)tvst->anc_row[t][dep - 6u] * C + c]
                                       : history[(uint64_t)(dep + 3u) * C + c];
        const float x_m3 = (dep >= 3u) ? normed[(uint64_t)tvst->anc_row[t][dep - 3u] * C + c]
                                       : history[(uint64_t)(dep + 6u) * C + c];
        const float v = fmaf(tw.w, cur, fmaf(tw.z, x_m3, fmaf(tw.y, x_m6, tw.x * x_m9)));
        R[p] += gated[p] + dev_silu(v);
    }
}

__global__ void __launch_bounds__(256)
dflash2_tree_gdn_conv_silu_verify_kernel(
    float* __restrict__ qkv,
    const float* __restrict__ history,
    float* __restrict__ saved_raw,
    const float* __restrict__ w,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float hist0 = history[0ull * C + c];
    const float hist1 = history[1ull * C + c];
    const float hist2 = history[2ull * C + c];

    for (uint32_t t = 0u; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = qkv[p];
        saved_raw[p] = raw;

        const int8_t p1 = tvst->parent[t];
        const int8_t p2 = (p1 >= 0) ? tvst->parent[(uint32_t)p1] : (int8_t)-1;
        const int8_t p3 = (p2 >= 0) ? tvst->parent[(uint32_t)p2] : (int8_t)-1;
        const float h2 = (p1 >= 0) ? saved_raw[(uint64_t)(uint32_t)p1 * C + c] : hist2;
        const float h1 = (p2 >= 0) ? saved_raw[(uint64_t)(uint32_t)p2 * C + c] : ((p1 >= 0) ? hist2 : hist1);
        const float h0 = (p3 >= 0) ? saved_raw[(uint64_t)(uint32_t)p3 * C + c] : ((p2 >= 0) ? hist2 : ((p1 >= 0) ? hist1 : hist0));

        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        qkv[p] = dev_silu(v);
    }
}

/* Sprint 26B: Single-Wave 12-CTA/SM (576 CTAs/wave >= 512) Bit-Exact D=128 Tree/Linear GDN Scan Verify!
 * - Moves tree checkpoints s0/s1 to SMEM (uint4 BF16 = 4 KiB / float4 FP32 = 8 KiB) -> frees 16 regs -> REG <= 40!
 * - Cooperatively stages q & k into SoA zero-bank-conflict SMEM (4 steps/chunk for BF16 = 4 KiB -> 8 KiB total -> 12 CTAs/SM!).
 * - Dedicated is_linear_chain fast path eliminates restore/save loads & branches on suffix bursts & unbranched chains.
 * - Non-.nc 256B L2::evict_first state load preserves L2 residency for qkv/rec/out; skips padded tail rows >= T_tot.
 * - ZERO PDL, 100.000% IEEE-754 bit-exact match to reference 32-lane FP32/BF16 GDN scan. */
template <bool STATE_BF16>
__global__ void __launch_bounds__(128, STATE_BF16 ? 8 : 11)
dflash2_tree_gdn_scan_verify_d128_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [2, DFLASH2_MAX_TREE, Hv, 128] */
    float* __restrict__ rec_k_layer,     /* [2, DFLASH2_MAX_TREE, Hk, 128] */
    float* __restrict__ rec_decay_layer, /* [2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2TreeVerifyState* __restrict__ tvst,
    const DFlash2LazyGdnState* __restrict__ lazy_gdn,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    /* Sprint 32C: T_CHUNK=8 + st.L1::evict_first.L2::cache_hint (+7.7%, -42..63 us/rd, 100% bit-exact!) */
    constexpr uint32_t T_CHUNK = STATE_BF16 ? 8u : 1u;

    __shared__ float4 s_q_lo[T_CHUNK][16];
    __shared__ float4 s_q_hi[T_CHUNK][16];
    __shared__ float4 s_k_lo[T_CHUNK][16];
    __shared__ float4 s_k_hi[T_CHUNK][16];
    __shared__ uint4  s_ckpt_bf16[STATE_BF16 ? 2 : 1][STATE_BF16 ? 128 : 1];
    __shared__ float4 s_ckpt_fp32[STATE_BF16 ? 1 : 2][STATE_BF16 ? 1 : 128][STATE_BF16 ? 1 : 2];

    const uint32_t h = blockIdx.y;
    if (h >= Hv) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t subwarp = tid >> 4;
    const uint32_t hlane   = tid & 15u;
    const uint32_t dv      = blockIdx.x * 8u + subwarp;
    const uint32_t k0      = hlane * 8u;

    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint64_t idx     = ((uint64_t)h * 128u + dv) * 128u + k0;

    const uint32_t n_pend  = (lazy_gdn != nullptr) ? lazy_gdn->pending : 0u;
    const uint32_t rd_bank = (lazy_gdn != nullptr) ? (lazy_gdn->bank & 1u) : 0u;
    const uint32_t is_tree = (lazy_gdn != nullptr) ? lazy_gdn->is_tree : 0u;
    const uint32_t wr_bank = (lazy_gdn != nullptr) ? (rd_bank ^ 1u) : 0u;

    const uint64_t rd_dec_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t rd_del_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv * 128u;
    const uint64_t rd_k_base   = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hk * 128u;
    const uint64_t wr_dec_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t wr_del_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv * 128u;
    const uint64_t wr_k_base   = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hk * 128u;

    const uint64_t l2_pol = l2_evict_first_policy();
    float st[8];
    if constexpr (STATE_BF16) {
        df2_unpack_bf16_x8(st, df2_load_state_evict_first_u4((const __nv_bfloat16*)state + idx, l2_pol));
    } else {
        const float* sp = (const float*)state + idx;
        const uint4 raw0 = df2_load_state_evict_first_u4(sp, l2_pol);
        const uint4 raw1 = df2_load_state_evict_first_u4(sp + 4u, l2_pol);
        st[0] = __uint_as_float(raw0.x); st[1] = __uint_as_float(raw0.y);
        st[2] = __uint_as_float(raw0.z); st[3] = __uint_as_float(raw0.w);
        st[4] = __uint_as_float(raw1.x); st[5] = __uint_as_float(raw1.y);
        st[6] = __uint_as_float(raw1.z); st[7] = __uint_as_float(raw1.w);
    }

    if (n_pend > 0u) {
        #pragma unroll 1
        for (uint32_t d0 = 0u; d0 < n_pend; d0 += T_CHUNK) {
            const uint32_t cn = min(T_CHUNK, n_pend - d0);
            if constexpr (T_CHUNK > 1u) {
                for (uint32_t w = warp; w < cn; w += 4u) {
                    const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d0 + w] : (d0 + w);
                    const float4 kv = *(const float4*)(rec_k_layer + rd_k_base + ((uint64_t)row * Hk + kh) * 128u + (lane << 2));
                    if ((lane & 1u) == 0u) s_k_lo[w][lane >> 1] = kv;
                    else                   s_k_hi[w][lane >> 1] = kv;
                }
            } else {
                if (warp == 0u) {
                    const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d0] : d0;
                    const float4 kv = *(const float4*)(rec_k_layer + rd_k_base + ((uint64_t)row * Hk + kh) * 128u + (lane << 2));
                    if ((lane & 1u) == 0u) s_k_lo[0][lane >> 1] = kv;
                    else                   s_k_hi[0][lane >> 1] = kv;
                }
            }
            __syncthreads();
            #pragma unroll 1
            for (uint32_t ld = 0u; ld < cn; ++ld) {
                const uint32_t row   = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d0 + ld] : (d0 + ld);
                const float    decay = rec_decay_layer[rd_dec_base + (uint64_t)row * Hv + h];
                const float    delta = rec_delta_layer[rd_del_base + ((uint64_t)row * Hv + h) * 128u + dv];
                const float4   k0v   = s_k_lo[ld][hlane];
                const float4   k1v   = s_k_hi[ld][hlane];
                st[0] = fmaf(k0v.x, delta, __fmul_rn(st[0], decay));
                st[1] = fmaf(k0v.y, delta, __fmul_rn(st[1], decay));
                st[2] = fmaf(k0v.z, delta, __fmul_rn(st[2], decay));
                st[3] = fmaf(k0v.w, delta, __fmul_rn(st[3], decay));
                st[4] = fmaf(k1v.x, delta, __fmul_rn(st[4], decay));
                st[5] = fmaf(k1v.y, delta, __fmul_rn(st[5], decay));
                st[6] = fmaf(k1v.z, delta, __fmul_rn(st[6], decay));
                st[7] = fmaf(k1v.w, delta, __fmul_rn(st[7], decay));
                if constexpr (STATE_BF16) {
                    df2_round_bf16_x8(st);
                }
            }
            __syncthreads();
        }
        if constexpr (STATE_BF16) {
            df2_store_state_evict_first_u4((__nv_bfloat16*)state + idx, df2_pack_bf16_x8(st), l2_pol);
        } else {
            float* sp = (float*)state + idx;
            __stcs((float4*)sp,        make_float4(st[0], st[1], st[2], st[3]));
            __stcs((float4*)(sp + 4u), make_float4(st[4], st[5], st[6], st[7]));
        }
    }

    const uint32_t T_tot = (tvst != nullptr) ? tvst->T_tot : T;
    const uint32_t T_eff = (T_tot > 0u && T_tot < T) ? T_tot : T;
    const bool is_linear = (tvst != nullptr && tvst->is_linear_chain != 0u);
    const bool write_k_cta = (blockIdx.x == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));

    auto stage_qk_chunk = [&](uint32_t t0, uint32_t cn) __attribute__((always_inline)) {
        if constexpr (T_CHUNK > 1u) {
            for (uint32_t w = warp; w < cn; w += 4u) {
                const uint32_t ts = t0 + w;
                const float* qp = qkv + (uint64_t)ts * C + kh * 128u + (lane << 2);
                const float* kp = qp + Hk * 128u;
                const float4 qv = *(const float4*)qp;
                const float4 kv = *(const float4*)kp;
                if ((lane & 1u) == 0u) {
                    s_q_lo[w][lane >> 1] = qv;
                    s_k_lo[w][lane >> 1] = kv;
                } else {
                    s_q_hi[w][lane >> 1] = qv;
                    s_k_hi[w][lane >> 1] = kv;
                }
                if (write_k_cta) {
                    *(float4*)(rec_k_layer + wr_k_base + ((uint64_t)ts * Hk + kh) * 128u + (lane << 2)) = kv;
                }
                if (blockIdx.x == 0u && lane == 0u) {
                    rec_decay_layer[wr_dec_base + (uint64_t)ts * Hv + h] = a[(uint64_t)ts * Hv + h];
                }
            }
        } else {
            if (warp == 0u) {
                const float* qp = qkv + (uint64_t)t0 * C + kh * 128u + (lane << 2);
                const float* kp = qp + Hk * 128u;
                const float4 qv = *(const float4*)qp;
                const float4 kv = *(const float4*)kp;
                if ((lane & 1u) == 0u) {
                    s_q_lo[0][lane >> 1] = qv;
                    s_k_lo[0][lane >> 1] = kv;
                } else {
                    s_q_hi[0][lane >> 1] = qv;
                    s_k_hi[0][lane >> 1] = kv;
                }
                if (write_k_cta) {
                    *(float4*)(rec_k_layer + wr_k_base + ((uint64_t)t0 * Hk + kh) * 128u + (lane << 2)) = kv;
                }
                if (blockIdx.x == 0u && lane == 0u) {
                    rec_decay_layer[wr_dec_base + (uint64_t)t0 * Hv + h] = a[(uint64_t)t0 * Hv + h];
                }
            }
        }
        __syncthreads();
    };

    if (is_linear) {
        /* Fast path: unbranched linear chain (suffix bursts & forkless chains) — ZERO checkpoint traffic or branches! */
        #pragma unroll 1
        for (uint32_t t0 = 0u; t0 < T_eff; t0 += T_CHUNK) {
            const uint32_t cn = min(T_CHUNK, T_eff - t0);
            stage_qk_chunk(t0, cn);
            #pragma unroll 1
            for (uint32_t lt = 0u; lt < cn; ++lt) {
                const uint32_t t     = t0 + lt;
                const float    decay = a[(uint64_t)t * Hv + h];
                const float    beta  = b[(uint64_t)t * Hv + h];
                const float    v     = qkv[(uint64_t)t * C + 2u * Hk * 128u + h * 128u + dv];
                const float4   k0v   = s_k_lo[lt][hlane];
                const float4   k1v   = s_k_hi[lt][hlane];

                st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
                st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
                st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
                st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);
                const float u_lo  = fmaf(st[3], k0v.w, fmaf(st[2], k0v.z, fmaf(st[1], k0v.y, fmaf(st[0], k0v.x, 0.0f))));
                const float u_hi  = fmaf(st[7], k1v.w, fmaf(st[6], k1v.z, fmaf(st[5], k1v.y, fmaf(st[4], k1v.x, 0.0f))));
                const float delta = (v - df2_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

                st[0] = fmaf(k0v.x, delta, st[0]); st[1] = fmaf(k0v.y, delta, st[1]);
                st[2] = fmaf(k0v.z, delta, st[2]); st[3] = fmaf(k0v.w, delta, st[3]);
                st[4] = fmaf(k1v.x, delta, st[4]); st[5] = fmaf(k1v.y, delta, st[5]);
                st[6] = fmaf(k1v.z, delta, st[6]); st[7] = fmaf(k1v.w, delta, st[7]);

                const float4 q0v = s_q_lo[lt][hlane];
                const float4 q1v = s_q_hi[lt][hlane];
                const float o_lo = fmaf(st[3], q0v.w, fmaf(st[2], q0v.z, fmaf(st[1], q0v.y, fmaf(st[0], q0v.x, 0.0f))));
                const float o_hi = fmaf(st[7], q1v.w, fmaf(st[6], q1v.z, fmaf(st[5], q1v.y, fmaf(st[4], q1v.x, 0.0f))));
                const float o    = df2_halfwarp_sum_bitexact(o_lo, o_hi);
                if (hlane == 0u) {
                    out[((uint64_t)t * Hv + h) * 128u + dv] = o;
                    rec_delta_layer[wr_del_base + ((uint64_t)t * Hv + h) * 128u + dv] = delta;
                }
                if constexpr (STATE_BF16) {
                    if (t + 1u < T_eff) df2_round_bf16_x8(st);
                }
            }
            if (t0 + cn < T_eff) __syncthreads();
        }
    } else {
        /* Forked tree path: SMEM 2-checkpoint save/restore frees 16 regs for single-wave occupancy! */
        #pragma unroll 1
        for (uint32_t t0 = 0u; t0 < T_eff; t0 += T_CHUNK) {
            const uint32_t cn = min(T_CHUNK, T_eff - t0);
            stage_qk_chunk(t0, cn);
            #pragma unroll 1
            for (uint32_t lt = 0u; lt < cn; ++lt) {
                const uint32_t t  = t0 + lt;
                const int8_t   rs = tvst->gdn_restore_slot[t];
                if (rs == 0 || rs == 1) {
                    if constexpr (STATE_BF16) {
                        df2_unpack_bf16_x8(st, s_ckpt_bf16[rs][tid]);
                    } else {
                        const float4 c0 = s_ckpt_fp32[rs][tid][0];
                        const float4 c1 = s_ckpt_fp32[rs][tid][1];
                        st[0] = c0.x; st[1] = c0.y; st[2] = c0.z; st[3] = c0.w;
                        st[4] = c1.x; st[5] = c1.y; st[6] = c1.z; st[7] = c1.w;
                    }
                }

                const float  decay = a[(uint64_t)t * Hv + h];
                const float  beta  = b[(uint64_t)t * Hv + h];
                const float  v     = qkv[(uint64_t)t * C + 2u * Hk * 128u + h * 128u + dv];
                const float4 k0v   = s_k_lo[lt][hlane];
                const float4 k1v   = s_k_hi[lt][hlane];

                st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
                st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
                st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
                st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);
                const float u_lo  = fmaf(st[3], k0v.w, fmaf(st[2], k0v.z, fmaf(st[1], k0v.y, fmaf(st[0], k0v.x, 0.0f))));
                const float u_hi  = fmaf(st[7], k1v.w, fmaf(st[6], k1v.z, fmaf(st[5], k1v.y, fmaf(st[4], k1v.x, 0.0f))));
                const float delta = (v - df2_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

                st[0] = fmaf(k0v.x, delta, st[0]); st[1] = fmaf(k0v.y, delta, st[1]);
                st[2] = fmaf(k0v.z, delta, st[2]); st[3] = fmaf(k0v.w, delta, st[3]);
                st[4] = fmaf(k1v.x, delta, st[4]); st[5] = fmaf(k1v.y, delta, st[5]);
                st[6] = fmaf(k1v.z, delta, st[6]); st[7] = fmaf(k1v.w, delta, st[7]);

                const float4 q0v = s_q_lo[lt][hlane];
                const float4 q1v = s_q_hi[lt][hlane];
                const float o_lo = fmaf(st[3], q0v.w, fmaf(st[2], q0v.z, fmaf(st[1], q0v.y, fmaf(st[0], q0v.x, 0.0f))));
                const float o_hi = fmaf(st[7], q1v.w, fmaf(st[6], q1v.z, fmaf(st[5], q1v.y, fmaf(st[4], q1v.x, 0.0f))));
                const float o    = df2_halfwarp_sum_bitexact(o_lo, o_hi);
                if (hlane == 0u) {
                    out[((uint64_t)t * Hv + h) * 128u + dv] = o;
                    rec_delta_layer[wr_del_base + ((uint64_t)t * Hv + h) * 128u + dv] = delta;
                }

                if (t + 1u < T_eff) {
                    const uint8_t ss = tvst->gdn_save_slot[t];
                    if constexpr (STATE_BF16) {
                        const uint4 packed = df2_pack_bf16_x8(st);
                        if (ss == 0u || ss == 1u) s_ckpt_bf16[ss][tid] = packed;
                        df2_unpack_bf16_x8(st, packed);
                    } else {
                        if (ss == 0u || ss == 1u) {
                            s_ckpt_fp32[ss][tid][0] = make_float4(st[0], st[1], st[2], st[3]);
                            s_ckpt_fp32[ss][tid][1] = make_float4(st[4], st[5], st[6], st[7]);
                        }
                    }
                }
            }
            if (t0 + cn < T_eff) __syncthreads();
        }
    }

    if (hlane == 0u) {
        for (uint32_t t = T_eff; t < T; ++t) {
            out[((uint64_t)t * Hv + h) * 128u + dv] = 0.0f;
        }
    }
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
dflash2_tree_gdn_scan_verify_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ rec_delta_layer, /* [2, DFLASH2_MAX_TREE, Hv, D] */
    float* __restrict__ rec_k_layer,     /* [2, DFLASH2_MAX_TREE, Hk, D] */
    float* __restrict__ rec_decay_layer, /* [2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2TreeVerifyState* __restrict__ tvst,
    const DFlash2LazyGdnState* __restrict__ lazy_gdn,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t h       = blockIdx.y;
    if (h >= Hv) return;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * D;

    const uint32_t n_pend  = (lazy_gdn != nullptr) ? lazy_gdn->pending : 0u;
    const uint32_t rd_bank = (lazy_gdn != nullptr) ? (lazy_gdn->bank & 1u) : 0u;
    const uint32_t is_tree = (lazy_gdn != nullptr) ? lazy_gdn->is_tree : 0u;
    const uint32_t wr_bank = (lazy_gdn != nullptr) ? (rd_bank ^ 1u) : 0u;

    const uint64_t rd_dec_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t rd_del_base = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hv * D;
    const uint64_t rd_k_base   = (uint64_t)rd_bank * DFLASH2_MAX_TREE * Hk * D;
    const uint64_t wr_dec_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv;
    const uint64_t wr_del_base = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hv * D;
    const uint64_t wr_k_base   = (uint64_t)wr_bank * DFLASH2_MAX_TREE * Hk * D;

    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    constexpr uint32_t npt = D >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t k0      = lane * npt;
    const uint64_t idx     = ((uint64_t)h * D + dv) * D + k0;

    float st[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = __bfloat162float(sp[i]);
    } else {
        const float* sp = (const float*)state + idx;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) st[i] = sp[i];
    }

    if (n_pend > 0u) {
        for (uint32_t d = 0u; d < n_pend; ++d) {
            const uint32_t row = is_tree ? (uint32_t)lazy_gdn->path[rd_bank][d] : d;
            const float decay  = rec_decay_layer[rd_dec_base + (uint64_t)row * Hv + h];
            const float delta  = rec_delta_layer[rd_del_base + ((uint64_t)row * Hv + h) * D + dv];
            const float* kp    = rec_k_layer + rd_k_base + ((uint64_t)row * Hk + kh) * D + k0;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) {
                st[i] = fmaf(kp[i], delta, __fmul_rn(st[i], decay));
                if constexpr (STATE_BF16) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
            }
        }
        if constexpr (STATE_BF16) {
            __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = __float2bfloat16_rn(st[i]);
        } else {
            float* sp = (float*)state + idx;
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = st[i];
        }
    }

    float s0[npt], s1[npt];
    #pragma unroll
    for (uint32_t i = 0u; i < npt; ++i) { s0[i] = s1[i] = 0.0f; }

    const bool write_k = (dv == 0u) && (vhead_tiled ? (h < Hk) : (h == kh * v_per_k));
    for (uint32_t t = 0u; t < T; ++t) {
        const int8_t rs = tvst->gdn_restore_slot[t];
        if (rs == 0) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) st[i] = s0[i];
        } else if (rs == 1) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) st[i] = s1[i];
        }

        const float* q = qkv + (uint64_t)t * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h];
        const float beta  = b[(uint64_t)t * Hv + h];
        float qv[npt], kv[npt];
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            qv[i] = q[i]; kv[i] = k[i];
            if (write_k) rec_k_layer[wr_k_base + ((uint64_t)t * Hk + kh) * D + k0 + i] = kv[i];
        }
        if (dv == 0u && lane == 0u) rec_decay_layer[wr_dec_base + (uint64_t)t * Hv + h] = decay;

        const float v = qkv[(uint64_t)t * C + 2u * Hk * D + h * D + dv];
        float u = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            st[i] = __fmul_rn(st[i], decay);
            u = fmaf(st[i], kv[i], u);
        }
        const float delta = (v - warp_sum(u)) * beta;
        float o = 0.0f;
        #pragma unroll
        for (uint32_t i = 0u; i < npt; ++i) {
            st[i] = fmaf(kv[i], delta, st[i]);
            o = fmaf(st[i], qv[i], o);
        }
        o = warp_sum(o);
        if (lane == 0u) {
            out[((uint64_t)t * Hv + h) * D + dv] = o;
            rec_delta_layer[wr_del_base + ((uint64_t)t * Hv + h) * D + dv] = delta;
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) st[i] = __bfloat162float(__float2bfloat16_rn(st[i]));
        }

        const uint8_t ss = tvst->gdn_save_slot[t];
        if (ss == 0u) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s0[i] = st[i];
        } else if (ss == 1u) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s1[i] = st[i];
        }
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(32)
dflash2_tree_qsa_prep_kernel(
    float* __restrict__ qout,
    float* __restrict__ gate,
    void* __restrict__ tree_k,
    void* __restrict__ tree_v,
    float* __restrict__ tree_ks,
    float* __restrict__ tree_vs,
    uint8_t* __restrict__ tree_kbs,
    uint8_t* __restrict__ tree_vbs,
    float* __restrict__ iqout,
    float* __restrict__ tree_ik,
    const float* __restrict__ qg,
    const float* __restrict__ kp,
    const float* __restrict__ vp,
    const float* __restrict__ iqk,
    const float* __restrict__ gq,
    const float* __restrict__ gk,
    const float* __restrict__ giq,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    float eps, RopeArgs rp)
{
    const uint32_t slot = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t pos  = tvst->pos0 + (uint32_t)tvst->depth[t];
    const uint32_t lane = threadIdx.x;
    const uint32_t iqk_stride = (Hi + 1u) * Di;
    __shared__ float row[256];

    if (slot == H + Hkv + Hi) {
        const float* ik = iqk + (uint64_t)t * iqk_stride + Hi * Di;
        for (uint32_t i = lane; i < Di; i += 32u) {
            tree_ik[(uint64_t)t * Di + i] = ik[i];
        }
        return;
    }

    const bool isq = slot < H;
    const bool isk = !isq && slot < H + Hkv;
    const uint32_t h   = isq ? slot : (isk ? (slot - H) : (slot - H - Hkv));
    const uint32_t dim = (isq || isk) ? D : Di;
    const float* src = isq ? (qg + ((uint64_t)t * H + h) * 2u * D)
                     : isk ? (kp + ((uint64_t)t * Hkv + h) * D)
                           : (iqk + (uint64_t)t * iqk_stride + h * Di);
    const float* gamma = isq ? gq : (isk ? gk : giq);

    float ss = 0.0f;
    for (uint32_t i = lane; i < dim; i += 32u) {
        const float v = src[i];
        ss += v * v;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)dim + eps);
    for (uint32_t i = lane; i < dim; i += 32u) {
        row[i] = src[i] * inv * gamma[i];
    }
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)pos + tvst->rope_delta), rp);

    if (isk && KV_MODE == 2) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        const uint64_t head_slot = (uint64_t)t * Hkv + h;
        df2_tree_write_kv_nvfp4_warp(tree_k, tree_v, tree_ks, tree_vs, tree_kbs, tree_vbs, row, v_src, head_slot, D, lane);
        return;
    }
    if (isk && KV_MODE == 1) {
        const float* v_src = vp + ((uint64_t)t * Hkv + h) * D;
        float mx_k = 0.0f, mx_v = 0.0f;
        for (uint32_t i = lane; i < D; i += 32u) {
            mx_k = fmaxf(mx_k, fabsf(row[i]));
            mx_v = fmaxf(mx_v, fabsf(v_src[i]));
        }
        const float sc_k = fmaxf(warp_max(mx_k) * (1.0f / 448.0f), 1e-30f);
        const float sc_v = fmaxf(warp_max(mx_v) * (1.0f / 448.0f), 1e-30f);
        const float inv_k = 1.0f / sc_k;
        const float inv_v = 1.0f / sc_v;
        const uint64_t head_slot = (uint64_t)t * Hkv + h;
        if (lane == 0u) {
            tree_ks[head_slot] = sc_k;
            tree_vs[head_slot] = sc_v;
        }
        uint8_t* kc8 = (uint8_t*)tree_k + head_slot * D;
        uint8_t* vc8 = (uint8_t*)tree_v + head_slot * D;
        for (uint32_t i = lane; i < D; i += 32u) {
            kc8[i] = dev_float_to_e4m3_rn(row[i] * inv_k);
            vc8[i] = dev_float_to_e4m3_rn(v_src[i] * inv_v);
        }
        return;
    }
    for (uint32_t i = lane; i < dim; i += 32u) {
        if (isq) {
            qout[((uint64_t)t * H + h) * D + i] = row[i];
            gate[((uint64_t)t * H + h) * D + i] = src[D + i];
        } else if (isk) {
            const uint64_t head_slot = (uint64_t)t * Hkv + h;
            ((__half*)tree_k)[head_slot * D + i] = __float2half_rn(row[i]);
            ((__half*)tree_v)[head_slot * D + i] = __float2half_rn(vp[((uint64_t)t * Hkv + h) * D + i]);
        } else {
            iqout[((uint64_t)t * Hi + h) * Di + i] = row[i];
        }
    }
}

template <bool IDX_FP8>
__global__ void __launch_bounds__(32)
dflash2_tree_qsa_patch_boundary_scores_kernel(
    float* __restrict__ scores,
    const float* __restrict__ iq,
    const float* __restrict__ ik_cache,
    const float* __restrict__ tree_ik,
    const float* __restrict__ idx_k_norm,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t score_stride, uint32_t Hi, uint32_t Di,
    uint32_t ratio, uint32_t k_blocks, uint32_t ik_ring_mask,
    float eps, RopeArgs rp)
{
    const uint32_t t = blockIdx.x;
    const uint32_t pos0 = tvst->pos0;
    const uint32_t pos  = pos0 + (uint32_t)tvst->depth[t];
    const uint32_t n_blocks = (pos + 1u) / ratio;
    if (n_blocks <= k_blocks) return;

    const uint32_t lane = threadIdx.x;
    const uint32_t b0 = pos0 / ratio;
    __shared__ float row[128];

    for (uint32_t b = b0; b < n_blocks; ++b) {
        float ss = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) {
            float a = 0.0f;
            for (uint32_t tt = 0u; tt < ratio; ++tt) {
                const uint32_t p = b * ratio + tt;
                if (p < pos0) {
                    a += ik_cache[(uint64_t)(p & ik_ring_mask) * Di + i];
                } else {
                    const uint32_t r = tvst->anc_row[t][p - pos0];
                    a += tree_ik[(uint64_t)r * Di + i];
                }
            }
            const float m = a / (float)ratio;
            row[i] = m;
            ss += m * m;
        }
        const float inv = rsqrtf(warp_sum(ss) / (float)Di + eps);
        for (uint32_t i = lane; i < Di; i += 32u) row[i] = row[i] * inv * idx_k_norm[i];
        __syncwarp();
        apply_rope_warp(row, (uint32_t)((int32_t)(b * ratio) + tvst->rope_delta), rp);

        float bk_sc = 1.0f;
        if constexpr (IDX_FP8) {
            float mx = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
            bk_sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
            const float inv_s = 1.0f / bk_sc;
            for (uint32_t i = lane; i < Di; i += 32u) row[i] = e4m3_to_f32(dev_float_to_e4m3_rn(row[i] * inv_s));
        } else {
            for (uint32_t i = lane; i < Di; i += 32u) row[i] = __half2float(__float2half_rn(row[i]));
        }
        __syncwarp();

        float sc = 0.0f;
        for (uint32_t h = 0u; h < Hi; ++h) {
            float dot = 0.0f;
            for (uint32_t i = lane; i < Di; i += 32u) {
                dot = fmaf(iq[((uint64_t)t * Hi + h) * Di + i], row[i], dot);
            }
            sc += fmaxf(warp_sum(dot) * bk_sc, 0.0f);
        }
        if (lane == 0u) scores[(uint64_t)t * score_stride + b] = sc;
    }
}

static __device__ __forceinline__ uint32_t df2_kv_phys_pos(
    const int32_t* __restrict__ page_table, uint32_t p)
{
    if (!page_table) return p;
    return ((uint32_t)page_table[p >> KV_PAGE_SHIFT] << KV_PAGE_SHIFT) | (p & KV_PAGE_MASK);
}

static __device__ __forceinline__ uint32_t df2_bk_phys_idx(
    const int32_t* __restrict__ page_table, uint32_t b, uint32_t ratio)
{
    if (!page_table) return b;
    const uint32_t bpp = KV_PAGE_TOKENS / ratio;
    if (bpp == 4u) return ((uint32_t)page_table[b >> 2] << 2) | (b & 3u);
    return (uint32_t)page_table[b / bpp] * bpp + (b % bpp);
}

template <int KV_MODE>
__global__ void __launch_bounds__(256, 4)
dflash2_tree_qsa_attention_gqa8_d256_kernel(
    float* __restrict__ partial,
    const float* __restrict__ q,
    const void* __restrict__ kc,
    const void* __restrict__ vc,
    const float* __restrict__ k_scale,
    const float* __restrict__ v_scale,
    const uint8_t* __restrict__ k_bscale,
    const uint8_t* __restrict__ v_bscale,
    const void* __restrict__ tree_k,
    const void* __restrict__ tree_v,
    const float* __restrict__ tree_ks,
    const float* __restrict__ tree_vs,
    const uint8_t* __restrict__ tree_kbs,
    const uint8_t* __restrict__ tree_vbs,
    const int32_t* __restrict__ sel,
    const uint32_t* __restrict__ n_sel,
    const uint32_t* __restrict__ is_sparse,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t H, uint32_t Hkv, uint32_t sel_stride, uint32_t splits, float scale,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t kh    = blockIdx.x;
    const uint32_t t     = blockIdx.y;
    const uint32_t split = blockIdx.z;
    const uint32_t warp  = threadIdx.x >> 5;
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t h     = kh * 8u + warp;

    const uint32_t pos0  = tvst->pos0;
    const uint32_t pos   = pos0 + (uint32_t)tvst->depth[t];
    const bool sparse    = (is_sparse[t] != 0u);
    const uint32_t n     = sparse ? n_sel[t] : (pos + 1u);
    const uint32_t per   = (n + splits - 1u) / splits;
    const uint32_t j0    = split * per;
    const uint32_t j1    = min(n, j0 + per);

    if (j0 >= j1) {
        if (lane == 0u) {
            float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
            dst[0] = -3e38f;
            dst[1] = 0.0f;
        }
        return;
    }

    const uint32_t d0 = lane * 8u;
    const float* q_ptr = q + ((uint64_t)t * H + h) * 256ull + d0;
    const float4 qa = *(const float4*)(q_ptr + 0u);
    const float4 qb = *(const float4*)(q_ptr + 4u);
    const float4 q0 = make_float4(qa.x * scale, qa.y * scale, qa.z * scale, qa.w * scale);
    const float4 q1 = make_float4(qb.x * scale, qb.y * scale, qb.z * scale, qb.w * scale);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float m = -3e38f;
    float denom = 0.0f;

    __shared__ uint32_t s_k4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ uint32_t s_v4[KV_MODE == 2 ? 8 : 1][32];
    __shared__ float    s_kbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ float    s_vbs[KV_MODE == 2 ? 8 : 1][16];
    __shared__ uint2    s_k8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint2    s_v8[KV_MODE == 1 ? 8 : 1][32];
    __shared__ uint4    s_k16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ uint4    s_v16[KV_MODE == 0 ? 8 : 1][32];
    __shared__ float    s_ksc[8];
    __shared__ float    s_vsc[8];
    __shared__ uint32_t s_ok[8];

    for (uint32_t j = j0; j < j1; j += 8u) {
        const uint32_t jj = j + warp;
        uint32_t ok = 0u;
        if (jj < j1) {
            const uint32_t p = sparse ? (uint32_t)sel[(uint64_t)t * sel_stride + jj] : jj;
            if (p <= pos) {
                ok = 1u;
                const bool in_tree = (p >= pos0);
                const uint32_t src_idx = in_tree ? (uint32_t)tvst->anc_row[t][p - pos0]
                                                 : df2_kv_phys_pos(page_table, p);
                const uint64_t head_slot = (uint64_t)src_idx * Hkv + kh;
                const void* src_kc = in_tree ? tree_k : kc;
                const void* src_vc = in_tree ? tree_v : vc;
                if constexpr (KV_MODE == 2) {
                    const float*   src_ks  = in_tree ? tree_ks  : k_scale;
                    const float*   src_vs  = in_tree ? tree_vs  : v_scale;
                    const uint8_t* src_kbs = in_tree ? tree_kbs : k_bscale;
                    const uint8_t* src_vbs = in_tree ? tree_vbs : v_bscale;
                    s_k4[warp][lane] = *(const uint32_t*)((const uint8_t*)src_kc + head_slot * 128ull + lane * 4u);
                    s_v4[warp][lane] = *(const uint32_t*)((const uint8_t*)src_vc + head_slot * 128ull + lane * 4u);
                    if (lane < 16u) {
                        const float gk = src_ks[head_slot];
                        const float gv = src_vs[head_slot];
                        s_kbs[warp][lane] = e4m3_to_f32(src_kbs[head_slot * 16ull + lane]) * gk;
                        s_vbs[warp][lane] = e4m3_to_f32(src_vbs[head_slot * 16ull + lane]) * gv;
                    }
                } else if constexpr (KV_MODE == 1) {
                    const float* src_ks = in_tree ? tree_ks : k_scale;
                    const float* src_vs = in_tree ? tree_vs : v_scale;
                    s_k8[warp][lane] = *(const uint2*)((const uint8_t*)src_kc + head_slot * 256ull + d0);
                    s_v8[warp][lane] = *(const uint2*)((const uint8_t*)src_vc + head_slot * 256ull + d0);
                    if (lane == 0u) {
                        s_ksc[warp] = src_ks[head_slot];
                        s_vsc[warp] = src_vs[head_slot];
                    }
                } else {
                    s_k16[warp][lane] = *(const uint4*)((const __half*)src_kc + head_slot * 256ull + d0);
                    s_v16[warp][lane] = *(const uint4*)((const __half*)src_vc + head_slot * 256ull + d0);
                }
            }
        }
        if (lane == 0u) s_ok[warp] = ok;
        __syncthreads();

        const uint32_t n_tok = min(8u, j1 - j);
        #pragma unroll
        for (uint32_t u = 0u; u < 8u; ++u) {
            if (u >= n_tok) break;
            if (!s_ok[u]) continue;
            float sc;
            if constexpr (KV_MODE == 2) {
                const uint32_t k4 = s_k4[u][lane];
                const float2 k01 = fp4x2_to_f32x2((uint8_t)(k4));
                const float2 k23 = fp4x2_to_f32x2((uint8_t)(k4 >> 8));
                const float2 k45 = fp4x2_to_f32x2((uint8_t)(k4 >> 16));
                const float2 k67 = fp4x2_to_f32x2((uint8_t)(k4 >> 24));
                const float dot8 = fmaf(k01.x, q0.x, fmaf(k01.y, q0.y, fmaf(k23.x, q0.z, fmaf(k23.y, q0.w,
                                   fmaf(k45.x, q1.x, fmaf(k45.y, q1.y, fmaf(k67.x, q1.z, k67.y * q1.w)))))));
                sc = warp_sum(dot8 * s_kbs[u][lane >> 1]);
            } else if constexpr (KV_MODE == 1) {
                const uint2 k8 = s_k8[u][lane];
                sc = warp_sum(fp8_quad_dot(k8.x, q0) + fp8_quad_dot(k8.y, q1)) * s_ksc[u];
            } else {
                const uint4 k16 = s_k16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&k16.x);
                const float2 f1 = __half22float2(*(const __half2*)&k16.y);
                const float2 f2 = __half22float2(*(const __half2*)&k16.z);
                const float2 f3 = __half22float2(*(const __half2*)&k16.w);
                sc = warp_sum(fmaf(f0.x, q0.x, fmaf(f0.y, q0.y, fmaf(f1.x, q0.z, fmaf(f1.y, q0.w,
                              fmaf(f2.x, q1.x, fmaf(f2.y, q1.y, fmaf(f3.x, q1.z, f3.y * q1.w))))))));
            }
            const float nm = fmaxf(m, sc);
            const float corr = expf(m - nm);
            const float w = expf(sc - nm);
            denom = denom * corr + w;
            if constexpr (KV_MODE == 2) {
                const uint32_t v4 = s_v4[u][lane];
                const float wv = w * s_vbs[u][lane >> 1];
                const float2 v01 = fp4x2_to_f32x2((uint8_t)(v4));
                const float2 v23 = fp4x2_to_f32x2((uint8_t)(v4 >> 8));
                const float2 v45 = fp4x2_to_f32x2((uint8_t)(v4 >> 16));
                const float2 v67 = fp4x2_to_f32x2((uint8_t)(v4 >> 24));
                a0 = fmaf(a0, corr, wv * v01.x); a1 = fmaf(a1, corr, wv * v01.y);
                a2 = fmaf(a2, corr, wv * v23.x); a3 = fmaf(a3, corr, wv * v23.y);
                a4 = fmaf(a4, corr, wv * v45.x); a5 = fmaf(a5, corr, wv * v45.y);
                a6 = fmaf(a6, corr, wv * v67.x); a7 = fmaf(a7, corr, wv * v67.y);
            } else if constexpr (KV_MODE == 1) {
                const uint2 v8 = s_v8[u][lane];
                const float wv = w * s_vsc[u];
                const float4 fv0 = e4m3x4_to_f32x4(v8.x);
                const float4 fv1 = e4m3x4_to_f32x4(v8.y);
                a0 = fmaf(a0, corr, wv * fv0.x); a1 = fmaf(a1, corr, wv * fv0.y);
                a2 = fmaf(a2, corr, wv * fv0.z); a3 = fmaf(a3, corr, wv * fv0.w);
                a4 = fmaf(a4, corr, wv * fv1.x); a5 = fmaf(a5, corr, wv * fv1.y);
                a6 = fmaf(a6, corr, wv * fv1.z); a7 = fmaf(a7, corr, wv * fv1.w);
            } else {
                const uint4 v16 = s_v16[u][lane];
                const float2 f0 = __half22float2(*(const __half2*)&v16.x);
                const float2 f1 = __half22float2(*(const __half2*)&v16.y);
                const float2 f2 = __half22float2(*(const __half2*)&v16.z);
                const float2 f3 = __half22float2(*(const __half2*)&v16.w);
                a0 = fmaf(a0, corr, w * f0.x); a1 = fmaf(a1, corr, w * f0.y);
                a2 = fmaf(a2, corr, w * f1.x); a3 = fmaf(a3, corr, w * f1.y);
                a4 = fmaf(a4, corr, w * f2.x); a5 = fmaf(a5, corr, w * f2.y);
                a6 = fmaf(a6, corr, w * f3.x); a7 = fmaf(a7, corr, w * f3.y);
            }
            m = nm;
        }
        __syncthreads();
    }

    float* dst = partial + (((uint64_t)t * H + h) * splits + split) * (256u + 2u);
    if (lane == 0u) {
        dst[0] = m;
        dst[1] = denom;
    }
    *(float2*)(dst + 2u + d0 + 0u) = make_float2(a0, a1);
    *(float2*)(dst + 2u + d0 + 2u) = make_float2(a2, a3);
    *(float2*)(dst + 2u + d0 + 4u) = make_float2(a4, a5);
    *(float2*)(dst + 2u + d0 + 6u) = make_float2(a6, a7);
}

__global__ void __launch_bounds__(256)
dflash2_tree_qsa_attn_merge_kernel(
    float* __restrict__ out,
    const float* __restrict__ partial,
    const float* __restrict__ gate,
    uint32_t H, uint32_t D, uint32_t splits)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (d >= D) return;
    const float* p = partial + ((uint64_t)t * H + h) * splits * (D + 2u);

    __shared__ float s_w[64];
    __shared__ float s_wm[2];
    __shared__ float s_wd[2];
    __shared__ float s_inv_denom;

    float my_m = -3e38f;
    float my_d = 0.0f;
    if (d < splits) {
        my_m = p[d * (D + 2u)];
        my_d = p[d * (D + 2u) + 1u];
    }
    if (d < 64u) {
        const float mv = (d < splits && my_d > 0.0f) ? my_m : -3e38f;
        const float wm = warp_max(mv);
        if ((d & 31u) == 0u) s_wm[d >> 5] = wm;
    }
    __syncthreads();
    const float m_max = fmaxf(s_wm[0], s_wm[1]);
    if (d < 64u) {
        const float w = (d < splits && my_d > 0.0f) ? expf(my_m - m_max) : 0.0f;
        if (d < splits) s_w[d] = w;
        const float wd = warp_sum(my_d * w);
        if ((d & 31u) == 0u) s_wd[d >> 5] = wd;
    }
    __syncthreads();
    if (d == 0u) {
        const float denom = s_wd[0] + s_wd[1];
        s_inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
    }
    __syncthreads();
    float acc = 0.0f;
    for (uint32_t s = 0u; s < splits; ++s) {
        const float w = s_w[s];
        if (w > 0.0f) acc = fmaf(p[s * (D + 2u) + 2u + d], w, acc);
    }
    const uint64_t idx = ((uint64_t)t * H + h) * D + d;
    out[idx] = (acc * s_inv_denom) * dev_sigmoid(gate[idx]);
}

__global__ void __launch_bounds__(32)
dflash2_tree_eval_accept_kernel(
    DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t* __restrict__ d_n_acc,
    uint32_t T, int32_t eos0, int32_t eos1)
{
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const bool ignore_eos = (tvst->ignore_eos != 0u);
    const int32_t spec_stop = tvst->spec_stop_tok;
    const uint32_t eff_T  = (tvst->T_tot > 0u && tvst->T_tot < T) ? tvst->T_tot : T;
    uint32_t cur = 0u;
    uint32_t n_acc = 0u;
    tvst->commit_rows[0] = 0u;
    const uint32_t max_steps = (eff_T > 1u) ? (eff_T - 1u) : 0u;
    for (uint32_t step = 0u; step < max_steps; ++step) {
        const int32_t target_tok = tvst->ver_argmax[cur];
        tvst->accepted_tokens[step] = target_tok;
        if (!ignore_eos && ((eos0 >= 0 && target_tok == eos0) || (eos1 >= 0 && target_tok == eos1))) break;
        if (spec_stop >= 0 && target_tok == spec_stop) break;
        int32_t matched = -1;
        for (uint32_t r = cur + 1u; r < eff_T; ++r) {
            if ((uint32_t)tvst->parent[r] == cur && tvst->vtoks[r] == target_tok) {
                matched = (int32_t)r;
                break;
            }
        }
        if (matched < 0) break;
        cur = (uint32_t)matched;
        ++n_acc;
        tvst->commit_rows[n_acc] = (uint8_t)cur;
    }
    tvst->accepted_tokens[n_acc] = tvst->ver_argmax[cur];
    tvst->n_acc     = n_acc;
    tvst->bonus_tok = tvst->ver_argmax[cur];
    d_n_acc[0]      = n_acc;
}

template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128)
dflash2_tree_gdn_commit_recovery_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, DFLASH2_MAX_TREE, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, DFLASH2_MAX_TREE, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, DFLASH2_MAX_TREE, Hv] */
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t Hk, uint32_t Hv)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    const uint32_t g = blockIdx.y / Hv;
    const uint32_t h = blockIdx.y % Hv;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t npt = D >> 5;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = tvst->n_acc + 1u;

    void* state = state_ptrs[g];
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = (const __nv_bfloat16*)state + idx;
        if constexpr (npt == 4u) {
            const uint2 sv = *(const uint2*)sp;
            s[0] = bf16x2_lo_f32(sv.x); s[1] = bf16x2_hi_f32(sv.x);
            s[2] = bf16x2_lo_f32(sv.y); s[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s[i] = __bfloat162float(sp[i]);
        }
    } else {
        const float* sp = (const float*)state + idx;
        if constexpr (npt == 4u) {
            const float4 sv = *(const float4*)sp;
            s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s[i] = sp[i];
        }
    }

    for (uint32_t step = 0u; step < n_commit; ++step) {
        const uint32_t t = (uint32_t)tvst->commit_rows[step];
        const float decay = rec_decay[((uint64_t)g * DFLASH2_MAX_TREE + t) * Hv + h];
        const float delta = rec_delta[(((uint64_t)g * DFLASH2_MAX_TREE + t) * Hv + h) * D + dv];
        const float* kp   = rec_k + (((uint64_t)g * DFLASH2_MAX_TREE + t) * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            s[0] = fmaf(kv.x, delta, __fmul_rn(s[0], decay));
            s[1] = fmaf(kv.y, delta, __fmul_rn(s[1], decay));
            s[2] = fmaf(kv.z, delta, __fmul_rn(s[2], decay));
            s[3] = fmaf(kv.w, delta, __fmul_rn(s[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s[i] = fmaf(kp[i], delta, __fmul_rn(s[i], decay));
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) s[i] = __bfloat162float(__float2bfloat16_rn(s[i]));
        }
    }

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = (__nv_bfloat16*)state + idx;
        if constexpr (npt == 4u) {
            *(uint2*)sp = pack_bf16x4(make_float4(s[0], s[1], s[2], s[3]));
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = __float2bfloat16_rn(s[i]);
        }
    } else {
        float* sp = (float*)state + idx;
        if constexpr (npt == 4u) {
            *(float4*)sp = make_float4(s[0], s[1], s[2], s[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < npt; ++i) sp[i] = s[i];
        }
    }
}

/* Sprint 32C: 2D float4 vectorized tree conv/PLE history commit (+16.8%, 0 divisions, 100% bit-exact!) */
__global__ void __launch_bounds__(256)
dflash2_tree_commit_conv_ple_v2_kernel(
    float* const* __restrict__ gdn_hist_ptrs,
    const float* __restrict__ gdn_saved_raw, /* [num_gdn_layers, DFLASH2_MAX_TREE, conv_dim] */
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_hist_frames,
    float* __restrict__ ple_hist,
    const float* __restrict__ ple_saved_normed, /* [DFLASH2_MAX_TREE, hc_dim] */
    uint32_t hc_dim,
    uint32_t ple_hist_frames,
    int32_t* __restrict__ ple_prev,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t ple_ngram_size)
{
    const uint32_t n_commit = tvst->n_acc + 1u;
    const uint32_t g  = blockIdx.y;
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;

    if (g < num_gdn_layers) {
        const uint32_t conv_dim4 = conv_dim >> 2;
        if (c4 < conv_dim4) {
            float4* hist4 = reinterpret_cast<float4*>(gdn_hist_ptrs[g]);
            const float4* raw4 = reinterpret_cast<const float4*>(
                gdn_saved_raw + (uint64_t)g * DFLASH2_MAX_TREE * conv_dim);
            for (uint32_t j = 0u; j < lin_hist_frames; ++j) {
                const uint32_t back = (lin_hist_frames - 1u) - j;
                hist4[(uint64_t)j * conv_dim4 + c4] =
                    (back < n_commit)
                        ? raw4[(uint64_t)tvst->commit_rows[n_commit - 1u - back] * conv_dim4 + c4]
                        : hist4[(uint64_t)(j + n_commit) * conv_dim4 + c4];
            }
        }
    } else if (g == num_gdn_layers) {
        if (ple_hist && ple_saved_normed && ple_hist_frames > 0u) {
            const uint32_t hc_dim4 = hc_dim >> 2;
            if (c4 < hc_dim4) {
                float4* ph4 = reinterpret_cast<float4*>(ple_hist);
                const float4* ps4 = reinterpret_cast<const float4*>(ple_saved_normed);
                for (uint32_t j = 0u; j < ple_hist_frames; ++j) {
                    const uint32_t back = (ple_hist_frames - 1u) - j;
                    ph4[(uint64_t)j * hc_dim4 + c4] =
                        (back < n_commit)
                            ? ps4[(uint64_t)tvst->commit_rows[n_commit - 1u - back] * hc_dim4 + c4]
                            : ph4[(uint64_t)(j + n_commit) * hc_dim4 + c4];
                }
            }
        }
        __shared__ int32_t s_tmp[8];
        if (blockIdx.x == 0u && threadIdx.x == 0u && ple_prev && ple_ngram_size > 0u) {
            for (uint32_t s = 0u; s < ple_ngram_size; ++s) {
                s_tmp[s] = (s < n_commit)
                    ? tvst->vtoks[tvst->commit_rows[n_commit - 1u - s]]
                    : ple_prev[s - n_commit];
            }
            for (uint32_t s = 0u; s < ple_ngram_size; ++s) ple_prev[s] = s_tmp[s];
        }
    }
}

__global__ void __launch_bounds__(256)
dflash2_tree_commit_conv_ple_kernel(
    float* const* __restrict__ gdn_hist_ptrs,
    const float* __restrict__ gdn_saved_raw, /* [num_gdn_layers, DFLASH2_MAX_TREE, conv_dim] */
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_hist_frames,
    float* __restrict__ ple_hist,
    const float* __restrict__ ple_saved_normed, /* [DFLASH2_MAX_TREE, hc_dim] */
    uint32_t hc_dim,
    uint32_t ple_hist_frames,
    int32_t* __restrict__ ple_prev,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t ple_ngram_size)
{
    const uint32_t n_commit = tvst->n_acc + 1u;
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    const uint64_t total_gdn_c = (uint64_t)num_gdn_layers * conv_dim;
    for (uint64_t i = tid; i < total_gdn_c; i += stride) {
        const uint32_t g = (uint32_t)(i / conv_dim);
        const uint32_t c = (uint32_t)(i % conv_dim);
        float* hist = gdn_hist_ptrs[g];
        const float* raw = gdn_saved_raw + (uint64_t)g * DFLASH2_MAX_TREE * conv_dim;
        for (uint32_t j = 0u; j < lin_hist_frames; ++j) {
            const uint32_t back = (lin_hist_frames - 1u) - j;
            hist[(uint64_t)j * conv_dim + c] =
                (back < n_commit) ? raw[(uint64_t)tvst->commit_rows[n_commit - 1u - back] * conv_dim + c]
                                  : hist[(uint64_t)(j + n_commit) * conv_dim + c];
        }
    }

    if (ple_hist && ple_saved_normed && ple_hist_frames > 0u) {
        for (uint64_t c = tid; c < (uint64_t)hc_dim; c += stride) {
            for (uint32_t j = 0u; j < ple_hist_frames; ++j) {
                const uint32_t back = (ple_hist_frames - 1u) - j;
                ple_hist[(uint64_t)j * hc_dim + c] =
                    (back < n_commit) ? ple_saved_normed[(uint64_t)tvst->commit_rows[n_commit - 1u - back] * hc_dim + c]
                                      : ple_hist[(uint64_t)(j + n_commit) * hc_dim + c];
            }
        }
    }

    __shared__ int32_t s_tmp[8];
    if (tid == 0u && ple_prev && ple_ngram_size > 0u) {
        for (uint32_t s = 0u; s < ple_ngram_size; ++s) {
            s_tmp[s] = (s < n_commit) ? tvst->vtoks[tvst->commit_rows[n_commit - 1u - s]] : ple_prev[s - n_commit];
        }
        for (uint32_t s = 0u; s < ple_ngram_size; ++s) ple_prev[s] = s_tmp[s];
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(256)
dflash2_tree_qsa_commit_kv_kernel(
    DFlash2QsaTreeCommitArgs a,
    const DFlash2TreeVerifyState* __restrict__ tvst)
{
    const uint32_t q  = blockIdx.x; /* QSA layer index [0..num_qsa-1] */
    const uint32_t d  = blockIdx.y; /* accepted step [0..n_acc] */
    if (q >= a.num_qsa || d > tvst->n_acc) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t row = (uint32_t)tvst->commit_rows[d];
    const uint32_t pos = tvst->pos0 + d;

    const uint32_t Hkv = a.Hkv;
    const uint32_t D   = a.D;
    const uint32_t phys_pos    = df2_kv_phys_pos(a.page_table, pos);
    const uint64_t layer_slots = (uint64_t)DFLASH2_MAX_TREE * Hkv;
    const uint64_t src_slot0   = (uint64_t)q * layer_slots + (uint64_t)row * Hkv;
    const uint64_t dst_slot0   = (uint64_t)phys_pos * Hkv;

    if constexpr (KV_MODE == 2) {
        const uint32_t row_b = D >> 1;
        const uint32_t total_b = Hkv * row_b;
        const uint8_t* sk = (const uint8_t*)a.tree_k + src_slot0 * row_b;
        const uint8_t* sv = (const uint8_t*)a.tree_v + src_slot0 * row_b;
        uint8_t*       dk = (uint8_t*)a.k_caches[q]  + dst_slot0 * row_b;
        uint8_t*       dv = (uint8_t*)a.v_caches[q]  + dst_slot0 * row_b;
        for (uint32_t i = tid; i < total_b; i += 256u) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        const uint32_t n_blks = Hkv * (D >> 4);
        if (tid < n_blks) {
            a.k_bscales[q][dst_slot0 * (D >> 4) + tid] = a.tree_kbs[src_slot0 * (D >> 4) + tid];
            a.v_bscales[q][dst_slot0 * (D >> 4) + tid] = a.tree_vbs[src_slot0 * (D >> 4) + tid];
        }
        if (tid < Hkv) {
            a.k_scales[q][dst_slot0 + tid] = a.tree_ks[src_slot0 + tid];
            a.v_scales[q][dst_slot0 + tid] = a.tree_vs[src_slot0 + tid];
        }
    } else if constexpr (KV_MODE == 1) {
        const uint32_t total_b = Hkv * D;
        const uint8_t* sk = (const uint8_t*)a.tree_k + src_slot0 * D;
        const uint8_t* sv = (const uint8_t*)a.tree_v + src_slot0 * D;
        uint8_t*       dk = (uint8_t*)a.k_caches[q]  + dst_slot0 * D;
        uint8_t*       dv = (uint8_t*)a.v_caches[q]  + dst_slot0 * D;
        for (uint32_t i = tid; i < total_b; i += 256u) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
        if (tid < Hkv) {
            a.k_scales[q][dst_slot0 + tid] = a.tree_ks[src_slot0 + tid];
            a.v_scales[q][dst_slot0 + tid] = a.tree_vs[src_slot0 + tid];
        }
    } else {
        const uint32_t total_h = Hkv * D;
        const __half* sk = (const __half*)a.tree_k + src_slot0 * D;
        const __half* sv = (const __half*)a.tree_v + src_slot0 * D;
        __half*       dk = (__half*)a.k_caches[q]  + dst_slot0 * D;
        __half*       dv = (__half*)a.v_caches[q]  + dst_slot0 * D;
        for (uint32_t i = tid; i < total_h; i += 256u) {
            dk[i] = sk[i];
            dv[i] = sv[i];
        }
    }

    if (tid < a.Di) {
        const uint32_t ring_pos = pos & a.ik_ring_mask;
        a.ik_caches[q][(uint64_t)ring_pos * a.Di + tid] =
            a.tree_ik[((uint64_t)q * DFLASH2_MAX_TREE + row) * a.Di + tid];
    }
}

template <bool IDX_FP8>
__global__ void __launch_bounds__(32)
dflash2_tree_qsa_commit_bk_kernel(
    float* const* __restrict__ ik_caches,
    void* const* __restrict__ block_keys,
    float* const* __restrict__ block_scales,
    const float* const* __restrict__ idx_k_norms,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t num_qsa, uint32_t Di, uint32_t ratio, uint32_t ik_ring_mask,
    float rms_norm_eps, RopeArgs rope,
    const int32_t* __restrict__ page_table = nullptr)
{
    const uint32_t q = blockIdx.x;
    const uint32_t d = blockIdx.y;
    if (q >= num_qsa || d > tvst->n_acc) return;
    const uint32_t pos = tvst->pos0 + d;
    if (((pos + 1u) % ratio) != 0u) return;

    const uint32_t b = (pos + 1u) / ratio - 1u;
    const uint32_t phys_b = df2_bk_phys_idx(page_table, b, ratio);
    const uint32_t lane = threadIdx.x;
    const float* ik = ik_caches[q];
    const float* gamma = idx_k_norms[q];
    __shared__ float row[128];

    float ss = 0.0f;
    for (uint32_t i = lane; i < Di; i += 32u) {
        float acc = 0.0f;
        for (uint32_t tt = 0u; tt < ratio; ++tt) {
            const uint32_t rp_idx = (b * ratio + tt) & ik_ring_mask;
            acc += ik[(uint64_t)rp_idx * Di + i];
        }
        const float m = acc / (float)ratio;
        row[i] = m;
        ss += m * m;
    }
    const float inv = rsqrtf(warp_sum(ss) / (float)Di + rms_norm_eps);
    for (uint32_t i = lane; i < Di; i += 32u) row[i] = row[i] * inv * gamma[i];
    __syncwarp();
    apply_rope_warp(row, (uint32_t)((int32_t)(b * ratio) + tvst->rope_delta), rope);

    if constexpr (IDX_FP8) {
        float mx = 0.0f;
        for (uint32_t i = lane; i < Di; i += 32u) mx = fmaxf(mx, fabsf(row[i]));
        const float sc = fmaxf(warp_max(mx) * (1.0f / 448.0f), 1e-30f);
        const float inv_s = 1.0f / sc;
        if (lane == 0u) block_scales[q][phys_b] = sc;
        uint8_t* dst = (uint8_t*)block_keys[q] + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = dev_float_to_e4m3_rn(row[i] * inv_s);
    } else {
        __half* dst = (__half*)block_keys[q] + (uint64_t)phys_b * Di;
        for (uint32_t i = lane; i < Di; i += 32u) dst[i] = __float2half_rn(row[i]);
    }
}

__global__ void __launch_bounds__(256)
dflash2_gather_tree_taps_kernel(
    __nv_bfloat16* __restrict__ dst_compact,
    const __nv_bfloat16* __restrict__ src_taps,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t row_elems)
{
    const uint32_t d = blockIdx.x;
    const uint32_t n_commit = tvst->n_acc + 1u;
    const uint32_t src_row = (d < n_commit) ? (uint32_t)tvst->commit_rows[d] : 0u;
    const uint32_t n_u4 = row_elems >> 3;
    const uint4* src = (const uint4*)(src_taps + (uint64_t)src_row * row_elems);
    uint4*       dst = (uint4*)(dst_compact + (uint64_t)d * row_elems);
    for (uint32_t i = threadIdx.x; i < n_u4; i += 256u) {
        dst[i] = src[i];
    }
    df2_pdl_trigger();
}

__global__ void __launch_bounds__(128)
dflash2_neox_rope_tree_devpos_kernel(
    __nv_bfloat16* __restrict__ k,
    uint32_t kv_heads, uint32_t head_dim,
    const DFlash2TreeVerifyState* __restrict__ tvst, DFlash2RopeArgs rope)
{
    const uint32_t row = blockIdx.x;
    if (row > tvst->n_acc) return;
    const uint32_t kh   = blockIdx.y;
    const uint32_t half = head_dim >> 1;
    const uint32_t i    = threadIdx.x;
    if (i >= half) return;

    const int64_t pos   = (int64_t)tvst->pos0 + (int64_t)row;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);

    __nv_bfloat16* ptr = k + ((uint64_t)row * kv_heads + kh) * head_dim;
    const float x0 = __bfloat162float(ptr[i]);
    const float x1 = __bfloat162float(ptr[i + half]);
    ptr[i]        = __float2bfloat16_rn(x0 * cs - x1 * sn);
    ptr[i + half] = __float2bfloat16_rn(x0 * sn + x1 * cs);
}

/* Single-launch 5-layer fused Split KV + K RMSNorm + NeoX RoPE + Ring Store (head_dim == 128, grid.z = num_layers).
 * Passes per-layer pointers by value (zero extra device allocs) and supports PDL chaining! */
struct DFlash2MultiLayerKvRingArgs {
    const __nv_bfloat16* k_norm[DFLASH2_MAX_LAYERS];
    __nv_bfloat16*       k_ring[DFLASH2_MAX_LAYERS];
    __nv_bfloat16*       v_ring[DFLASH2_MAX_LAYERS];
};

template <int POS_MODE> /* 0=host start_pos, 1=DFlash2VerifyState*, 2=DFlash2TreeVerifyState* */
__global__ void __launch_bounds__(64)
dflash2_kv_split_norm_rope_store_multi_kernel(
    const __nv_bfloat16* __restrict__ ctx_kv_all, /* [num_layers, layer_rows, 2 * kv_dim] */
    DFlash2MultiLayerKvRingArgs args,
    const DFlash2VerifyState* __restrict__ vst,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    int64_t host_start_pos,
    uint32_t layer_rows,
    uint32_t kv_heads, uint32_t ring_slots, float eps, DFlash2RopeArgs rope)
{
    const uint32_t row  = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t l    = blockIdx.z;
    const uint32_t i    = threadIdx.x; /* 0..63 */
    const uint32_t warp = i >> 5;
    const uint32_t lane = i & 31u;
    const uint32_t kv_dim = kv_heads * 128u;

    const __nv_bfloat16* k_norm_w = args.k_norm[l];
    const float nw0 = __bfloat162float(k_norm_w[i]);
    const float nw1 = __bfloat162float(k_norm_w[i + 64u]);

    df2_pdl_wait();
    int64_t base_pos = host_start_pos;
    if constexpr (POS_MODE == 1) {
        if (row > vst->n_acc) { df2_pdl_trigger(); return; }
        base_pos = (int64_t)vst->pos0;
    } else if constexpr (POS_MODE == 2) {
        if (row > tvst->n_acc) { df2_pdl_trigger(); return; }
        base_pos = (int64_t)tvst->pos0;
    }

    const __nv_bfloat16* ctx_kv = ctx_kv_all + ((uint64_t)l * layer_rows + row) * (2u * kv_dim);
    const __nv_bfloat16* k_src  = ctx_kv + (uint64_t)kh * 128u;
    const __nv_bfloat16* v_src  = ctx_kv + kv_dim + (uint64_t)kh * 128u;

    const float v0 = __bfloat162float(k_src[i]);
    const float v1 = __bfloat162float(k_src[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * nw0));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * nw1));

    const int64_t pos   = base_pos + (int64_t)row;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);

    const int64_t slot = pos % (int64_t)ring_slots;
    __nv_bfloat16* k_dst = args.k_ring[l] + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    __nv_bfloat16* v_dst = args.v_ring[l] + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    df2_pdl_trigger();
    k_dst[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    k_dst[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
    v_dst[i]       = v_src[i];
    v_dst[i + 64u] = v_src[i + 64u];
}

/* Track 37C: Fused multi-layer Split KV + K RMSNorm + NeoX RoPE + Multi-Session Ring Store for batched B=2..4 commit
 * (head_dim == 128, zero PDL, zero intermediate d_k/d_v traffic; replaces 20 kernels -> 1 kernel per commit!). */
__global__ void __launch_bounds__(64)
dflash2_kv_split_norm_rope_store_batch_multi_kernel(
    const __nv_bfloat16* __restrict__ ctx_kv_all, /* [chunk_layers, T, 2 * kv_dim] */
    DFlash2MultiLayerKvRingArgs args,
    const DFlash2BatchVerifyState* __restrict__ bvst,
    size_t session_kv_ring_elems,
    uint32_t layer_base,
    uint32_t B,
    uint32_t T,
    uint32_t kv_heads,
    uint32_t ring_slots,
    float eps,
    DFlash2RopeArgs rope)
{
    const uint32_t row   = blockIdx.x; /* d * B + s */
    const uint32_t kh    = blockIdx.y;
    const uint32_t lc    = blockIdx.z;
    const uint32_t l     = layer_base + lc;
    const uint32_t i     = threadIdx.x; /* 0..63 */
    const uint32_t warp  = i >> 5;
    const uint32_t lane  = i & 31u;
    const uint32_t kv_dim = kv_heads * 128u;

    const uint32_t d = row / B;
    const uint32_t s = row - d * B;
    if (d > bvst->n_acc[s]) return;

    const __nv_bfloat16* k_norm_w = args.k_norm[l];
    const float nw0 = __bfloat162float(k_norm_w[i]);
    const float nw1 = __bfloat162float(k_norm_w[i + 64u]);

    const __nv_bfloat16* ctx_kv = ctx_kv_all + ((uint64_t)lc * T + row) * (2u * kv_dim);
    const __nv_bfloat16* k_src  = ctx_kv + (uint64_t)kh * 128u;
    const __nv_bfloat16* v_src  = ctx_kv + kv_dim + (uint64_t)kh * 128u;

    const float v0 = __bfloat162float(k_src[i]);
    const float v1 = __bfloat162float(k_src[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * nw0));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * nw1));

    const uint32_t pos   = bvst->pos0[s] + d;
    float sn, cs;
    df2_rope_sincos((int64_t)pos, rope.freq[i], sn, cs);

    const uint32_t slot = ((ring_slots & (ring_slots - 1u)) == 0u) ? (pos & (ring_slots - 1u)) : (pos % ring_slots);
    const uint64_t dst_off = (uint64_t)s * session_kv_ring_elems + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    __nv_bfloat16* k_dst = args.k_ring[l] + dst_off;
    __nv_bfloat16* v_dst = args.v_ring[l] + dst_off;
    k_dst[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    k_dst[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
    v_dst[i]       = v_src[i];
    v_dst[i + 64u] = v_src[i + 64u];
}

/* Fused Split KV + K RMSNorm + NeoX RoPE + Ring Store for tree commit (head_dim == 128):
 * replaces 4 kernels/layer (20 launches -> 5 launches per cycle) with zero intermediate d_k/d_v DRAM traffic! */
__global__ void __launch_bounds__(64)
dflash2_kv_split_norm_rope_store_tree_devpos_kernel(
    const __nv_bfloat16* __restrict__ ctx_kv,   /* [blk, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_w, /* [128] */
    __nv_bfloat16* __restrict__ k_ring,         /* [ring_slots, kv_dim] */
    __nv_bfloat16* __restrict__ v_ring,         /* [ring_slots, kv_dim] */
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t kv_heads, uint32_t ring_slots, float eps, DFlash2RopeArgs rope)
{
    const uint32_t row = blockIdx.x;
    if (row > tvst->n_acc) return;
    const uint32_t kh   = blockIdx.y;
    const uint32_t i    = threadIdx.x; /* 0..63 */
    const uint32_t warp = i >> 5;
    const uint32_t lane = i & 31u;
    const uint32_t kv_dim = kv_heads * 128u;

    const __nv_bfloat16* k_src = ctx_kv + (uint64_t)row * (2u * kv_dim) + (uint64_t)kh * 128u;
    const __nv_bfloat16* v_src = ctx_kv + (uint64_t)row * (2u * kv_dim) + kv_dim + (uint64_t)kh * 128u;

    const float v0 = __bfloat162float(k_src[i]);
    const float v1 = __bfloat162float(k_src[i + 64u]);
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    __shared__ float s_w[2];
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv * __bfloat162float(k_norm_w[i])));
    const float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv * __bfloat162float(k_norm_w[i + 64u])));

    const int64_t pos   = (int64_t)tvst->pos0 + (int64_t)row;
    float sn, cs;
    df2_rope_sincos(pos, rope.freq[i], sn, cs);

    const int64_t slot = pos % (int64_t)ring_slots;
    __nv_bfloat16* k_dst = k_ring + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    __nv_bfloat16* v_dst = v_ring + (uint64_t)slot * kv_dim + (uint64_t)kh * 128u;
    k_dst[i]       = __float2bfloat16_rn(x0 * cs - x1 * sn);
    k_dst[i + 64u] = __float2bfloat16_rn(x0 * sn + x1 * cs);
    v_dst[i]       = v_src[i];
    v_dst[i + 64u] = v_src[i + 64u];
}

__global__ void __launch_bounds__(256)
dflash2_store_ring_kv_tree_devpos_kernel(
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ k_ring,
    __nv_bfloat16* __restrict__ v_ring,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    uint32_t ring_slots, uint32_t kv_dim)
{
    const uint32_t row = blockIdx.x;
    if (row > tvst->n_acc) return;
    const uint32_t col = blockIdx.y * 256u + threadIdx.x;
    if (col >= kv_dim) return;
    const int64_t slot = ((int64_t)tvst->pos0 + (int64_t)row) % (int64_t)ring_slots;
    const uint64_t src = (uint64_t)row * kv_dim + col;
    const uint64_t dst = (uint64_t)slot * kv_dim + col;
    k_ring[dst] = k[src];
    v_ring[dst] = v[src];
}

__global__ void __launch_bounds__(32)
dflash2_set_params_from_tvst_kernel(
    DFlash2DeviceParams* __restrict__ params,
    const DFlash2TreeVerifyState* __restrict__ tvst,
    int32_t mask_token, uint32_t block_size,
    int32_t* __restrict__ supp_ids0,
    uint32_t* __restrict__ supp_meta0,
    uint32_t shortlist_vocab,
    uint32_t full_vocab,
    uint32_t chain_allowed = 0u,
    DFlash2DraftSampleCfg* __restrict__ lev_cfg = nullptr,
    uint32_t chain3_allowed = 0u)
{
    const uint32_t tid = threadIdx.x;
    df2_pdl_wait();
    if (tid == 0u) {
        params->block_ids[0]   = tvst->bonus_tok;
        params->prefix_len     = (int64_t)tvst->pos0 + (int64_t)tvst->n_acc + 1;
        params->chain_allowed  = chain_allowed;
        /* Skip Step-3 IF gate whenever caller's active tree_T_max cap cannot verify T > 16! */
        const bool tcap_ok     = (tvst->tree_T_max_cap == 0u || tvst->tree_T_max_cap > 16u);
        params->chain3_allowed = (chain3_allowed != 0u && tcap_ok) ? 1u : 0u;
        if (lev_cfg != nullptr) lev_cfg->active = 0u;
    } else if (tid < block_size) {
        params->block_ids[tid] = mask_token;
    }
    if (supp_ids0 != nullptr && supp_meta0 != nullptr &&
        shortlist_vocab > 0u && shortlist_vocab < full_vocab) {
        const uint32_t n_commit = min(tvst->n_acc + 1u, DFLASH2_MAX_TREE);
        for (uint32_t i = 0u; i < n_commit; ++i) {
            df2_supp_observe_one_warp(
                tvst->accepted_tokens[i], supp_ids0, supp_meta0, shortlist_vocab, full_vocab, true);
        }
        if (tid == 0u) params->active_vocab = supp_meta0[2];
    } else if (tid == 0u) {
        params->active_vocab = full_vocab;
    }
}

/* ============================================================================
 * Lossless Leviathan Sampled Target Verify Kernel Suite (SM121, ZERO PDL, STACK:0 LOCAL:0)
 *   - Supports BOTH exact compact Top-Kd (Kd<=20) draft proposal q_j AND exact point-mass fallback.
 *   - 1-pass Top-20 fast path (top_k in [2..20] + greedy): 1 DRAM pass over d_logits.
 *   - Full-vocab radix fallback (top_k == 0 or top_k > 20): exact streaming 248K Gumbel-Max
 *     over max(0, p_target(v) - q_j(v)) with 2-word 64-bit register bloom filter.
 *   - Standard serialized launches only (NO PDL on SM121).
 * ============================================================================ */

static constexpr uint32_t DF2_SAMP_THREADS  = 256u;
static constexpr uint32_t DF2_SAMP_WARPS    = DF2_SAMP_THREADS / 32u;
static constexpr double   DF2_MASS_ONE_F64  = 1099511627776.0; /* 2^40 */
static constexpr uint32_t DF2_TOP20_MAX_K   = 20u;
static constexpr uint32_t DF2_TOP20_K1_MAX  = DF2_TOP20_MAX_K + 1u;

static __device__ __forceinline__ uint32_t df2_float_order_key(float x) {
    if (isnan(x)) x = -CUDART_INF_F;
    const uint32_t u = __float_as_uint(x);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

static __device__ __forceinline__ uint32_t df2_radix_pass_mask(int shift) {
    return (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
}

static __device__ __forceinline__ unsigned long long df2_fixed_mass_u64(float p) {
    if (p <= 0.0f || isnan(p)) return 0ULL;
    const double scaled = (double)p * DF2_MASS_ONE_F64;
    return (scaled >= (double)(1ULL << 62)) ? (1ULL << 62) : (unsigned long long)scaled;
}

static __host__ __device__ __forceinline__ bool df2_row_top20_hd(const SamplingRowParams& p, uint32_t vocab) {
    return !df2_sampling_is_greedy(p) && (p.top_k >= 2u) && (p.top_k <= DF2_TOP20_MAX_K) && (p.top_k < vocab);
}

static __host__ __device__ __forceinline__ bool df2_row_fast_eligible_hd(const SamplingRowParams& p, uint32_t vocab) {
    return df2_sampling_is_greedy(p) || df2_row_top20_hd(p, vocab);
}

static __device__ __forceinline__ bool df2_row_topk(const SamplingRowParams& p, uint32_t vocab) {
    return !df2_sampling_is_greedy(p) && (p.top_k > 1u) && (p.top_k < vocab);
}

static __device__ __forceinline__ bool df2_row_minp(const SamplingRowParams& p) {
    return !df2_sampling_is_greedy(p) && isfinite(p.min_p) && (p.min_p > 0.0f) && (p.min_p < 1.0f);
}

static __device__ __forceinline__ bool df2_row_topp(const SamplingRowParams& p) {
    return !df2_sampling_is_greedy(p) && isfinite(p.top_p) && (p.top_p > 0.0f) && (p.top_p < 1.0f);
}

static __device__ __forceinline__ float df2_centered_scaled_logit(float x, float xmax, float temp) {
    const float diff = x - xmax;
    if (diff == 0.0f) return 0.0f;
    return diff / temp;
}

static __device__ __forceinline__ bool df2_better_pair(float v, int32_t idx, float bv, int32_t bi) {
    return (v > bv) || (v == bv && idx < bi);
}

static __device__ __forceinline__ void df2_update_best_pair(float v, int32_t idx, float& bv, int32_t& bi) {
    if (df2_better_pair(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
    }
}

static __device__ __forceinline__ void df2_warp_argmax_pair(float& v, int32_t& idx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, o);
        df2_update_best_pair(ov, oi, v, idx);
    }
}

static __device__ __forceinline__ double df2_warp_sum_f64(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

static __device__ __forceinline__ uint32_t df2_warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

static __device__ __forceinline__ unsigned long long df2_pack_val_id(float v, int32_t id) {
    return ((unsigned long long)__float_as_uint(v)) |
           (((unsigned long long)(uint32_t)id) << 32);
}

static __device__ __forceinline__ void df2_unpack_val_id(unsigned long long pk, float& v, int32_t& id) {
    v  = __uint_as_float((uint32_t)(pk & 0xFFFFFFFFULL));
    id = (int32_t)(uint32_t)(pk >> 32);
}

static __device__ __forceinline__ int32_t df2_get_row_draft_token(
    uint32_t r, const int32_t* d_vtoks, uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base)
{
    const uint32_t gr = r + spec_row_base;
    if (d_vtoks != nullptr && spec_B > 0u && gr < spec_B * spec_kd) {
        return d_vtoks[gr + spec_B];
    }
    return -1;
}

static __device__ __forceinline__ const DFlash2DraftDist* df2_get_row_draft_dist(
    uint32_t r, int32_t dtok, const DFlash2DraftDist* d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base, uint32_t draft_dist_sess_mask)
{
    if (d_draft_dists == nullptr || dtok < 0 || spec_B == 0u) return nullptr;
    const uint32_t gr   = r + spec_row_base;
    const uint32_t step = gr / spec_B;
    const uint32_t sess = gr - step * spec_B;
    if (step >= spec_kd || step >= DFLASH2_MAX_DRAFT_DISTS || sess >= DFLASH2_MAX_BATCH) return nullptr;
    if (((draft_dist_sess_mask >> sess) & 1u) == 0u) return nullptr;
    const DFlash2DraftDist* qp = d_draft_dists + (size_t)sess * DFLASH2_MAX_DRAFT_DISTS + step;
    if (qp->k_eff == 0u || qp->k_eff > DFLASH2_LEVIATHAN_MAX_K) return nullptr;
    if (qp->chosen_tok != dtok || !(qp->chosen_prob > 0.0f)) return nullptr;
    return qp;
}

struct Df2PresenceCtx {
    float           pen;
    const uint32_t* pbits;
    const int32_t*  vtoks_ptr;
    uint32_t        meta; /* (step_k << 16) | (spec_B << 8) | lane_i when step_k > 0u, else 0u */

    __device__ __forceinline__ static Df2PresenceCtx make(
        const SamplingRowParams& p,
        uint32_t r,
        const int32_t* __restrict__ d_vtoks,
        uint32_t spec_B,
        uint32_t spec_row_base,
        const uint32_t* __restrict__ d_presence_bits,
        uint32_t presence_words)
    {
        Df2PresenceCtx c;
        c.vtoks_ptr = nullptr;
        c.meta      = 0u;
        if (d_presence_bits != nullptr && presence_words > 0u &&
            p.presence_slot < MAX_BATCH_SESSIONS &&
            isfinite(p.presence_penalty) && p.presence_penalty != 0.0f) {
            c.pen   = p.presence_penalty;
            c.pbits = d_presence_bits + (size_t)p.presence_slot * presence_words;
            if (d_vtoks != nullptr && spec_B > 0u) {
                const uint32_t gr     = r + spec_row_base;
                const uint32_t step_k = gr / spec_B;
                const uint32_t lane_i = gr - step_k * spec_B;
                if (step_k > 0u) {
                    c.vtoks_ptr = d_vtoks;
                    c.meta      = (step_k << 16) | ((spec_B & 0xFFu) << 8) | (lane_i & 0xFFu);
                }
            }
        } else {
            c.pen   = 0.0f;
            c.pbits = nullptr;
        }
        return c;
    }

    __device__ __forceinline__ bool in_prefix(int32_t iv) const {
        if (meta == 0u) return false;
        const uint32_t sk = meta >> 16;
        const uint32_t sb = (meta >> 8) & 0xFFu;
        const uint32_t li = meta & 0xFFu;
        for (uint32_t s = 1u; s <= sk; ++s) {
            if (vtoks_ptr[s * sb + li] == iv) return true;
        }
        return false;
    }

    __device__ __forceinline__ float apply_scalar(float x, uint32_t v) const {
        if (pen == 0.0f || !isfinite(x)) return x;
        bool seen = ((pbits[v >> 5] >> (v & 31u)) & 1u) != 0u;
        if (!seen) seen = in_prefix((int32_t)v);
        return seen ? (x - pen) : x;
    }

    __device__ __forceinline__ float apply_with_word(float x, uint32_t v, uint32_t word) const {
        if (!isfinite(x)) return x;
        bool seen = ((word >> (v & 31u)) & 1u) != 0u;
        if (!seen) seen = in_prefix((int32_t)v);
        return seen ? (x - pen) : x;
    }
};

struct Df2SamplerReduce {
    float   f[DF2_SAMP_WARPS];
    int32_t i[DF2_SAMP_WARPS];
};

struct Df2SamplerReduceF64 {
    double   d[DF2_SAMP_WARPS];
    uint32_t u[DF2_SAMP_WARPS];
};

static __device__ __forceinline__ float df2_block_reduce_sum(float v, Df2SamplerReduce& red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red.f[threadIdx.x >> 5] = v;
    __syncthreads();
    float out = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < DF2_SAMP_WARPS; ++w) out += red.f[w];
    return out;
}

static __device__ __forceinline__ void df2_block_reduce_sum_f64_and_or(
    double v, uint32_t flag, Df2SamplerReduceF64& red, double& out_sum, uint32_t& out_or)
{
    v = df2_warp_sum_f64(v);
    const uint32_t wf = (__any_sync(0xFFFFFFFFu, flag != 0u) != 0) ? 1u : 0u;
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) {
        red.d[threadIdx.x >> 5] = v;
        red.u[threadIdx.x >> 5] = wf;
    }
    __syncthreads();
    double s = 0.0;
    uint32_t o = 0u;
    #pragma unroll
    for (uint32_t w = 0u; w < DF2_SAMP_WARPS; ++w) {
        s += red.d[w];
        o |= red.u[w];
    }
    out_sum = s;
    out_or  = o;
}

template <typename T>
static __device__ __forceinline__ void df2_radix_run_add(uint32_t bin, T delta, T* h, uint32_t& run_bin, T& run) {
    if (bin != run_bin) {
        if (run != T{0}) atomicAdd(&h[run_bin], run);
        run_bin = bin;
        run = T{0};
    }
    run += delta;
}

template <typename Fn>
static __device__ __forceinline__ void df2_for_each_vocab_part(
    const float* __restrict__ row, uint32_t vocab, uint32_t parts, uint32_t part_id,
    const Df2PresenceCtx& pctx, Fn&& fn)
{
    if (pctx.pen == 0.0f) {
        if ((((uintptr_t)row) & 15u) == 0u) {
            const float4* row4 = (const float4*)row;
            const uint32_t v4 = vocab >> 2;
            const uint32_t chunk4 = (v4 + parts - 1u) / parts;
            const uint32_t q0 = part_id * chunk4;
            const uint32_t q1 = min(v4, q0 + chunk4);
            for (uint32_t q = q0 + threadIdx.x; q < q1; q += DF2_SAMP_THREADS) {
                const float4 f = row4[q];
                const uint32_t base = q << 2;
                fn(f.x, base + 0u);
                fn(f.y, base + 1u);
                fn(f.z, base + 2u);
                fn(f.w, base + 3u);
            }
            if (part_id == parts - 1u) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                if (tv < vocab) fn(row[tv], tv);
            }
        } else {
            const uint32_t chunk = (vocab + parts - 1u) / parts;
            const uint32_t v0 = part_id * chunk;
            const uint32_t v1 = min(vocab, v0 + chunk);
            for (uint32_t v = v0 + threadIdx.x; v < v1; v += DF2_SAMP_THREADS) {
                fn(row[v], v);
            }
        }
    } else {
        if ((((uintptr_t)row) & 15u) == 0u) {
            const float4* row4 = (const float4*)row;
            const uint32_t v4 = vocab >> 2;
            const uint32_t chunk4 = (v4 + parts - 1u) / parts;
            const uint32_t q0 = part_id * chunk4;
            const uint32_t q1 = min(v4, q0 + chunk4);
            for (uint32_t q = q0 + threadIdx.x; q < q1; q += DF2_SAMP_THREADS) {
                const float4 f = row4[q];
                const uint32_t base = q << 2;
                const uint32_t word = pctx.pbits[base >> 5];
                fn(pctx.apply_with_word(f.x, base + 0u, word), base + 0u);
                fn(pctx.apply_with_word(f.y, base + 1u, word), base + 1u);
                fn(pctx.apply_with_word(f.z, base + 2u, word), base + 2u);
                fn(pctx.apply_with_word(f.w, base + 3u, word), base + 3u);
            }
            if (part_id == parts - 1u) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                if (tv < vocab) fn(pctx.apply_scalar(row[tv], tv), tv);
            }
        } else {
            const uint32_t chunk = (vocab + parts - 1u) / parts;
            const uint32_t v0 = part_id * chunk;
            const uint32_t v1 = min(vocab, v0 + chunk);
            for (uint32_t v = v0 + threadIdx.x; v < v1; v += DF2_SAMP_THREADS) {
                fn(pctx.apply_scalar(row[v], v), v);
            }
        }
    }
}

/* Warp-uniform Top-(K+1) insertion primitives (K+1 <= 21) */
static __device__ __forceinline__ void df2_warp_top21_insert_known(
    float& my_v, int32_t& my_id, float& tau_v, uint32_t lane, uint32_t k1,
    float cv, int32_t cid)
{
    const bool beat = df2_better_pair(cv, cid, my_v, my_id);
    const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, beat);
    const uint32_t pos = (uint32_t)__ffs((int)bmask) - 1u;
    const float   up_v  = __shfl_up_sync(0xFFFFFFFFu, my_v, 1u);
    const int32_t up_id = __shfl_up_sync(0xFFFFFFFFu, my_id, 1u);
    if (lane == pos) {
        my_v  = cv;
        my_id = cid;
    } else if (lane > pos && lane < k1) {
        my_v  = up_v;
        my_id = up_id;
    }
    tau_v = __shfl_sync(0xFFFFFFFFu, my_v, (int)(k1 - 1u));
}

static __device__ __forceinline__ void df2_warp_try_insert_lanes(
    float& my_v, int32_t& my_id, float& tau_v, uint32_t lane, uint32_t k1,
    float x, int32_t id)
{
    uint32_t m = __ballot_sync(0xFFFFFFFFu, (x > tau_v) && (x < CUDART_INF_F));
    while (m != 0u) {
        const uint32_t src = (uint32_t)__ffs((int)m) - 1u;
        m &= (m - 1u);
        const float   cv  = __shfl_sync(0xFFFFFFFFu, x, (int)src);
        const int32_t cid = __shfl_sync(0xFFFFFFFFu, id, (int)src);
        if (cv > tau_v) {
            df2_warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
        }
    }
}

struct Df2Top20Smem {
    float            warp_v[DF2_SAMP_WARPS * DF2_TOP20_K1_MAX];
    int32_t          warp_id[DF2_SAMP_WARPS * DF2_TOP20_K1_MAX];
    float            top_z[DF2_TOP20_K1_MAX];
    double           p_prob[DF2_TOP20_K1_MAX];
    double           res_w[DF2_TOP20_K1_MAX];
    int32_t          q_id[DFLASH2_LEVIATHAN_MAX_K];
    double           q_norm[DFLASH2_LEVIATHAN_MAX_K];
    uint32_t         tie_cnt_w[DF2_SAMP_WARPS];
    uint32_t         tie_flags_w[DF2_SAMP_WARPS];
    Df2SamplerReduce red;
    uint32_t         n_found;
    uint32_t         strict_n;
    uint32_t         need_tie_scan;
    uint32_t         need_tie_res_scan;
    uint32_t         thr_z;
    uint32_t         q_keff;
    uint32_t         tie_count;
    uint32_t         tie_has_other;
    uint32_t         tie_has_draft;
    float            best_tie_s;
    int32_t          best_tie_i;
    float            xmax;
    int32_t          argmax;
    float            kth_val;
    float            z_tie;
    double           z_filt;
    double           q_chosen;
};

static __device__ __forceinline__ void df2_scan_vocab_part_top21(
    const float* __restrict__ row, uint32_t vocab, uint32_t parts, uint32_t part_id,
    const Df2PresenceCtx& pctx, uint32_t k1,
    float& my_v, int32_t& my_id, float& tau_v)
{
    const uint32_t lane = threadIdx.x & 31u;
    if ((((uintptr_t)row) & 15u) == 0u) {
        const float4* row4 = (const float4*)row;
        const uint32_t v4 = vocab >> 2;
        const uint32_t chunk4 = (v4 + parts - 1u) / parts;
        const uint32_t q0 = part_id * chunk4;
        const uint32_t q1 = min(v4, q0 + chunk4);
        const uint32_t nq = (q1 > q0) ? (q1 - q0) : 0u;
        const uint32_t full_iters = nq / DF2_SAMP_THREADS;

        if (pctx.pen == 0.0f) {
            uint32_t q = q0 + threadIdx.x;
            for (uint32_t it = 0u; it < full_iters; ++it, q += DF2_SAMP_THREADS) {
                const float4 f = row4[q];
                const float mx = fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    const uint32_t base = q << 2;
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.x, (int32_t)(base + 0u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.y, (int32_t)(base + 1u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.z, (int32_t)(base + 2u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.w, (int32_t)(base + 3u));
                }
            }
            if (full_iters * DF2_SAMP_THREADS < nq) {
                float x0 = -CUDART_INF_F, x1 = -CUDART_INF_F, x2 = -CUDART_INF_F, x3 = -CUDART_INF_F;
                if (q < q1) {
                    const float4 f = row4[q];
                    x0 = f.x; x1 = f.y; x2 = f.z; x3 = f.w;
                }
                const float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    const uint32_t base = q << 2;
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (part_id == parts - 1u && (v4 << 2) < vocab) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                const float xt = (tv < vocab) ? row[tv] : -CUDART_INF_F;
                if (__any_sync(0xFFFFFFFFu, xt > tau_v)) {
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xt, (int32_t)tv);
                }
            }
        } else {
            uint32_t q = q0 + threadIdx.x;
            for (uint32_t it = 0u; it < full_iters; ++it, q += DF2_SAMP_THREADS) {
                const float4 f = row4[q];
                const uint32_t base = q << 2;
                const uint32_t word = pctx.pbits[base >> 5];
                const float x0 = pctx.apply_with_word(f.x, base + 0u, word);
                const float x1 = pctx.apply_with_word(f.y, base + 1u, word);
                const float x2 = pctx.apply_with_word(f.z, base + 2u, word);
                const float x3 = pctx.apply_with_word(f.w, base + 3u, word);
                const float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (full_iters * DF2_SAMP_THREADS < nq) {
                float x0 = -CUDART_INF_F, x1 = -CUDART_INF_F, x2 = -CUDART_INF_F, x3 = -CUDART_INF_F;
                const uint32_t base = q << 2;
                if (q < q1) {
                    const float4 f = row4[q];
                    const uint32_t word = pctx.pbits[base >> 5];
                    x0 = pctx.apply_with_word(f.x, base + 0u, word);
                    x1 = pctx.apply_with_word(f.y, base + 1u, word);
                    x2 = pctx.apply_with_word(f.z, base + 2u, word);
                    x3 = pctx.apply_with_word(f.w, base + 3u, word);
                }
                const float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (part_id == parts - 1u && (v4 << 2) < vocab) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                const float xt = (tv < vocab) ? pctx.apply_scalar(row[tv], tv) : -CUDART_INF_F;
                if (__any_sync(0xFFFFFFFFu, xt > tau_v)) {
                    df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xt, (int32_t)tv);
                }
            }
        }
    } else {
        const uint32_t chunk = (vocab + parts - 1u) / parts;
        const uint32_t v0 = part_id * chunk;
        const uint32_t v1 = min(vocab, v0 + chunk);
        const uint32_t nv = (v1 > v0) ? (v1 - v0) : 0u;
        const uint32_t iters = (nv + DF2_SAMP_THREADS - 1u) / DF2_SAMP_THREADS;
        uint32_t v = v0 + threadIdx.x;
        for (uint32_t it = 0u; it < iters; ++it, v += DF2_SAMP_THREADS) {
            float xv = -CUDART_INF_F;
            if (v < v1) {
                xv = (pctx.pen == 0.0f) ? row[v] : pctx.apply_scalar(row[v], v);
            }
            if (__any_sync(0xFFFFFFFFu, xv > tau_v)) {
                df2_warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xv, (int32_t)v);
            }
        }
    }
}

static __device__ __forceinline__ void df2_block_merge_top21(
    Df2Top20Smem& sm, uint32_t k1, float& my_v, int32_t& my_id, float& tau_v)
{
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane < k1) {
        sm.warp_v[w * DF2_TOP20_K1_MAX + lane]  = my_v;
        sm.warp_id[w * DF2_TOP20_K1_MAX + lane] = my_id;
    }
    __syncthreads();

    if (w == 0u) {
        #pragma unroll
        for (uint32_t ow = 1u; ow < DF2_SAMP_WARPS; ++ow) {
            const uint32_t base = ow * DF2_TOP20_K1_MAX;
            for (uint32_t j = 0u; j < k1; ++j) {
                const float cv = sm.warp_v[base + j];
                if (!(cv > tau_v)) break;
                const int32_t cid = sm.warp_id[base + j];
                df2_warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
            }
        }
    }
}

/* Collective 256-thread Top-20 Leviathan finalize:
 *   - Exact min_p + exact 2^40 fixed-point bin-grouped top_p.
 *   - Exact Leviathan accept u < p_target(dtok) / q_j(dtok) in FP64.
 *   - Exact residual sampling from max(0, p_target(x) - q_j(x)) / Z_res in FP64.
 *   - Exact point-mass / bonus-row fallback bit-for-bit matching kernels_sampler.cu. */
static __device__ __forceinline__ void df2_top20_finalize_row(
    int32_t* __restrict__ out_tokens,
    uint32_t r,
    const float* __restrict__ row,
    const SamplingRowParams& p,
    const int32_t* __restrict__ d_vtoks,
    const DFlash2DraftDist* __restrict__ d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab,
    uint32_t K,
    float my_v, int32_t my_id,
    Df2Top20Smem& sm)
{
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k1   = K + 1u;
    const int32_t  dtok = df2_get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base);
    const DFlash2DraftDist* q_ptr = df2_get_row_draft_dist(
        r, dtok, d_draft_dists, spec_B, spec_kd, spec_row_base, draft_dist_sess_mask);

    if (w == 0u) {
        if (lane < k1) {
            sm.warp_v[lane]  = my_v;
            sm.warp_id[lane] = my_id;
        }
        __syncwarp();
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, (lane < k1) && (my_id != INT_MAX));
        const uint32_t n_found    = (uint32_t)__popc(valid_mask);
        if (lane == 0u) {
            sm.n_found           = n_found;
            sm.need_tie_scan     = 0u;
            sm.need_tie_res_scan = 0u;
            sm.tie_count         = 0u;
            sm.tie_has_other     = 0u;
            sm.tie_has_draft     = 0u;
            sm.best_tie_s        = -CUDART_INF_F;
            sm.best_tie_i        = INT_MAX;
            sm.q_keff            = 0u;
            sm.q_chosen          = 1.0;
            if (q_ptr != nullptr) {
                const uint32_t ke = q_ptr->k_eff;
                double q_sum = 0.0;
                for (uint32_t m = 0u; m < ke; ++m) {
                    sm.q_id[m]   = q_ptr->cand_id[m];
                    sm.q_norm[m] = (double)q_ptr->cand_prob[m];
                    q_sum += sm.q_norm[m];
                }
                if (q_sum > 0.0) {
                    const double inv_q = 1.0 / q_sum;
                    for (uint32_t m = 0u; m < ke; ++m) sm.q_norm[m] *= inv_q;
                    sm.q_keff   = ke;
                    sm.q_chosen = fmax((double)q_ptr->chosen_prob * inv_q, 1e-30);
                }
            }
            if (n_found > 0u) {
                const float xmax = sm.warp_v[0];
                sm.xmax   = xmax;
                sm.argmax = sm.warp_id[0];
                uint32_t thr_z = 0u;
                if (df2_row_minp(p)) {
                    const uint32_t z0_k = df2_float_order_key(0.0f);
                    thr_z = min(df2_float_order_key(logf(p.min_p)), z0_k);
                }
                sm.thr_z = thr_z;
                const bool has_kth_tie = (n_found == k1) && (sm.warp_v[K - 1u] == sm.warp_v[K]);
                if (!has_kth_tie) {
                    sm.strict_n = (n_found < K) ? n_found : K;
                    sm.kth_val  = 0.0f;
                    sm.z_tie    = -CUDART_INF_F;
                } else {
                    const float kth_val = sm.warp_v[K - 1u];
                    const float z_tie   = df2_centered_scaled_logit(kth_val, xmax, p.temperature);
                    uint32_t m = 0u;
                    while (m < K && sm.warp_v[m] > kth_val) ++m;
                    sm.strict_n = m;
                    sm.kth_val  = kth_val;
                    sm.z_tie    = z_tie;
                    if (df2_float_order_key(z_tie) >= thr_z) {
                        sm.need_tie_scan = 1u;
                    }
                }
            }
        }
    }
    __syncthreads();

    if (sm.n_found == 0u) {
        if (threadIdx.x == 0u) out_tokens[r] = 0;
        return;
    }

    if (sm.need_tie_scan != 0u) {
        const float kth_val = sm.kth_val;
        const float z_tie   = sm.z_tie;
        const Df2PresenceCtx pctx = Df2PresenceCtx::make(
            p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
        uint32_t l_cnt   = 0u;
        uint32_t l_other = 0u;
        uint32_t l_draft = 0u;
        float    l_bv    = -CUDART_INF_F;
        int32_t  l_bi    = INT_MAX;
        df2_for_each_vocab_part(row, vocab, 1u, 0u, pctx, [&](float x, uint32_t v) {
            if (x == kth_val) {
                ++l_cnt;
                if ((int32_t)v == dtok) {
                    l_draft = 1u;
                } else {
                    l_other = 1u;
                    const float score = __fadd_rn(z_tie, df2_gumbel_noise(p.seed, p.counter, v));
                    df2_update_best_pair(score, (int32_t)v, l_bv, l_bi);
                }
            }
        });
        l_cnt = df2_warp_sum_u32(l_cnt);
        const uint32_t wf = (__any_sync(0xFFFFFFFFu, l_other != 0u) ? 1u : 0u) |
                            (__any_sync(0xFFFFFFFFu, l_draft != 0u) ? 2u : 0u);
        df2_warp_argmax_pair(l_bv, l_bi);
        if (lane == 0u) {
            sm.tie_cnt_w[w]   = l_cnt;
            sm.tie_flags_w[w] = wf;
            sm.red.f[w]       = l_bv;
            sm.red.i[w]       = l_bi;
        }
        __syncthreads();
        if (w == 0u && lane == 0u) {
            uint32_t tc = 0u, tf = 0u;
            float bv = sm.red.f[0];
            int32_t bi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 0u; ow < DF2_SAMP_WARPS; ++ow) {
                tc += sm.tie_cnt_w[ow];
                tf |= sm.tie_flags_w[ow];
                if (ow > 0u) df2_update_best_pair(sm.red.f[ow], sm.red.i[ow], bv, bi);
            }
            sm.tie_count     = tc;
            sm.tie_has_other = tf & 1u;
            sm.tie_has_draft = (tf >> 1) & 1u;
            sm.best_tie_s    = bv;
            sm.best_tie_i    = bi;
        }
    }

    const uint32_t strict_n = sm.strict_n;
    const float    xmax     = sm.xmax;
    const int32_t  argmax   = sm.argmax;
    const float    z_tie    = sm.z_tie;
    const uint32_t q_keff   = sm.q_keff;
    const bool     use_q    = (dtok >= 0) && (q_keff > 0u);
    __syncthreads();

    if (w == 0u) {
        uint32_t thr_z = sm.thr_z;
        if (lane < strict_n) {
            sm.top_z[lane] = df2_centered_scaled_logit(sm.warp_v[lane], xmax, p.temperature);
        }
        __syncwarp();

        if (df2_row_topp(p)) {
            if (lane == 0u) {
                const uint32_t tc = sm.tie_count;
                float sum = 0.0f;
                for (uint32_t i = 0u; i < strict_n; ++i) {
                    const float zi = sm.top_z[i];
                    if (zi >= -32.0f && df2_float_order_key(zi) >= thr_z) {
                        sum += expf(zi);
                    }
                }
                if (tc > 0u && z_tie >= -32.0f && df2_float_order_key(z_tie) >= thr_z) {
                    sum += (float)tc * expf(z_tie);
                }
                sum = fmaxf(sum, 1e-30f);
                const float inv_sum = 1.0f / sum;

                const unsigned long long raw_lim = (unsigned long long)ceil((double)p.top_p * DF2_MASS_ONE_F64);
                const unsigned long long limit   = (raw_lim == 0ULL) ? 1ULL : raw_lim;
                unsigned long long above = 0ULL;
                bool hit = false;
                bool tie_merged = false;
                uint32_t cut_key = 0u;
                const uint32_t kt = (tc > 0u) ? df2_float_order_key(z_tie) : 0u;

                uint32_t i = 0u;
                while (i < strict_n) {
                    const float zi = sm.top_z[i];
                    if (zi < -30.0f) break;
                    const uint32_t ki = df2_float_order_key(zi);
                    if (ki < thr_z) break;
                    unsigned long long bin_mass = 0ULL;
                    while (i < strict_n && df2_float_order_key(sm.top_z[i]) == ki) {
                        bin_mass += df2_fixed_mass_u64(expf(sm.top_z[i]) * inv_sum);
                        ++i;
                    }
                    if (tc > 0u && !tie_merged && z_tie >= -30.0f && kt == ki) {
                        bin_mass += (unsigned long long)tc * df2_fixed_mass_u64(expf(z_tie) * inv_sum);
                        tie_merged = true;
                    }
                    if (above + bin_mass >= limit) {
                        hit = true;
                        cut_key = ki;
                        break;
                    }
                    above += bin_mass;
                }
                if (!hit && tc > 0u && !tie_merged && z_tie >= -30.0f && kt >= thr_z) {
                    const unsigned long long tmass =
                        (unsigned long long)tc * df2_fixed_mass_u64(expf(z_tie) * inv_sum);
                    if (above + tmass >= limit) {
                        hit = true;
                        cut_key = kt;
                    }
                }
                if (hit) {
                    const uint32_t z0_k = df2_float_order_key(0.0f);
                    const uint32_t clamped = min(cut_key, z0_k);
                    thr_z = max(thr_z, clamped);
                }
                sm.thr_z = thr_z;
            }
            thr_z = __shfl_sync(0xFFFFFFFFu, thr_z, 0);
        }

        uint32_t done_row = 0u;
        if (dtok >= 0) {
            if (lane == 0u) {
                const uint32_t tc = sm.tie_count;
                double z_filt = 0.0;
                uint32_t has_other = 0u;
                bool draft_in_supp = false;
                double exp_draft = 0.0;
                for (uint32_t i = 0u; i < strict_n; ++i) {
                    const float zi = sm.top_z[i];
                    if (df2_float_order_key(zi) < thr_z) break;
                    if (sm.warp_id[i] != dtok) {
                        has_other = 1u;
                    } else {
                        draft_in_supp = true;
                        exp_draft = exp((double)zi);
                    }
                    if (zi >= -40.0f) z_filt += exp((double)zi);
                }
                const bool tie_active = (tc > 0u && df2_float_order_key(z_tie) >= thr_z);
                if (tie_active) {
                    if (sm.tie_has_other != 0u) has_other = 1u;
                    if (sm.tie_has_draft != 0u) {
                        draft_in_supp = true;
                        exp_draft = exp((double)z_tie);
                    }
                    if (z_tie >= -40.0f) z_filt += (double)tc * exp((double)z_tie);
                }
                sm.z_filt = z_filt;

                bool acc = false;
                if (draft_in_supp) {
                    if (!use_q && has_other == 0u) {
                        acc = true;
                    } else if (z_filt > 0.0) {
                        const double p_draft = exp_draft / z_filt;
                        const double q_draft = use_q ? sm.q_chosen : 1.0;
                        if (p_draft >= q_draft) {
                            acc = true;
                        } else {
                            const double u = df2_uniform_accept_f64(p.seed, p.counter);
                            acc = use_q ? (u * q_draft < p_draft) : (u < p_draft);
                        }
                    }
                }
                if (acc) {
                    out_tokens[r] = dtok;
                    done_row = 1u;
                } else if (use_q) {
                    if (tie_active) {
                        /* Ultra-rare tie-at-K with shaped q_j: hand off to 256-thread exact residual scan */
                        sm.need_tie_res_scan = 1u;
                        done_row = 1u;
                    } else {
                        /* Fast exact FP64 inverse-CDF over max(0, p_target(x) - q_j(x)) for <=20 support tokens */
                        const double inv_z = (z_filt > 0.0) ? (1.0 / z_filt) : 0.0;
                        double z_res = 0.0;
                        for (uint32_t i = 0u; i < strict_n; ++i) {
                            const float zi = sm.top_z[i];
                            if (df2_float_order_key(zi) < thr_z) {
                                sm.p_prob[i] = 0.0;
                                sm.res_w[i]  = 0.0;
                                continue;
                            }
                            const double pi = (zi >= -40.0f) ? (exp((double)zi) * inv_z) : 0.0;
                            sm.p_prob[i] = pi;
                            const int32_t idi = sm.warp_id[i];
                            double qi = 0.0;
                            for (uint32_t m = 0u; m < q_keff; ++m) {
                                if (sm.q_id[m] == idi) { qi = sm.q_norm[m]; break; }
                            }
                            const double rw = (pi > qi) ? (pi - qi) : 0.0;
                            sm.res_w[i] = rw;
                            z_res += rw;
                        }
                        const double u_res = df2_uniform_residual_f64(p.seed, p.counter);
                        int32_t picked = -1;
                        int32_t last_pos = -1;
                        if (z_res > 1e-12) {
                            const double target_cdf = u_res * z_res;
                            double cdf = 0.0;
                            for (uint32_t i = 0u; i < strict_n; ++i) {
                                const double rw = sm.res_w[i];
                                if (rw > 0.0) {
                                    last_pos = sm.warp_id[i];
                                    cdf += rw;
                                    if (target_cdf < cdf) {
                                        picked = sm.warp_id[i];
                                        break;
                                    }
                                }
                            }
                        } else {
                            /* Measure-zero Z_res <= 1e-12 fallback: sample from p_target */
                            double cdf = 0.0;
                            for (uint32_t i = 0u; i < strict_n; ++i) {
                                const double pi = sm.p_prob[i];
                                if (pi > 0.0) {
                                    last_pos = sm.warp_id[i];
                                    cdf += pi;
                                    if (u_res < cdf) {
                                        picked = sm.warp_id[i];
                                        break;
                                    }
                                }
                            }
                        }
                        out_tokens[r] = (picked >= 0) ? picked : ((last_pos >= 0) ? last_pos : argmax);
                        done_row = 1u;
                    }
                }
            }
            done_row = __shfl_sync(0xFFFFFFFFu, done_row, 0);
        }

        if (done_row == 0u) {
            /* Bonus row (dtok < 0) OR point-mass fallback (!use_q): bit-exact match to kernels_sampler.cu */
            float   my_s = -CUDART_INF_F;
            int32_t my_i = INT_MAX;
            if (lane < strict_n) {
                const float zi = sm.top_z[lane];
                const int32_t idi = sm.warp_id[lane];
                if (idi != dtok && df2_float_order_key(zi) >= thr_z) {
                    my_s = __fadd_rn(zi, df2_gumbel_noise(p.seed, p.counter, (uint32_t)idi));
                    my_i = idi;
                }
            }
            df2_warp_argmax_pair(my_s, my_i);
            if (lane == 0u) {
                if (sm.tie_count > 0u && df2_float_order_key(z_tie) >= thr_z) {
                    df2_update_best_pair(sm.best_tie_s, sm.best_tie_i, my_s, my_i);
                }
                out_tokens[r] = (my_i == INT_MAX) ? argmax : my_i;
            }
        }
    }

    __syncthreads();
    if (sm.need_tie_res_scan == 0u) return;

    /* Ultra-rare collective 256-thread exact tie-group residual Gumbel-Max scan (for tie-at-K with shaped q_j) */
    const double z_filt = sm.z_filt;
    const float kth_val = sm.kth_val;
    const double exp_zt = (z_tie >= -40.0f) ? exp((double)z_tie) : 0.0;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    float l_bv = -CUDART_INF_F;
    int32_t l_bi = INT_MAX;
    df2_for_each_vocab_part(row, vocab, 1u, 0u, pctx, [&](float x, uint32_t v) {
        if (x == kth_val) {
            double qv = 0.0;
            for (uint32_t m = 0u; m < q_keff; ++m) {
                if (sm.q_id[m] == (int32_t)v) { qv = sm.q_norm[m]; break; }
            }
            float lw = z_tie;
            if (qv > 0.0) {
                const double diff = exp_zt - qv * z_filt;
                if (diff <= 1e-15 * z_filt) return;
                lw = (float)log(diff);
            }
            const float score = __fadd_rn(lw, df2_gumbel_noise(p.seed, p.counter, v));
            df2_update_best_pair(score, (int32_t)v, l_bv, l_bi);
        }
    });
    df2_warp_argmax_pair(l_bv, l_bi);
    if (lane == 0u) {
        sm.red.f[w] = l_bv;
        sm.red.i[w] = l_bi;
    }
    __syncthreads();
    if (w == 0u && lane == 0u) {
        float bv = sm.red.f[0];
        int32_t bi = sm.red.i[0];
        #pragma unroll
        for (uint32_t ow = 1u; ow < DF2_SAMP_WARPS; ++ow) {
            df2_update_best_pair(sm.red.f[ow], sm.red.i[ow], bv, bi);
        }
        const uint32_t thr_z = sm.thr_z;
        for (uint32_t i = 0u; i < strict_n; ++i) {
            const float zi = sm.top_z[i];
            if (df2_float_order_key(zi) < thr_z) break;
            const int32_t idi = sm.warp_id[i];
            double qi = 0.0;
            for (uint32_t m = 0u; m < q_keff; ++m) {
                if (sm.q_id[m] == idi) { qi = sm.q_norm[m]; break; }
            }
            float lw = zi;
            if (qi > 0.0) {
                const double ez = (zi >= -40.0f) ? exp((double)zi) : 0.0;
                const double diff = ez - qi * z_filt;
                if (diff <= 1e-15 * z_filt) continue;
                lw = (float)log(diff);
            }
            const float score = __fadd_rn(lw, df2_gumbel_noise(p.seed, p.counter, (uint32_t)idi));
            df2_update_best_pair(score, idi, bv, bi);
        }
        out_tokens[r] = (bi == INT_MAX) ? argmax : bi;
    }
}

/* Single-stage 1-CTA-per-row 1-pass Top-20 (+ greedy) Leviathan verify for M >= 16 */
__global__ void __launch_bounds__(256, 2)
df2_top20_single_stage_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    const DFlash2DraftDist* __restrict__ d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (!df2_row_fast_eligible_hd(p, vocab)) return;

    __shared__ Df2Top20Smem sm;
    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);

    if (df2_sampling_is_greedy(p)) {
        float bv = -CUDART_INF_F;
        int32_t bi = INT_MAX;
        df2_for_each_vocab_part(row, vocab, 1u, 0u, pctx, [&](float x, uint32_t v) {
            if (isfinite(x)) df2_update_best_pair(x, (int32_t)v, bv, bi);
        });
        df2_warp_argmax_pair(bv, bi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = bv;
            sm.red.i[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < DF2_SAMP_WARPS; ++ow) {
                df2_update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
            }
            out_tokens[r] = (cbi == INT_MAX) ? 0 : cbi;
        }
        return;
    }

    const uint32_t K  = p.top_k;
    const uint32_t k1 = K + 1u;
    float   my_v  = -CUDART_INF_F;
    int32_t my_id = INT_MAX;
    float   tau_v = -CUDART_INF_F;

    df2_scan_vocab_part_top21(row, vocab, 1u, 0u, pctx, k1, my_v, my_id, tau_v);
    df2_block_merge_top21(sm, k1, my_v, my_id, tau_v);
    df2_top20_finalize_row(
        out_tokens, r, row, p, d_vtoks, d_draft_dists, spec_B, spec_kd, spec_row_base,
        draft_dist_sess_mask, d_presence_bits, presence_words, vocab, K, my_v, my_id, sm);
}

/* Split-V Stage 1 (Grid = (splits, B_rows), Block = 256) for M < 16 to saturate all 48 SMs (NO PDL!) */
__global__ void __launch_bounds__(256)
df2_top20_split_stage1_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t splits,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (!df2_row_fast_eligible_hd(p, vocab)) return;

    __shared__ Df2Top20Smem sm;
    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    unsigned long long* out_slot = &st->mass[0][0] + ((size_t)r * splits + b) * DF2_TOP20_K1_MAX;

    if (df2_sampling_is_greedy(p)) {
        float bv = -CUDART_INF_F;
        int32_t bi = INT_MAX;
        df2_for_each_vocab_part(row, vocab, splits, b, pctx, [&](float x, uint32_t v) {
            if (isfinite(x)) df2_update_best_pair(x, (int32_t)v, bv, bi);
        });
        df2_warp_argmax_pair(bv, bi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = bv;
            sm.red.i[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < DF2_SAMP_WARPS; ++ow) {
                df2_update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
            }
            out_slot[0] = df2_pack_val_id(cbv, cbi);
        }
        return;
    }

    const uint32_t K  = p.top_k;
    const uint32_t k1 = K + 1u;
    float   my_v  = -CUDART_INF_F;
    int32_t my_id = INT_MAX;
    float   tau_v = -CUDART_INF_F;

    df2_scan_vocab_part_top21(row, vocab, splits, b, pctx, k1, my_v, my_id, tau_v);
    df2_block_merge_top21(sm, k1, my_v, my_id, tau_v);
    if ((threadIdx.x >> 5) == 0u && threadIdx.x < k1) {
        out_slot[threadIdx.x] = df2_pack_val_id(my_v, my_id);
    }
}

/* Split-V Stage 2 (Grid = B_rows, Block = 256, standard serialized launch — NO PDL!) */
__global__ void __launch_bounds__(256)
df2_top20_split_stage2_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    const DFlash2DraftDist* __restrict__ d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t splits,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (!df2_row_fast_eligible_hd(p, vocab)) return;

    const bool greedy = df2_sampling_is_greedy(p);
    const unsigned long long* row_buf = &st->mass[0][0] + (size_t)r * splits * DF2_TOP20_K1_MAX;

    __shared__ Df2Top20Smem sm;
    if (greedy) {
        float fv = -CUDART_INF_F;
        int32_t fi = INT_MAX;
        if (threadIdx.x < splits) {
            df2_unpack_val_id(row_buf[(size_t)threadIdx.x * DF2_TOP20_K1_MAX], fv, fi);
        }
        df2_warp_argmax_pair(fv, fi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = fv;
            sm.red.i[threadIdx.x >> 5] = fi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < DF2_SAMP_WARPS; ++ow) {
                df2_update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
            }
            out_tokens[r] = (cbi == INT_MAX) ? 0 : cbi;
        }
        return;
    }

    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t K    = p.top_k;
    const uint32_t k1   = K + 1u;
    float   my_v  = -CUDART_INF_F;
    int32_t my_id = INT_MAX;
    float   tau_v = -CUDART_INF_F;

    for (uint32_t s = w; s < splits; s += DF2_SAMP_WARPS) {
        const unsigned long long* sp = row_buf + (size_t)s * DF2_TOP20_K1_MAX;
        for (uint32_t j = 0u; j < k1; ++j) {
            float cv;
            int32_t cid;
            df2_unpack_val_id(sp[j], cv, cid);
            if (!(cv > tau_v)) break;
            df2_warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
        }
    }

    df2_block_merge_top21(sm, k1, my_v, my_id, tau_v);
    const float* row = logits + (uint64_t)r * vocab;
    df2_top20_finalize_row(
        out_tokens, r, row, p, d_vtoks, d_draft_dists, spec_B, spec_kd, spec_row_base,
        draft_dist_sess_mask, d_presence_bits, presence_words, vocab, K, my_v, my_id, sm);
}

/* Full-vocab Radix Leviathan Fallback (handles top_k == 0 or top_k > 20, e.g. T=1.0 top_p=0.95) */
__global__ void __launch_bounds__(256)
df2_radix_sampler_init_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab,
    bool skip_fast_rows,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const SamplingRowParams p = params[r];
    if (skip_fast_rows && df2_row_fast_eligible_hd(p, vocab)) {
        if (tid == 0u) st->has_finite[r] = 0;
        return;
    }
    st->hist[r][tid] = 0u;
    st->mass[r][tid] = 0ULL;
    if (tid == 0u) {
        st->prefix[r]         = 0u;
        st->remaining[r]      = df2_row_topk(p, vocab) ? (int32_t)p.top_k : 0;
        st->above[r]          = 0ULL;
        st->kth[r]            = 0u;
        st->thr_z[r]          = 0u;
        st->xmax[r]           = -CUDART_INF_F;
        st->argmax[r]         = 0;
        st->has_finite[r]     = 0;
        st->sum[r]            = 1.0f;
        st->nocut[r]          = 0;
        st->draft_accepted[r] = 0;
    }
}

__global__ void __launch_bounds__(256)
df2_radix_max_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    bool skip_fast_rows,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (skip_fast_rows && df2_row_fast_eligible_hd(p, vocab)) return;
    __shared__ Df2SamplerReduce red;
    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);

    float bv = -CUDART_INF_F;
    int32_t bi = INT_MAX;
    df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
        if (isfinite(x)) df2_update_best_pair(x, (int32_t)v, bv, bi);
    });
    df2_warp_argmax_pair(bv, bi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = bv;
        red.i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < DF2_SAMP_WARPS; ++w) {
            df2_update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        st->part_bv[r][b] = cbv;
        st->part_bi[r][b] = cbi;
    }
}

__global__ void __launch_bounds__(256)
df2_radix_max_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab, uint32_t parts,
    bool skip_fast_rows,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (skip_fast_rows && df2_row_fast_eligible_hd(p, vocab)) return;
    __shared__ Df2SamplerReduce red;

    float fv = (threadIdx.x < parts) ? st->part_bv[r][threadIdx.x] : -CUDART_INF_F;
    int32_t fi = (threadIdx.x < parts) ? st->part_bi[r][threadIdx.x] : INT_MAX;
    df2_warp_argmax_pair(fv, fi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = fv;
        red.i[threadIdx.x >> 5] = fi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < DF2_SAMP_WARPS; ++w) {
            df2_update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        const bool finite = (cbi != INT_MAX);
        st->has_finite[r] = finite ? 1 : 0;
        st->xmax[r]       = finite ? cbv : -CUDART_INF_F;
        st->argmax[r]     = finite ? cbi : 0;
        if (!finite) {
            st->nocut[r]  = 1;
            out_tokens[r] = 0;
        } else {
            if (df2_row_minp(p)) {
                const uint32_t z0_k = df2_float_order_key(0.0f);
                st->thr_z[r] = min(df2_float_order_key(logf(p.min_p)), z0_k);
            }
            if (df2_sampling_is_greedy(p)) {
                out_tokens[r] = cbi;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
df2_radix_topk_hist_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts, int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topk(p, vocab) || st->remaining[r] <= 0) return;

    __shared__ uint32_t h[256];
    h[threadIdx.x] = 0u;
    __syncthreads();

    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const uint32_t prefix = st->prefix[r];
    const uint32_t mask   = df2_radix_pass_mask(shift);
    uint32_t run_bin = 256u;
    uint32_t run = 0u;

    df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        const uint32_t key = df2_float_order_key(x);
        if ((key & mask) == prefix) {
            df2_radix_run_add((key >> shift) & 255u, 1u, h, run_bin, run);
        }
    });
    if (run != 0u) atomicAdd(&h[run_bin], run);
    __syncthreads();
    if (h[threadIdx.x] != 0u) atomicAdd(&st->hist[r][threadIdx.x], h[threadIdx.x]);
}

__global__ void __launch_bounds__(256)
df2_radix_topk_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab, int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topk(p, vocab) || st->remaining[r] <= 0) return;

    __shared__ uint32_t h[256];
    h[threadIdx.x] = st->hist[r][threadIdx.x];
    st->hist[r][threadIdx.x] = 0u;
    __syncthreads();

    if (threadIdx.x == 0u) {
        int32_t rem = st->remaining[r];
        if (rem <= 0) {
            if (shift == 0) st->kth[r] = 0u;
            return;
        }
        int d = 255;
        bool found = false;
        for (; d >= 0; --d) {
            const int32_t c = (int32_t)h[d];
            if (c >= rem) { found = true; break; }
            rem -= c;
        }
        if (!found) {
            st->prefix[r]    = 0u;
            st->remaining[r] = 0;
            if (shift == 0) st->kth[r] = 0u;
        } else {
            const uint32_t np = st->prefix[r] | ((uint32_t)d << shift);
            st->remaining[r] = rem;
            st->prefix[r]    = np;
            if (shift == 0) st->kth[r] = np;
        }
    }
}

__global__ void __launch_bounds__(256)
df2_radix_sum_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topp(p)) return;

    __shared__ Df2SamplerReduce red;
    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax    = st->xmax[r];
    const float  temp    = p.temperature;
    const uint32_t kth   = st->kth[r];
    const uint32_t thr_z = st->thr_z[r];

    float s = 0.0f;
    df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        if (df2_float_order_key(x) < kth) return;
        const float z = df2_centered_scaled_logit(x, xmax, temp);
        if (z >= -32.0f && df2_float_order_key(z) >= thr_z) s += expf(z);
    });
    const float bs = df2_block_reduce_sum(s, red);
    if (threadIdx.x == 0u) st->part_s[r][b] = bs;
}

__global__ void __launch_bounds__(256)
df2_radix_sum_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topp(p)) return;

    __shared__ Df2SamplerReduce red;
    const float sk = (threadIdx.x < parts) ? st->part_s[r][threadIdx.x] : 0.0f;
    const float sum = df2_block_reduce_sum(sk, red);
    if (threadIdx.x == 0u) {
        st->sum[r]    = fmaxf(sum, 1e-30f);
        st->prefix[r] = 0u;
        st->above[r]  = 0ULL;
        st->nocut[r]  = 0;
    }
}

__global__ void __launch_bounds__(256)
df2_radix_topp_hist_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts, int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topp(p) || st->nocut[r] != 0) return;

    __shared__ unsigned long long h[256];
    h[threadIdx.x] = 0ULL;
    __syncthreads();

    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax     = st->xmax[r];
    const float  temp     = p.temperature;
    const uint32_t prefix = st->prefix[r];
    const uint32_t mask   = df2_radix_pass_mask(shift);
    const uint32_t kth    = st->kth[r];
    const uint32_t thr_z  = st->thr_z[r];
    const float  inv_sum  = 1.0f / st->sum[r];
    uint32_t run_bin = 256u;
    unsigned long long run = 0ULL;

    df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        if (df2_float_order_key(x) < kth) return;
        const float z = df2_centered_scaled_logit(x, xmax, temp);
        if (z < -30.0f) return;
        const uint32_t key = df2_float_order_key(z);
        if (key < thr_z || (key & mask) != prefix) return;
        const unsigned long long q = df2_fixed_mass_u64(expf(z) * inv_sum);
        if (q != 0ULL) df2_radix_run_add((key >> shift) & 255u, q, h, run_bin, run);
    });
    if (run != 0ULL) atomicAdd(&h[run_bin], run);
    __syncthreads();
    if (h[threadIdx.x] != 0ULL) atomicAdd(&st->mass[r][threadIdx.x], h[threadIdx.x]);
}

__global__ void __launch_bounds__(256)
df2_radix_topp_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!df2_row_topp(p) || st->nocut[r] != 0) return;

    __shared__ unsigned long long h[256];
    h[threadIdx.x] = st->mass[r][threadIdx.x];
    st->mass[r][threadIdx.x] = 0ULL;
    __syncthreads();

    if (threadIdx.x == 0u) {
        const unsigned long long raw_lim = (unsigned long long)ceil((double)p.top_p * DF2_MASS_ONE_F64);
        const unsigned long long limit   = (raw_lim == 0ULL) ? 1ULL : raw_lim;
        unsigned long long above = st->above[r];
        int d = 255;
        bool hit = false;
        for (; d >= 0; --d) {
            if (above + h[d] >= limit) { hit = true; break; }
            above += h[d];
        }
        st->above[r] = above;
        if (!hit) {
            st->nocut[r] = 1;
        } else {
            const uint32_t np = st->prefix[r] | ((uint32_t)d << shift);
            st->prefix[r] = np;
            if (shift == 0) {
                const uint32_t z0_k = df2_float_order_key(0.0f);
                st->thr_z[r] = max(st->thr_z[r], min(np, z0_k));
            }
        }
    }
}

__global__ void __launch_bounds__(256)
df2_radix_spec_accept_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (df2_sampling_is_greedy(p)) return;

    const int32_t dtok = df2_get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base);
    if (dtok < 0) return;

    __shared__ Df2SamplerReduceF64 red;
    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax    = st->xmax[r];
    const float  temp    = p.temperature;
    const uint32_t kth   = st->kth[r];
    const uint32_t thr_z = st->thr_z[r];

    double local_sum = 0.0;
    uint32_t local_other = 0u;
    df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
        if (!isfinite(x)) return;
        if (df2_float_order_key(x) < kth) return;
        const float z = df2_centered_scaled_logit(x, xmax, temp);
        if (df2_float_order_key(z) >= thr_z) {
            if ((int32_t)v != dtok) local_other = 1u;
            if (z >= -40.0f) local_sum += exp((double)z);
        }
    });

    double bs = 0.0;
    uint32_t bo = 0u;
    df2_block_reduce_sum_f64_and_or(local_sum, local_other, red, bs, bo);
    if (threadIdx.x == 0u) {
        st->part_fsum[r][b]  = bs;
        st->part_other[r][b] = bo;
    }
}

__global__ void __launch_bounds__(256)
df2_radix_spec_accept_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    const DFlash2DraftDist* __restrict__ d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (df2_sampling_is_greedy(p)) return;

    const int32_t dtok = df2_get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base);
    if (dtok < 0) return;

    __shared__ Df2SamplerReduceF64 red;
    const double   sk = (threadIdx.x < parts) ? st->part_fsum[r][threadIdx.x]  : 0.0;
    const uint32_t ok = (threadIdx.x < parts) ? st->part_other[r][threadIdx.x] : 0u;
    double z_filt = 0.0;
    uint32_t has_other = 0u;
    df2_block_reduce_sum_f64_and_or(sk, ok, red, z_filt, has_other);

    if (threadIdx.x == 0u) {
        st->part_fsum[r][0] = z_filt; /* Publish exact FP64 Z_p for Stage-5 residual sampling */
        const DFlash2DraftDist* q_ptr = df2_get_row_draft_dist(
            r, dtok, d_draft_dists, spec_B, spec_kd, spec_row_base, draft_dist_sess_mask);
        double q_draft = 1.0;
        bool use_q = false;
        if (q_ptr != nullptr) {
            double q_sum = 0.0;
            for (uint32_t m = 0u; m < q_ptr->k_eff; ++m) q_sum += (double)q_ptr->cand_prob[m];
            if (q_sum > 0.0) {
                q_draft = fmax((double)q_ptr->chosen_prob / q_sum, 1e-30);
                use_q = true;
            }
        }

        bool draft_in_supp = false;
        double exp_draft = 0.0;
        if ((uint32_t)dtok < vocab) {
            const Df2PresenceCtx pctx = Df2PresenceCtx::make(
                p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
            const float xd = pctx.apply_scalar(logits[(uint64_t)r * vocab + (uint32_t)dtok], (uint32_t)dtok);
            if (isfinite(xd) && df2_float_order_key(xd) >= st->kth[r]) {
                const float zd = df2_centered_scaled_logit(xd, st->xmax[r], p.temperature);
                if (df2_float_order_key(zd) >= st->thr_z[r]) {
                    draft_in_supp = true;
                    exp_draft = exp((double)zd);
                }
            }
        }
        bool accept = false;
        if (draft_in_supp) {
            if (!use_q && has_other == 0u) {
                accept = true;
            } else if (z_filt > 0.0) {
                const double p_draft = exp_draft / z_filt;
                if (p_draft >= q_draft) {
                    accept = true;
                } else {
                    const double u = df2_uniform_accept_f64(p.seed, p.counter);
                    accept = use_q ? (u * q_draft < p_draft) : (u < p_draft);
                }
            }
        }
        st->draft_accepted[r] = accept ? 1 : 0;
        if (accept) out_tokens[r] = dtok;
    }
}

/* Stage 5a: Exact streaming 248K Gumbel-Max over residual max(0, p_target(v) - q_j(v))!
 * Uses 2-word 64-bit register bloom filter so >95% of 248K tokens skip the <=20-entry q_j lookup. */
__global__ void __launch_bounds__(256)
df2_radix_select_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    const DFlash2DraftDist* __restrict__ d_draft_dists,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0 || st->draft_accepted[r] != 0) return;
    const SamplingRowParams p = params[r];
    if (df2_sampling_is_greedy(p)) return;

    __shared__ Df2SamplerReduce red;
    __shared__ int32_t sm_qid[DFLASH2_LEVIATHAN_MAX_K];
    __shared__ double  sm_qnorm[DFLASH2_LEVIATHAN_MAX_K];
    __shared__ uint64_t sm_bloom[2];
    __shared__ uint32_t sm_qkeff;

    const int32_t dtok = df2_get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base);
    const DFlash2DraftDist* q_ptr = df2_get_row_draft_dist(
        r, dtok, d_draft_dists, spec_B, spec_kd, spec_row_base, draft_dist_sess_mask);

    if (threadIdx.x == 0u) {
        uint32_t ke = 0u;
        uint64_t b1 = 0ULL, b2 = 0ULL;
        if (q_ptr != nullptr) {
            double q_sum = 0.0;
            for (uint32_t m = 0u; m < q_ptr->k_eff; ++m) {
                const int32_t id = q_ptr->cand_id[m];
                sm_qid[m]   = id;
                sm_qnorm[m] = (double)q_ptr->cand_prob[m];
                q_sum += sm_qnorm[m];
                if (id >= 0) {
                    const uint32_t uid = (uint32_t)id;
                    b1 |= (1ULL << (uid & 63u));
                    b2 |= (1ULL << ((uid >> 6) & 63u));
                }
            }
            if (q_sum > 0.0) {
                const double inv_q = 1.0 / q_sum;
                for (uint32_t m = 0u; m < q_ptr->k_eff; ++m) sm_qnorm[m] *= inv_q;
                ke = q_ptr->k_eff;
            }
        }
        sm_qkeff    = ke;
        sm_bloom[0] = b1;
        sm_bloom[1] = b2;
    }
    __syncthreads();

    const uint32_t q_keff = sm_qkeff;
    const uint64_t b1     = sm_bloom[0];
    const uint64_t b2     = sm_bloom[1];
    const double   z_filt = st->part_fsum[r][0];

    const float* row = logits + (uint64_t)r * vocab;
    const Df2PresenceCtx pctx = Df2PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float    xmax  = st->xmax[r];
    const float    temp  = p.temperature;
    const uint32_t kth   = st->kth[r];
    const uint32_t thr_z = st->thr_z[r];
    const uint64_t seed  = p.seed;
    const uint64_t ctr   = p.counter;

    float bv = -CUDART_INF_F;
    int32_t bi = INT_MAX;

    if (q_keff == 0u || !(z_filt > 0.0)) {
        /* Bonus row or point-mass fallback: bit-exact match to kernels_sampler.cu */
        df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
            if ((int32_t)v == dtok) return;
            if (!isfinite(x)) return;
            if (df2_float_order_key(x) < kth) return;
            const float z = df2_centered_scaled_logit(x, xmax, temp);
            if (df2_float_order_key(z) >= thr_z) {
                const float score = __fadd_rn(z, df2_gumbel_noise(seed, ctr, v));
                df2_update_best_pair(score, (int32_t)v, bv, bi);
            }
        });
    } else {
        /* Exact full-vocab Leviathan residual Gumbel-Max over max(0, p_target(v) - q_j(v)) */
        df2_for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
            if (!isfinite(x)) return;
            if (df2_float_order_key(x) < kth) return;
            const float z = df2_centered_scaled_logit(x, xmax, temp);
            if (df2_float_order_key(z) < thr_z) return;
            double qv = 0.0;
            if (((b1 >> (v & 63u)) & 1ULL) != 0ULL && ((b2 >> ((v >> 6) & 63u)) & 1ULL) != 0ULL) {
                for (uint32_t m = 0u; m < q_keff; ++m) {
                    if (sm_qid[m] == (int32_t)v) { qv = sm_qnorm[m]; break; }
                }
            }
            float lw = z;
            if (qv > 0.0) {
                const double ez = (z >= -40.0f) ? exp((double)z) : 0.0;
                const double diff = ez - qv * z_filt;
                if (diff <= 1e-15 * z_filt) return;
                lw = (float)log(diff);
            }
            const float score = __fadd_rn(lw, df2_gumbel_noise(seed, ctr, v));
            df2_update_best_pair(score, (int32_t)v, bv, bi);
        });
    }

    df2_warp_argmax_pair(bv, bi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = bv;
        red.i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < DF2_SAMP_WARPS; ++w) {
            df2_update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        st->part_bv[r][b] = cbv;
        st->part_bi[r][b] = cbi;
    }
}

__global__ void __launch_bounds__(256)
df2_radix_select_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const SamplingRowParams* __restrict__ params,
    uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0 || st->draft_accepted[r] != 0) return;
    const SamplingRowParams p = params[r];
    if (df2_sampling_is_greedy(p)) return;

    __shared__ Df2SamplerReduce red;
    float fv = (threadIdx.x < parts) ? st->part_bv[r][threadIdx.x] : -CUDART_INF_F;
    int32_t fi = (threadIdx.x < parts) ? st->part_bi[r][threadIdx.x] : INT_MAX;
    df2_warp_argmax_pair(fv, fi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = fv;
        red.i[threadIdx.x >> 5] = fi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < DF2_SAMP_WARPS; ++w) {
            df2_update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        out_tokens[r] = (cbi == INT_MAX) ? st->argmax[r] : cbi;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * DFlash2State Definition & Runtime Methods
 * ============================================================================ */

struct DFlash2State {
    DFlash2Config cfg{};
    bool quant_fp8 = false;
    bool quant_nvfp4 = false;
    bool use_cuda_graph = true;
    bool chain_enabled = true;
    bool sampled_chain_enabled = true;
    uint32_t max_chain_steps = 3u;  /* 1=off, 2=Step-2 cap (gamma=14), 3=Step-3 cap (gamma=21) */
    uint32_t cost_model = 1u;       /* 1=exact measured GB10 VerBusy [default], 0=legacy opt-out */
    uint32_t single_damp = 1u;      /* 1=single calibration damp [default], 0=legacy double opt-out */
    uint32_t cal8_active = 0u;      /* 1=SPARKLES_DF2_CAL8 opt-in 8-bin EMA calibration, 0=default off */
    uint32_t cal_sqrt_active = 0u;  /* 1=SPARKLES_DF2_CAL_SQRT opt-in sqrt(pcal) per-token damping */
    bool     attn_splitk_enabled = false; /* Sprint 34A/34E: 4-split K-ring GQA8 TC attention (opt-in via SPARKLES_DF2_ATTN_SPLITK=1) */
    bool     attn_fast_enabled   = true;  /* Track 35B: 8-token shared-KV + adaptive split-K single-kernel TC attention */
    int      gu_opt_mode         = 2;     /* Track 36B: 0=legacy, 1=N1K4_seq, 2=N2K2_seq, 3=N2K1_seq, 4=N4K1_seq */
    int      down_opt_mode       = 1;     /* Track 36B: 0=legacy kw4, 1=splitk3 (384 CTAs), 2=kw2 (128 CTAs) */
    int      o_opt_mode          = 1;     /* Track 36B: 0=legacy n8_kw2, 1=splitk2 (256 CTAs full MMA), 2=n16_kw4, 3=n16_kw2 */
    int      qkv_opt_mode        = 1;     /* Track 36B: 0=legacy kw4, 1=splitk2 (320 CTAs), 2=kw2 (160 CTAs) */
    int      conv_opt_mode       = 1;     /* Track 36B: 0=legacy n8_kw4, 1=n16_splitk3 (96/48 exact waves!) */
    int      pass1_v2_mode       = 2;     /* Track 36B: 0=legacy, 1=SMEM-x8 96-CTA, 2=SMEM-x8 192-CTA */
    float*   d_gemv_split_buf    = nullptr; /* L2-hot split-K GEMV scratch [3 * 2560 * 8] FP32 (240 KiB) */
    uint32_t* d_gemv_split_cnt   = nullptr; /* [256] atomic counters, zero-initialized */
    uint32_t tree_T_cap = DFLASH2_MAX_TREE; /* caller tree_T_max cap; <=16 disables Step-3 IF gate */
    float chain_thresh = 0.35f;     /* Step-1 damped chain gate (0.35: +5.4% c1 & 6/6 bit-exact vs 0.15 over-firing) */
    float chain3_thresh = 0.35f;    /* Step-2 damped chain gate for Step-3 (gamma=21) */
    float chain_min_p = 0.0f;
    float chain_step2_damp = 0.0f;  /* 0 = auto confidence-tiered damping (0.965 if raw_p_chain>=0.65 else 0.94) */
    uint32_t chain_conv_reset_row = 0u;
    uint32_t ring_slots = 2048u;
    DFlash2RopeArgs rope{};

    /* Shared target weights (non-owning) */
    WeightTensor target_embed{};
    WeightTensor target_lm_head{};
    cublasHandle_t cublas = nullptr;
    const uint4*   pruned_plane01 = nullptr; /* Optional 2-bit bit-plane index (127 MB) */
    const float4*  pruned_meta01  = nullptr;
    uint4*         d_df_plane0    = nullptr; /* Owned 1-bit sign-only plane0 (63.6 MB) */
    __half*        d_df_meta0     = nullptr; /* Owned FP16 alpha0 (0.5 MB) */

    /* L2-resident shortlist + per-sequence 512-token dynamic supplement */
    uint32_t       shortlist_vocab = 0u;     /* 0 = full 248K, >0 = static shortlist (e.g. 32768) */
    int32_t*       d_supp_ids      = nullptr;/* [max_batch, DFLASH2_MAX_SUPP] */
    uint32_t*      d_supp_meta     = nullptr;/* [max_batch, 4]: count, wpos, active_vocab, miss_ewma_bits */

    /* DFlash2 weights */
    DFlash2Linear fc{};
    const __nv_bfloat16* hidden_norm = nullptr;
    const __nv_bfloat16* final_norm  = nullptr;
    DFlash2Linear selector_proj{};
    const __nv_bfloat16* pred_codebook = nullptr; /* [V, rank] BF16 */
    const __nv_bfloat16* succ_codebook = nullptr; /* [V, rank] BF16 */
    std::vector<DFlash2LayerWeights> layers;

    /* KV ring buffer (multi-session: max_batch * num_layers * 2 * ring_slots * kv_dim) */
    uint32_t max_batch = 1u;
    size_t session_kv_ring_elems = 0;
    __nv_bfloat16* kv_ring_base = nullptr;
    size_t kv_ring_bytes = 0;

    /* Device params & host pinned readback */
    DFlash2DeviceParams* d_params = nullptr;
    int32_t* h_draft_pinned = nullptr;
    uint32_t* h_chain_flag_pinned = nullptr;
    DFlash2BatchParams* d_batch_params = nullptr;
    DFlash2BatchParams* h_batch_params_pinned = nullptr;
    DFlash2DraftSampleCfg* d_draft_sample_cfg = nullptr;        /* [max_batch] */
    DFlash2DraftSampleCfg* h_draft_sample_cfg_pinned = nullptr; /* [max_batch] */
    DFlash2DraftDist* d_draft_dists = nullptr;                  /* [DFLASH2_MAX_DRAFT_DISTS] (24 slots) */
    DFlash2DraftDist* d_batch_draft_dists = nullptr;            /* [max_batch * DFLASH2_MAX_DRAFT_DISTS] */

    /* Scratch buffers (all pre-allocated in cudaMalloc) */
    __nv_bfloat16* d_residual   = nullptr; /* [max_batch * blk, E] */
    __nv_bfloat16* d_h          = nullptr; /* [max_batch * blk, E] */
    __nv_bfloat16* d_pred_h     = nullptr; /* [max_batch * num_draft, E] */
    __nv_bfloat16* d_h_in       = nullptr; /* [max_batch * blk, E] */
    __nv_bfloat16* d_conv_coeff = nullptr; /* [max_batch * blk, conv_proj_out] */
    __nv_bfloat16* d_qkv        = nullptr; /* [max_batch * blk, q_dim + 2*kv_dim] */
    __nv_bfloat16* d_q          = nullptr; /* [max_batch * blk, q_dim] */
    __nv_bfloat16* d_k          = nullptr; /* [kCtxChunkRows, kv_dim] */
    __nv_bfloat16* d_v          = nullptr; /* [kCtxChunkRows, kv_dim] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [max_batch * blk, q_dim] */
    float*         d_attn_split_o   = nullptr; /* [max(legacy, 64*64*128)] */
    float*         d_attn_split_ml  = nullptr; /* [max(legacy, 64*64*2)] */
    uint32_t*      d_attn_split_cnt = nullptr; /* [kDf2AttnFastMaxSlots], zero-initialized */
    __nv_bfloat16* d_sub_out    = nullptr; /* [max_batch * blk, E] */
    __nv_bfloat16* d_gate_up    = nullptr; /* [max_batch * blk, 2*inter] */
    __nv_bfloat16* d_mlp_mid    = nullptr; /* [max_batch * blk, inter] */
    __nv_bfloat16* d_h_sel      = nullptr; /* [max_batch * num_draft, selector_rank] */
    __nv_bfloat16* d_ctx_proj   = nullptr; /* [kCtxChunkRows, E] */
    __nv_bfloat16* d_ctx_h      = nullptr; /* [kCtxChunkRows, E] */
    __nv_bfloat16* d_ctx_kv     = nullptr; /* [kCtxChunkRows, 2*kv_dim] */
    __nv_bfloat16* d_dequant_w  = nullptr; /* [256, max_K] for FP8 commit prefill */
    float*         d_stage_vals = nullptr; /* [max_batch * num_draft, kTopkBlocks, top_k] */
    int32_t*       d_stage_ids  = nullptr; /* [max_batch * num_draft, kTopkBlocks, top_k] */
    int32_t*       d_cand_ids   = nullptr; /* [max_batch * num_draft, top_k] */
    float*         d_unary_log  = nullptr; /* [max_batch * num_draft, top_k] */
    uint2*         d_df_bp      = nullptr; /* [max_batch * num_draft, kDfPrunedB, 32] */
    float*         d_df_delta   = nullptr; /* [max_batch * num_draft] */
    uint32_t*      d_df_x8      = nullptr; /* [max_batch * num_draft, 512] packed int8x4 for INT8 TC Pass-1 */
    float*         d_df_x8_sum  = nullptr; /* [max_batch * num_draft] */
    int32_t*       d_pruned_cands = nullptr; /* [max_batch * num_draft, kDfPrunedCTAs * kDfPrunedCtaK] */

    /* Captured draft & device-side tap-commit CUDA graphs */
    cudaGraph_t     draft_graph            = nullptr;
    cudaGraphExec_t draft_graph_exec       = nullptr;
    bool            graph_ready            = false;
    cudaGraph_t     batch_draft_graph[DFLASH2_MAX_BATCH + 1u]      = {};
    cudaGraphExec_t batch_draft_graph_exec[DFLASH2_MAX_BATCH + 1u] = {};
    bool            batch_graph_ready[DFLASH2_MAX_BATCH + 1u]      = {};
    cudaGraph_t     commit_vst_graph       = nullptr;
    cudaGraphExec_t commit_vst_graph_exec  = nullptr;
    const DFlash2VerifyState* commit_bound_vst  = nullptr;
    const __nv_bfloat16*      commit_bound_taps = nullptr;
    __nv_bfloat16*  d_tree_taps_compact    = nullptr; /* [DFLASH2_MAX_BLOCK, num_taps * E] */
    cudaGraph_t     tree_commit_vst_graph       = nullptr;
    cudaGraphExec_t tree_commit_vst_graph_exec  = nullptr;
    const DFlash2TreeVerifyState* tree_commit_bound_tvst = nullptr;
    const __nv_bfloat16*          tree_commit_bound_taps = nullptr;

    /* Track 37C: 16-slot CUDA Graph cache for fused batched tap commit (B=1..4, kd=0..14). */
    static constexpr uint32_t kBatchCommitGraphSlots = 16u;
    struct BatchCommitGraphSlot {
        cudaGraph_t     graph = nullptr;
        cudaGraphExec_t exec  = nullptr;
        const DFlash2BatchVerifyState* bvst = nullptr;
        const __nv_bfloat16*           taps = nullptr;
        uint32_t B = 0u;
        uint32_t kd = 0u;
        uint32_t flags = 0u; /* bit0=prep_next_draft, bit1=allow_chain */
    };
    BatchCommitGraphSlot batch_commit_cache[kBatchCommitGraphSlots] = {};
    uint32_t             batch_commit_cache_next = 0u;

    /* Owned allocations */
    std::vector<void*> owned_dev;
    uint64_t gpu_bytes = 0;
};

template <typename T>
static bool df_alloc(DFlash2State* st, T** ptr, size_t count, bool zero = false) {
    if (count == 0) { *ptr = nullptr; return true; }
    void* p = nullptr;
    const size_t bytes = count * sizeof(T);
    cudaError_t err = cudaMalloc(&p, bytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "dflash2: cudaMalloc(%zu) failed: %s\n", bytes, cudaGetErrorString(err));
        return false;
    }
    if (zero && cudaMemset(p, 0, bytes) != cudaSuccess) {
        cudaFree(p);
        return false;
    }
    st->owned_dev.push_back(p);
    st->gpu_bytes += bytes;
    *ptr = (T*)p;
    return true;
}

static bool dflash2_linear_forward(
    DFlash2State* st,
    __nv_bfloat16* out,
    const DFlash2Linear& w,
    const __nv_bfloat16* x,
    uint32_t T,
    cudaStream_t stream,
    bool use_pdl = false)
{
    if (T == 0u) return true;
    const uint32_t N = w.N;
    const uint32_t K = w.K;
    /* Weight-shared chunked NVFP4/FP8 TC path for T in (32, 64] (batched chained Step-2 & tap commit!) */
    if (T > DFLASH2_MAX_BATCH * DFLASH2_MAX_BLOCK && T <= DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W &&
        (w.qmode == DF2_QUANT_NVFP4 || w.qmode == DF2_QUANT_FP8)) {
        for (uint32_t t0 = 0u; t0 < T; t0 += 32u) {
            const uint32_t nt = std::min(32u, T - t0);
            if (!dflash2_linear_forward(st, out + (uint64_t)t0 * N, w, x + (uint64_t)t0 * K, nt, stream, use_pdl)) {
                return false;
            }
        }
        return true;
    }
    if (T <= DFLASH2_MAX_BLOCK) {
        if (w.qmode == DF2_QUANT_NVFP4) {
            if ((K & 255u) == 0u) {
                if (N <= 512u && K >= 512u) {
                    const uint32_t grid = (N + 7u) >> 3;
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_nvfp4_gemv_tc_n8_kw4_kernel, dim3(grid), dim3(128), 0, stream,
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_n8_kw4_kernel<<<grid, 128, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else if (N == 2048u && K == 2048u) {
                    if (st->o_opt_mode == 1 && st->d_gemv_split_buf && st->d_gemv_split_cnt) {
                        dflash2_nvfp4_gemv_tc_splitk_kernel<2><<<dim3((N + 15u) >> 4, 2u), 64, 0, stream>>>(
                            out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                            (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else if (st->o_opt_mode == 2) {
                        dflash2_nvfp4_gemv_tc_kw4_kernel<<<(N + 15u) >> 4, 128, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else if (st->o_opt_mode == 3) {
                        dflash2_nvfp4_gemv_tc_splitk_kernel<1><<<dim3((N + 15u) >> 4, 1u), 64, 0, stream>>>(
                            out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                            (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        const uint32_t grid = (N + 7u) >> 3;
                        dflash2_nvfp4_gemv_tc_n8_kw2_kernel<<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else if (N == 2048u && K == 6144u && st->down_opt_mode > 0 && st->d_gemv_split_buf && st->d_gemv_split_cnt) {
                    if (st->down_opt_mode == 1) {
                        dflash2_nvfp4_gemv_tc_splitk_kernel<3><<<dim3((N + 15u) >> 4, 3u), 64, 0, stream>>>(
                            out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                            (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_splitk_kernel<1><<<dim3((N + 15u) >> 4, 1u), 64, 0, stream>>>(
                            out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                            (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else {
                    const uint32_t grid = (N + 15u) >> 4;
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_nvfp4_gemv_tc_kw4_kernel, dim3(grid), dim3(128), 0, stream,
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_kw4_kernel<<<grid, 128, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                }
                return cudaGetLastError() == cudaSuccess;
            }
        } else if (w.qmode == DF2_QUANT_FP8) {
            if ((K & 127u) == 0u) {
                if (N <= 512u && K >= 512u) {
                    if (st->conv_opt_mode == 1 && (N & 15u) == 0u && K >= 1024u &&
                        st->d_gemv_split_buf && st->d_gemv_split_cnt) {
                        dflash2_fp8_gemv_tc_n16_splitk3_kernel<<<dim3(N >> 4, 3u), 64, 0, stream>>>(
                            out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                            (const uint8_t*)w.data, w.scales, x, T, N, K);
                    } else {
                        const uint32_t grid = (N + 7u) >> 3;
                        if (use_pdl) {
                            df2_pdl_launch(dflash2_fp8_gemv_tc_n8_kw4_kernel, dim3(grid), dim3(128), 0, stream,
                                out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                        } else {
                            dflash2_fp8_gemv_tc_n8_kw4_kernel<<<grid, 128, 0, stream>>>(
                                out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                        }
                    }
                } else {
                    const dim3 grid((N + 15u) >> 4, 1u);
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_fp8_gemv_tc_kw_kernel<4u>, grid, dim3(128), 0, stream,
                            out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                    } else {
                        dflash2_fp8_gemv_tc_kw_kernel<4u><<<grid, 128, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                    }
                }
                return cudaGetLastError() == cudaSuccess;
            }
            const uint32_t grid = (N + 3u) >> 2;
            if (T == 8u) {
                dflash2_gemv_fp8_kernel<8u><<<grid, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.scales, x, 8u, N, K);
            } else if (T == 7u) {
                dflash2_gemv_fp8_kernel<7u><<<grid, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.scales, x, 7u, N, K);
            } else {
                dflash2_gemv_fp8_kernel<8u><<<grid, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.scales, x, T, N, K);
            }
            return cudaGetLastError() == cudaSuccess;
        } else {
            const uint32_t grid = (N + 3u) >> 2;
            if (T == 8u) {
                dflash2_gemv_bf16_kernel<8u><<<grid, 128, 0, stream>>>(
                    out, (const __nv_bfloat16*)w.data, x, 8u, N, K);
            } else if (T == 7u) {
                dflash2_gemv_bf16_kernel<7u><<<grid, 128, 0, stream>>>(
                    out, (const __nv_bfloat16*)w.data, x, 7u, N, K);
            } else {
                dflash2_gemv_bf16_kernel<8u><<<grid, 128, 0, stream>>>(
                    out, (const __nv_bfloat16*)w.data, x, T, N, K);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    } else if (T <= DFLASH2_MAX_BATCH * DFLASH2_MAX_BLOCK) {
        if (w.qmode == DF2_QUANT_NVFP4 && (K & 255u) == 0u) {
            if (N <= 512u && K >= 512u) {
                const dim3 grid((N + 15u) >> 4, (T + 7u) >> 3);
                if (use_pdl) {
                    df2_pdl_launch(dflash2_nvfp4_gemv_tc_kw4_kernel, grid, dim3(128), 0, stream,
                        out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                } else {
                    dflash2_nvfp4_gemv_tc_kw4_kernel<<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                }
            } else if (T <= 32u && N <= 4096u && K >= 1024u) {
                /* Sprint 34A + Track 40D: Zero-K-barrier KW2 (16 rows/CTA -> 128 CTAs for N=2048, 0 K-loop __syncthreads!) */
                static const bool b4_kw2_en = []() -> bool {
                    const char* ev = getenv("SPARKLES_S40D_DF2_B4_KW2");
                    return !(ev && (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0));
                }();
                if (T <= 24u) {
                    const uint32_t grid = (N + 15u) >> 4;
                    if (T <= 16u) {
                        dflash2_nvfp4_gemv_tc_batch_kw2_kernel<2><<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_batch_kw2_kernel<3><<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else if (b4_kw2_en) {
                    const uint32_t grid = (N + 15u) >> 4;
                    dflash2_nvfp4_gemv_tc_batch_kw2_b4_kernel<<<grid, 64, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                } else {
                    const uint32_t grid = (N + 31u) >> 5;
                    dflash2_nvfp4_gemv_tc_batch_kernel<4><<<grid, 64, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                }
            } else {
                const uint32_t grid = (N + 31u) >> 5;
                if (T <= 16u) {
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_nvfp4_gemv_tc_batch_kernel<2>, dim3(grid), dim3(64), 0, stream,
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_batch_kernel<2><<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else if (T <= 24u) {
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_nvfp4_gemv_tc_batch_kernel<3>, dim3(grid), dim3(64), 0, stream,
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_batch_kernel<3><<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                } else {
                    if (use_pdl) {
                        df2_pdl_launch(dflash2_nvfp4_gemv_tc_batch_kernel<4>, dim3(grid), dim3(64), 0, stream,
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    } else {
                        dflash2_nvfp4_gemv_tc_batch_kernel<4><<<grid, 64, 0, stream>>>(
                            out, (const uint8_t*)w.data, w.bscales, w.scales, x, T, N, K);
                    }
                }
            }
            return cudaGetLastError() == cudaSuccess;
        }
        /* Weight-shared FP8 TC GEMM for T <= 32 (uncapped N: conv_proj/selector_proj/fc/qkv_proj/gate_up_proj!) */
        if (w.qmode == DF2_QUANT_FP8 && (K & 255u) == 0u) {
            static const bool fp8_sk_en = []() -> bool {
                const char* ev = getenv("SPARKLES_S41D_DF2_FP8_SK");
                return !(ev && (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0));
            }();
            if (fp8_sk_en && N <= 512u && K >= 1024u && st->d_gemv_split_buf && st->d_gemv_split_cnt) {
                const uint32_t nb = (N + 15u) >> 4;
                const uint32_t sk = 4u;
                if (T <= 16u) {
                    dflash2_fp8_gemv_tc_batch_n16_splitk_kernel<2><<<dim3(nb, sk), 128, 0, stream>>>(
                        out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                        (const uint8_t*)w.data, w.scales, x, T, N, K, sk);
                } else if (T <= 24u) {
                    dflash2_fp8_gemv_tc_batch_n16_splitk_kernel<3><<<dim3(nb, sk), 128, 0, stream>>>(
                        out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                        (const uint8_t*)w.data, w.scales, x, T, N, K, sk);
                } else {
                    dflash2_fp8_gemv_tc_batch_n16_splitk_kernel<4><<<dim3(nb, sk), 128, 0, stream>>>(
                        out, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                        (const uint8_t*)w.data, w.scales, x, T, N, K, sk);
                }
                return cudaGetLastError() == cudaSuccess;
            }
            if (T <= 16u && N >= 1024u && (((uintptr_t)w.data & 31u) == 0u)) {
                const uint32_t grid = (N + 31u) >> 5;
                dflash2_fp8_gemv_tc_batch_n32_256b_kernel<2><<<grid, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                return cudaGetLastError() == cudaSuccess;
            }
            const uint32_t grid = (N + 15u) >> 4;
            if (T <= 16u) {
                if (use_pdl) {
                    df2_pdl_launch(dflash2_fp8_gemv_tc_batch_kernel<2>, dim3(grid), dim3(128), 0, stream,
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                } else {
                    dflash2_fp8_gemv_tc_batch_kernel<2><<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                }
            } else if (T <= 24u) {
                if (use_pdl) {
                    df2_pdl_launch(dflash2_fp8_gemv_tc_batch_kernel<3>, dim3(grid), dim3(128), 0, stream,
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                } else {
                    dflash2_fp8_gemv_tc_batch_kernel<3><<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                }
            } else {
                if (use_pdl) {
                    df2_pdl_launch(dflash2_fp8_gemv_tc_batch_kernel<4>, dim3(grid), dim3(128), 0, stream,
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                } else {
                    dflash2_fp8_gemv_tc_batch_kernel<4><<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                }
            }
            return cudaGetLastError() == cudaSuccess;
        }
        /* Fast FP8 TC GEMV/GEMM fallback when K % 256 != 0 (uncapped N) */
        if (w.qmode == DF2_QUANT_FP8 && (K & 127u) == 0u) {
            const dim3 grid((N + 15u) >> 4, (T + 7u) >> 3);
            if (use_pdl) {
                df2_pdl_launch(dflash2_fp8_gemv_tc_kw_kernel<4u>, grid, dim3(128), 0, stream,
                    out, (const uint8_t*)w.data, w.scales, x, T, N, K);
            } else {
                dflash2_fp8_gemv_tc_kw_kernel<4u><<<grid, 128, 0, stream>>>(
                    out, (const uint8_t*)w.data, w.scales, x, T, N, K);
            }
            return cudaGetLastError() == cudaSuccess;
        }
        /* Small-N FP8/BF16 projections (conv_proj, selector_proj, kv_proj) & BF16 T<=32 (fc inside SWITCH graphs) */
        if (N <= 1024u && K <= 4096u) {
            if (w.qmode == DF2_QUANT_FP8) {
                if ((K & 127u) == 0u) {
                    const dim3 grid((N + 15u) >> 4, (T + 7u) >> 3);
                    dflash2_fp8_gemv_tc_kw_kernel<4u><<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                } else {
                    const dim3 grid((N + 3u) >> 2, (T + 7u) >> 3);
                    dflash2_gemv_fp8_kernel<8u><<<grid, 128, 0, stream>>>(
                        out, (const uint8_t*)w.data, w.scales, x, T, N, K);
                }
            } else if (w.qmode == DF2_QUANT_BF16) {
                const uint32_t grid = (N + 3u) >> 2;
                for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                    const uint32_t nt = std::min(8u, T - t0);
                    dflash2_gemv_bf16_kernel<8u><<<grid, 128, 0, stream>>>(
                        out + (uint64_t)t0 * N, (const __nv_bfloat16*)w.data, x + (uint64_t)t0 * K, nt, N, K);
                }
            }
            return cudaGetLastError() == cudaSuccess;
        }
        if (w.qmode == DF2_QUANT_FP8 && (K & 15u) == 0u) {
            const dim3 grid((N + 3u) >> 2, (T + 7u) >> 3);
            dflash2_gemv_fp8_kernel<8u><<<grid, 128, 0, stream>>>(
                out, (const uint8_t*)w.data, w.scales, x, T, N, K);
            return cudaGetLastError() == cudaSuccess;
        }
        if (w.qmode == DF2_QUANT_BF16 && (K & 7u) == 0u) {
            const uint32_t grid = (N + 3u) >> 2;
            for (uint32_t t0 = 0u; t0 < T; t0 += 8u) {
                const uint32_t nt = std::min(8u, T - t0);
                dflash2_gemv_bf16_kernel<8u><<<grid, 128, 0, stream>>>(
                    out + (uint64_t)t0 * N, (const __nv_bfloat16*)w.data, x + (uint64_t)t0 * K, nt, N, K);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

    /* Prefill commit path (T in [9, kCtxChunkRows]): cuBLAS BF16 Tensor Core GEMM */
    const float alpha = 1.0f, beta = 0.0f;
    if (w.qmode == DF2_QUANT_BF16) {
        cublasStatus_t cst = cublasGemmEx(
            st->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)N, (int)T, (int)K,
            &alpha,
            w.data, CUDA_R_16BF, (int)K,
            x,      CUDA_R_16BF, (int)K,
            &beta,
            out,    CUDA_R_16BF, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return cst == CUBLAS_STATUS_SUCCESS;
    }

    const uint32_t tile = 256u;
    for (uint32_t row0 = 0; row0 < N; row0 += tile) {
        const uint32_t nr = std::min(tile, N - row0);
        if (w.qmode == DF2_QUANT_NVFP4) {
            const uint64_t total_b = (uint64_t)nr * (K >> 1);
            dflash2_dequant_nvfp4_to_bf16_kernel<<<(uint32_t)((total_b + 255ull) >> 8), 256, 0, stream>>>(
                st->d_dequant_w, (const uint8_t*)w.data, w.bscales, w.scales, row0, nr, K);
        } else {
            const uint64_t total = (uint64_t)nr * K;
            dflash2_dequant_fp8_to_bf16_kernel<<<(uint32_t)((total + 255ull) >> 8), 256, 0, stream>>>(
                st->d_dequant_w, (const uint8_t*)w.data, w.scales, row0, nr, K);
        }
        cublasStatus_t cst = cublasGemmEx(
            st->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)nr, (int)T, (int)K,
            &alpha,
            st->d_dequant_w, CUDA_R_16BF, (int)K,
            x,               CUDA_R_16BF, (int)K,
            &beta,
            out + row0,      CUDA_R_16BF, (int)N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (cst != CUBLAS_STATUS_SUCCESS) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dflash2_draft_pass(DFlash2State* st, cudaStream_t stream) {
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk = cfg.block_size;
    const uint32_t E = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t conv_taps = cfg.conv_kernel_size;
    const uint32_t conv_group = cfg.conv_group_size;
    const uint32_t conv_groups = cfg.conv_num_groups();
    const uint32_t conv_proj_out = cfg.conv_proj_out();
    const uint32_t conv_side_off = conv_taps * conv_groups;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t top_k = cfg.selector_top_k;
    const uint32_t sliding = cfg.use_sliding_window ? cfg.sliding_window : 0u;

    /* 1. Fused Embed block_ids [anchor, mask, ..., mask] + Layer-0 input RMSNorm */
    if (E <= 2048u && (E & 7u) == 0u) {
        dflash2_embed_norm_kernel<<<blk, 256, 0, stream>>>(
            st->d_residual, st->d_h, (const __nv_bfloat16*)st->target_embed.data,
            st->layers[0].input_norm, st->d_params->block_ids, E, cfg.vocab_size, cfg.rms_norm_eps);
    } else {
        dflash2_embed_lookup_kernel<<<dim3(blk, (E >> 3) / 256u + (((E >> 3) % 256u) ? 1u : 0u)), 256, 0, stream>>>(
            st->d_residual, (const __nv_bfloat16*)st->target_embed.data,
            st->d_params->block_ids, E, cfg.vocab_size);
        dflash2_rms_norm_kernel<<<blk, 256, 0, stream>>>(
            st->d_residual, st->layers[0].input_norm, st->d_h, E, cfg.rms_norm_eps);
    }

    /* 2. 5 DFlash2 layers */
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const DFlash2LayerWeights& ly = st->layers[l];

        /* Attention pre-conv */
        __nv_bfloat16* h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.attn_conv_proj, st->d_h, blk, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(blk, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(blk, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        /* QKV proj + split + Q/K RMSNorm + NeoX RoPE */
        const uint32_t qkv_cols = q_dim + 2u * kv_dim;
        if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            if (st->qkv_opt_mode == 1 && st->d_gemv_split_buf && st->d_gemv_split_cnt && ((qkv_cols + 15u) >> 4) <= 256u) {
                dflash2_nvfp4_qkv_split_tc_opt_kernel<2><<<dim3((qkv_cols + 15u) >> 4, 2u), 64, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                    (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, blk, q_dim, kv_dim, E);
            } else if (st->qkv_opt_mode == 2) {
                dflash2_nvfp4_qkv_split_tc_opt_kernel<1><<<dim3((qkv_cols + 15u) >> 4, 1u), 64, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, st->d_gemv_split_buf, st->d_gemv_split_cnt,
                    (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, blk, q_dim, kv_dim, E);
            } else {
                df2_pdl_launch(dflash2_nvfp4_qkv_split_tc_kernel, dim3((qkv_cols + 15u) >> 4), dim3(128), 0, stream,
                    st->d_q, st->d_k, st->d_v,
                    (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, blk, q_dim, kv_dim, E);
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_qkv, ly.qkv_proj, h_in, blk, stream, true)) return false;
            dflash2_split_qkv_kernel<<<dim3(blk, (qkv_cols + 255u) / 256u), 256, 0, stream>>>(
                st->d_qkv, st->d_q, st->d_k, st->d_v, q_dim, kv_dim);
        }
        if (cfg.head_dim == 128u) {
            df2_pdl_launch(dflash2_qk_norm_rope_d128_kernel, dim3(blk, cfg.num_attention_heads + cfg.num_kv_heads), dim3(64), 0, stream,
                st->d_q, st->d_k, ly.q_norm, ly.k_norm,
                cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                &st->d_params->prefix_len, (int64_t)0, st->rope);
        } else {
            dflash2_rms_norm_kernel<<<blk * cfg.num_attention_heads, 128, 0, stream>>>(
                st->d_q, ly.q_norm, st->d_q, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_rms_norm_kernel<<<blk * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_kernel<<<dim3(blk, cfg.num_attention_heads + cfg.num_kv_heads), 128, 0, stream>>>(
                st->d_q, st->d_k, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                &st->d_params->prefix_len, 0, st->rope);
        }

        /* Block attention over [k_ring, v_ring] + [k_blk, v_blk] */
        if (blk == 8u && cfg.head_dim == 128u &&
            cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (st->ring_slots & (st->ring_slots - 1u)) == 0u) {
            if (st->attn_splitk_enabled && st->d_attn_split_o && st->d_attn_split_ml) {
                dflash2_block_attention_d128_gqa8_tc_splitk_kernel<<<dim3(cfg.num_kv_heads, blk >> 1, kDf2AttnSplitK), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring,
                    st->d_attn_split_o, st->d_attn_split_ml,
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal);
                dflash2_block_attention_splitk_merge_kernel<<<dim3(cfg.num_kv_heads, blk >> 1), 256, 0, stream>>>(
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_out,
                    blk, cfg.num_attention_heads);
            } else if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt) {
                const uint32_t n_octs = (blk + 7u) >> 3;
                const uint32_t s_max  = df2_attn_fast_smax(cfg.num_kv_heads, blk, 1u);
                dflash2_block_attention_d128_gqa8_tc_fast_kernel<<<dim3(cfg.num_kv_heads * n_octs, s_max), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            } else {
                df2_pdl_launch(dflash2_block_attention_d128_gqa8_tc_kernel, dim3(cfg.num_kv_heads, blk >> 1), dim3(256), 0, stream,
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            }
        } else if (blk == 8u && (cfg.num_attention_heads & 3u) == 0u &&
                   (cfg.num_attention_heads / cfg.num_kv_heads) >= 4u) {
            dflash2_block_attention_d128_gqa4x2_kernel<<<dim3(cfg.num_attention_heads >> 2, blk >> 1), 256, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                blk, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        } else {
            dflash2_block_attention_d128_kernel<<<dim3(cfg.num_attention_heads, blk), 128, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                blk, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        }

        /* O proj + fused post-conv residual add + post-attn norm */
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.o_proj, st->d_attn_out, blk, stream, true)) return false;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(blk), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, ly.post_attn_norm, st->d_h,
                E, blk, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, 0u);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(blk, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(blk), dim3(256), 0, stream,
                st->d_residual, ly.post_attn_norm, st->d_h, E, cfg.rms_norm_eps);
        }

        /* MLP pre-conv */
        h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.mlp_conv_proj, st->d_h, blk, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(blk, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(blk, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        /* MLP gate+up -> SwiGLU -> down -> fused post-conv residual add + next input/final norm */
        if (ly.gate_up_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            if (st->gu_opt_mode == 1) {
                dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<1, 4><<<(inter + 15u) >> 4, 128, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            } else if (st->gu_opt_mode == 2) {
                dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<2, 2><<<(inter + 31u) >> 5, 128, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            } else if (st->gu_opt_mode == 3) {
                dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<2, 1><<<(inter + 31u) >> 5, 64, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            } else if (st->gu_opt_mode == 4) {
                dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<4, 1><<<(inter + 63u) >> 6, 128, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            } else if (st->gu_opt_mode == 5) {
                dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<1, 2><<<(inter + 15u) >> 4, 64, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            } else {
                dflash2_nvfp4_gate_up_swiglu_tc_kernel<<<(inter + 15u) >> 4, 128, 0, stream>>>(
                    st->d_mlp_mid,
                    (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, blk, inter, E);
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_gate_up, ly.gate_up_proj, h_in, blk, stream, true)) return false;
            dflash2_swiglu_stacked_kernel<<<(blk * inter + 255u) / 256u, 256, 0, stream>>>(
                st->d_gate_up, st->d_mlp_mid, blk, inter);
        }
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.down_proj, st->d_mlp_mid, blk, stream, true)) return false;
        const __nv_bfloat16* next_norm_w = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(blk), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, next_norm_w, st->d_h,
                E, blk, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, 0u);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(blk, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(blk), dim3(256), 0, stream,
                st->d_residual, next_norm_w, st->d_h, E, cfg.rms_norm_eps);
        }
    }

    /* 3. Final norm already fused into layer L-1 post-MLP norm -> pred_hidden [1..7] */
    const __nv_bfloat16* pred_h = cfg.shift_label ? st->d_h : (st->d_h + E);

    /* 4. Fused 7-row shared target lm_head + top-16 candidate selection */
    const bool use_pruned_draft_head =
        (st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
         st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u && num_pred <= 7u);
    if (use_pruned_draft_head) {
        const bool use_shortlist =
            (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
             st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr &&
             st->d_supp_ids != nullptr && st->d_supp_meta != nullptr);
        const uint32_t M_pad = (num_pred + 7u) & ~7u;
        df2_pdl_launch(dflash2_pruned_prep_s8_bf16_kernel, dim3(M_pad), dim3(256), 0, stream,
            st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, pred_h, num_pred);
        if (use_shortlist) {
            const uint32_t pass1_ctas   = kDfShortCTAs;
            const uint32_t stage2_s     = kDfShortStage2S_c1;
            const uint32_t total_chunks = stage2_s + kDfSuppChunks;
            if (st->pass1_v2_mode >= 2 && st->shortlist_vocab >= 65536u) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas * 2u, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, true);
            } else if (st->pass1_v2_mode == 1) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, false);
            } else {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, stage2_s), dim3(128), 0, stream,
                pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, pass1_ctas, top_k, st->d_stage_vals, st->d_stage_ids,
                total_chunks, &st->d_params->active_vocab);
            df2_pdl_launch(dflash2_supp_exact_fp8_kernel, dim3(1u, kDfSuppChunks), dim3(128), 0, stream,
                pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_supp_ids, st->d_supp_meta, &st->d_params->active_vocab,
                num_pred, cfg.vocab_size, top_k, stage2_s, total_chunks,
                st->d_stage_vals, st->d_stage_ids);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, total_chunks, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        } else {
            const uint32_t total_cands = kDfPrunedBatchCTAs * kDfPrunedC1CtaK;
            if (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            } else {
                dflash2_pruned_pass1_topk_c1_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, kDfPrunedStage2S_c1), dim3(128), 0, stream,
                pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, total_cands, top_k, st->d_stage_vals, st->d_stage_ids,
                0u, (const uint32_t*)nullptr);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, kDfPrunedStage2S_c1, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        }
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW) {
        dflash2_lm_head_topk_d2048_kernel<true><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h, st->target_lm_head.data, st->target_lm_head.scales,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_BF16) {
        dflash2_lm_head_topk_d2048_kernel<false><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h, st->target_lm_head.data, nullptr,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else {
        fprintf(stderr, "dflash2: unsupported target lm_head dtype %u\n", st->target_lm_head.dtype);
        return false;
    }

    /* 5. Selector projection + sequential bilinear walk (16 warps = 1 warp/candidate!) */
    if (!dflash2_linear_forward(st, st->d_h_sel, st->selector_proj, pred_h, num_pred, stream, true)) return false;
    const float draft_delta_ms = st->quant_nvfp4 ? 0.0f : 0.75f;
    df2_pdl_launch(dflash2_selector_walk_kernel, dim3(1u), dim3(512), 0, stream,
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->pred_codebook, st->succ_codebook, st->d_params,
        num_pred, top_k, cfg.selector_rank, draft_delta_ms,
        st->d_draft_sample_cfg, st->d_draft_dists, st->cost_model, st->single_damp);

    return cudaGetLastError() == cudaSuccess;
}

/* Chained Step-2 DFlash2 Pass (T=16: [anchor, a1..a7, MASK*8]):
 * Attends read-only to persistent kv_ring[0..pos0-1] + live scratch K/V of [anchor, a1..a7, MASK*8],
 * NEVER writing unverified Step-1 tokens into persistent kv_ring! */
static bool enqueue_dflash2_step2_pass(DFlash2State* st, cudaStream_t stream) {
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk = cfg.block_size;
    constexpr uint32_t T2 = 16u; /* 16 rows: [0..7]=anchor+a1..a7, [8..14]=7 masks, [15]=pad mask */
    const uint32_t E   = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t conv_taps = cfg.conv_kernel_size;
    const uint32_t conv_group = cfg.conv_group_size;
    const uint32_t conv_groups = cfg.conv_num_groups();
    const uint32_t conv_proj_out = cfg.conv_proj_out();
    const uint32_t conv_side_off = conv_taps * conv_groups;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t top_k = cfg.selector_top_k;
    const uint32_t sliding = cfg.use_sliding_window ? cfg.sliding_window : 0u;
    const uint32_t reset_row = st->chain_conv_reset_row;

    /* 1. Fused Embed chain_block_ids[16] + Layer-0 input RMSNorm */
    if (E <= 2048u && (E & 7u) == 0u) {
        dflash2_embed_norm_kernel<<<T2, 256, 0, stream>>>(
            st->d_residual, st->d_h, (const __nv_bfloat16*)st->target_embed.data,
            st->layers[0].input_norm, st->d_params->chain_block_ids, E, cfg.vocab_size, cfg.rms_norm_eps);
    } else {
        dflash2_embed_lookup_kernel<<<dim3(T2, (E >> 3) / 256u + (((E >> 3) % 256u) ? 1u : 0u)), 256, 0, stream>>>(
            st->d_residual, (const __nv_bfloat16*)st->target_embed.data,
            st->d_params->chain_block_ids, E, cfg.vocab_size);
        dflash2_rms_norm_kernel<<<T2, 256, 0, stream>>>(
            st->d_residual, st->layers[0].input_norm, st->d_h, E, cfg.rms_norm_eps);
    }

    /* 2. 5 DFlash2 layers (weight-shared T=16 NVFP4/FP8 TC kernels read weights ONCE!) */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const DFlash2LayerWeights& ly = st->layers[l];

        /* Attention pre-conv */
        __nv_bfloat16* h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.attn_conv_proj, st->d_h, T2, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(T2, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, T2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, reset_row);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T2, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, T2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false, reset_row);
            }
            h_in = st->d_h_in;
        }

        /* QKV proj + split + Q/K RMSNorm + NeoX RoPE (positions pos0 .. pos0+15) */
        const uint32_t qkv_cols = q_dim + 2u * kv_dim;
        if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            dflash2_nvfp4_qkv_split_tc_batch_kw2_kernel<2><<<(qkv_cols + 15u) >> 4, 64, 0, stream>>>(
                st->d_q, st->d_k, st->d_v,
                (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                h_in, T2, q_dim, kv_dim, E);
        } else {
            if (!dflash2_linear_forward(st, st->d_qkv, ly.qkv_proj, h_in, T2, stream, true)) return false;
            dflash2_split_qkv_kernel<<<dim3(T2, (qkv_cols + 255u) / 256u), 256, 0, stream>>>(
                st->d_qkv, st->d_q, st->d_k, st->d_v, q_dim, kv_dim);
        }
        if (cfg.head_dim == 128u) {
            df2_pdl_launch(dflash2_qk_norm_rope_d128_kernel, dim3(T2, cfg.num_attention_heads + cfg.num_kv_heads), dim3(64), 0, stream,
                st->d_q, st->d_k, ly.q_norm, ly.k_norm,
                cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                &st->d_params->prefix_len, (int64_t)0, st->rope);
        } else {
            dflash2_rms_norm_kernel<<<T2 * cfg.num_attention_heads, 128, 0, stream>>>(
                st->d_q, ly.q_norm, st->d_q, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_rms_norm_kernel<<<T2 * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_kernel<<<dim3(T2, cfg.num_attention_heads + cfg.num_kv_heads), 128, 0, stream>>>(
                st->d_q, st->d_k, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                &st->d_params->prefix_len, 0, st->rope);
        }

        /* Block attention over read-only [k_ring, v_ring] + live scratch [k_blk[0..15], v_blk[0..15]] */
        if (cfg.head_dim == 128u &&
            cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (st->ring_slots & (st->ring_slots - 1u)) == 0u) {
            if (st->attn_splitk_enabled && st->d_attn_split_o && st->d_attn_split_ml) {
                dflash2_block_attention_d128_gqa8_tc_splitk_kernel<<<dim3(cfg.num_kv_heads, T2 >> 1, kDf2AttnSplitK), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring,
                    st->d_attn_split_o, st->d_attn_split_ml,
                    T2, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal);
                dflash2_block_attention_splitk_merge_kernel<<<dim3(cfg.num_kv_heads, T2 >> 1), 256, 0, stream>>>(
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_out,
                    T2, cfg.num_attention_heads);
            } else if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt) {
                const uint32_t n_octs = (T2 + 7u) >> 3;
                const uint32_t s_max  = df2_attn_fast_smax(cfg.num_kv_heads, T2, 1u);
                dflash2_block_attention_d128_gqa8_tc_fast_kernel<<<dim3(cfg.num_kv_heads * n_octs, s_max), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                    T2, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            } else {
                df2_pdl_launch(dflash2_block_attention_d128_gqa8_tc_kernel, dim3(cfg.num_kv_heads, T2 >> 1), dim3(256), 0, stream,
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    T2, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            }
        } else if ((cfg.num_attention_heads & 3u) == 0u &&
                   (cfg.num_attention_heads / cfg.num_kv_heads) >= 4u) {
            dflash2_block_attention_d128_gqa4x2_kernel<<<dim3(cfg.num_attention_heads >> 2, T2 >> 1), 256, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                T2, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        } else {
            dflash2_block_attention_d128_kernel<<<dim3(cfg.num_attention_heads, T2), 128, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                T2, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        }

        /* O proj + fused post-conv residual add + post-attn norm */
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.o_proj, st->d_attn_out, T2, stream, true)) return false;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(T2), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, ly.post_attn_norm, st->d_h,
                E, T2, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, reset_row);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T2, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, T2, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true, reset_row);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(T2), dim3(256), 0, stream,
                st->d_residual, ly.post_attn_norm, st->d_h, E, cfg.rms_norm_eps);
        }

        /* MLP pre-conv */
        h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.mlp_conv_proj, st->d_h, T2, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(T2, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, T2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, reset_row);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T2, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, T2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false, reset_row);
            }
            h_in = st->d_h_in;
        }

        /* MLP gate+up -> SwiGLU -> down -> fused post-conv residual add + next input/final norm */
        if (ly.gate_up_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<2><<<(inter + 63u) >> 6, 128, 0, stream>>>(
                st->d_mlp_mid,
                (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                h_in, T2, inter, E);
        } else {
            if (!dflash2_linear_forward(st, st->d_gate_up, ly.gate_up_proj, h_in, T2, stream, true)) return false;
            dflash2_swiglu_stacked_kernel<<<(T2 * inter + 255u) / 256u, 256, 0, stream>>>(
                st->d_gate_up, st->d_mlp_mid, T2, inter);
        }
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.down_proj, st->d_mlp_mid, T2, stream, true)) return false;
        const __nv_bfloat16* next_norm_w = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(T2), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, next_norm_w, st->d_h,
                E, T2, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, reset_row);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T2, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, T2, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true, reset_row);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(T2), dim3(256), 0, stream,
                st->d_residual, next_norm_w, st->d_h, E, cfg.rms_norm_eps);
        }
    }

    /* 3. Extract Step-2 mask hidden states: rows [8..14] (or [7..13] if shift_label) */
    const __nv_bfloat16* pred_h2 = cfg.shift_label ? (st->d_h + (size_t)(blk - 1u) * E)
                                                   : (st->d_h + (size_t)blk * E);

    /* 4. Fused 7-row shared target lm_head + top-16 candidate selection */
    const bool use_pruned_draft_head =
        (st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
         st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u && num_pred <= 7u);
    if (use_pruned_draft_head) {
        const bool use_shortlist =
            (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
             st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr &&
             st->d_supp_ids != nullptr && st->d_supp_meta != nullptr);
        const uint32_t M_pad = (num_pred + 7u) & ~7u;
        df2_pdl_launch(dflash2_pruned_prep_s8_bf16_kernel, dim3(M_pad), dim3(256), 0, stream,
            st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, pred_h2, num_pred);
        if (use_shortlist) {
            const uint32_t pass1_ctas   = kDfShortCTAs;
            const uint32_t stage2_s     = kDfShortStage2S_c1;
            const uint32_t total_chunks = stage2_s + kDfSuppChunks;
            if (st->pass1_v2_mode >= 2 && st->shortlist_vocab >= 65536u) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas * 2u, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, true);
            } else if (st->pass1_v2_mode == 1) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, false);
            } else {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, stage2_s), dim3(128), 0, stream,
                pred_h2, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, pass1_ctas, top_k, st->d_stage_vals, st->d_stage_ids,
                total_chunks, &st->d_params->active_vocab);
            df2_pdl_launch(dflash2_supp_exact_fp8_kernel, dim3(1u, kDfSuppChunks), dim3(128), 0, stream,
                pred_h2, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_supp_ids, st->d_supp_meta, &st->d_params->active_vocab,
                num_pred, cfg.vocab_size, top_k, stage2_s, total_chunks,
                st->d_stage_vals, st->d_stage_ids);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, total_chunks, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        } else {
            const uint32_t total_cands = kDfPrunedBatchCTAs * kDfPrunedC1CtaK;
            if (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            } else {
                dflash2_pruned_pass1_topk_c1_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, kDfPrunedStage2S_c1), dim3(128), 0, stream,
                pred_h2, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, total_cands, top_k, st->d_stage_vals, st->d_stage_ids,
                0u, (const uint32_t*)nullptr);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, kDfPrunedStage2S_c1, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        }
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW) {
        dflash2_lm_head_topk_d2048_kernel<true><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h2, st->target_lm_head.data, st->target_lm_head.scales,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_BF16) {
        dflash2_lm_head_topk_d2048_kernel<false><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h2, st->target_lm_head.data, nullptr,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else {
        return false;
    }

    /* 5. Step-2 selector projection + bilinear walk extending a7 -> a8..a14 + forks i1..o1 (or sampled Leviathan slots 7..13) */
    if (!dflash2_linear_forward(st, st->d_h_sel, st->selector_proj, pred_h2, num_pred, stream, true)) return false;
    const float draft_delta_ms = st->quant_nvfp4 ? 0.0f : 0.75f;
    df2_pdl_launch(dflash2_selector_walk_step2_kernel, dim3(1u), dim3(512), 0, stream,
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->pred_codebook, st->succ_codebook, st->d_params,
        num_pred, top_k, cfg.selector_rank, draft_delta_ms, st->chain_step2_damp,
        st->cost_model, st->d_draft_sample_cfg, st->d_draft_dists, st->single_damp);
    return cudaGetLastError() == cudaSuccess;
}

/* Chained Step-3 DFlash2 Pass (T3=22: [anchor, a1..a7, a8..a14, MASK*7], gamma=21):
 * Attends read-only to persistent kv_ring[0..pos0-1] + live scratch K/V of [0..21],
 * NEVER writing unverified Step-1/Step-2 tokens into persistent kv_ring! */
static bool enqueue_dflash2_step3_pass(DFlash2State* st, cudaStream_t stream) {
    const DFlash2Config& cfg = st->cfg;
    constexpr uint32_t T3 = 22u; /* [0]=anchor, [1..7]=a1..a7, [8..14]=a8..a14, [15..21]=7 masks (even, zero pad!) */
    const uint32_t E = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t conv_taps = cfg.conv_kernel_size;
    const uint32_t conv_group = cfg.conv_group_size;
    const uint32_t conv_groups = cfg.conv_num_groups();
    const uint32_t conv_proj_out = cfg.conv_proj_out();
    const uint32_t conv_side_off = conv_taps * conv_groups;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t top_k = cfg.selector_top_k;
    const uint32_t sliding = cfg.use_sliding_window ? cfg.sliding_window : 0u;
    const uint32_t reset_row = st->chain_conv_reset_row;

    /* 1. Fused Embed chain_block_ids[22] + Layer-0 input RMSNorm */
    if (E <= 2048u && (E & 7u) == 0u) {
        dflash2_embed_norm_kernel<<<T3, 256, 0, stream>>>(
            st->d_residual, st->d_h, (const __nv_bfloat16*)st->target_embed.data,
            st->layers[0].input_norm, st->d_params->chain_block_ids, E, cfg.vocab_size, cfg.rms_norm_eps);
    } else {
        dflash2_embed_lookup_kernel<<<dim3(T3, (E >> 3) / 256u + (((E >> 3) % 256u) ? 1u : 0u)), 256, 0, stream>>>(
            st->d_residual, (const __nv_bfloat16*)st->target_embed.data,
            st->d_params->chain_block_ids, E, cfg.vocab_size);
        dflash2_rms_norm_kernel<<<T3, 256, 0, stream>>>(
            st->d_residual, st->layers[0].input_norm, st->d_h, E, cfg.rms_norm_eps);
    }

    /* 2. 5 DFlash2 layers (weight-shared T3=22 <= 24 NVFP4/FP8 TC <3> kernels read weights ONCE!) */
    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const DFlash2LayerWeights& ly = st->layers[l];

        __nv_bfloat16* h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.attn_conv_proj, st->d_h, T3, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(T3, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, T3, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, reset_row);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T3, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, T3, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false, reset_row);
            }
            h_in = st->d_h_in;
        }

        const uint32_t qkv_cols = q_dim + 2u * kv_dim;
        if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            dflash2_nvfp4_qkv_split_tc_batch_kw2_kernel<3><<<(qkv_cols + 15u) >> 4, 64, 0, stream>>>(
                st->d_q, st->d_k, st->d_v,
                (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                h_in, T3, q_dim, kv_dim, E);
        } else {
            if (!dflash2_linear_forward(st, st->d_qkv, ly.qkv_proj, h_in, T3, stream, true)) return false;
            dflash2_split_qkv_kernel<<<dim3(T3, (qkv_cols + 255u) / 256u), 256, 0, stream>>>(
                st->d_qkv, st->d_q, st->d_k, st->d_v, q_dim, kv_dim);
        }
        if (cfg.head_dim == 128u) {
            df2_pdl_launch(dflash2_qk_norm_rope_d128_kernel, dim3(T3, cfg.num_attention_heads + cfg.num_kv_heads), dim3(64), 0, stream,
                st->d_q, st->d_k, ly.q_norm, ly.k_norm,
                cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                &st->d_params->prefix_len, (int64_t)0, st->rope);
        } else {
            dflash2_rms_norm_kernel<<<T3 * cfg.num_attention_heads, 128, 0, stream>>>(
                st->d_q, ly.q_norm, st->d_q, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_rms_norm_kernel<<<T3 * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_kernel<<<dim3(T3, cfg.num_attention_heads + cfg.num_kv_heads), 128, 0, stream>>>(
                st->d_q, st->d_k, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                &st->d_params->prefix_len, 0, st->rope);
        }

        if (cfg.head_dim == 128u &&
            cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (st->ring_slots & (st->ring_slots - 1u)) == 0u) {
            if (st->attn_splitk_enabled && st->d_attn_split_o && st->d_attn_split_ml) {
                dflash2_block_attention_d128_gqa8_tc_splitk_kernel<<<dim3(cfg.num_kv_heads, T3 >> 1, kDf2AttnSplitK), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring,
                    st->d_attn_split_o, st->d_attn_split_ml,
                    T3, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal);
                dflash2_block_attention_splitk_merge_kernel<<<dim3(cfg.num_kv_heads, T3 >> 1), 256, 0, stream>>>(
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_out,
                    T3, cfg.num_attention_heads);
            } else if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt) {
                const uint32_t n_octs = (T3 + 7u) >> 3;
                const uint32_t s_max  = df2_attn_fast_smax(cfg.num_kv_heads, T3, 1u);
                dflash2_block_attention_d128_gqa8_tc_fast_kernel<<<dim3(cfg.num_kv_heads * n_octs, s_max), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                    T3, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            } else {
                df2_pdl_launch(dflash2_block_attention_d128_gqa8_tc_kernel, dim3(cfg.num_kv_heads, T3 >> 1), dim3(256), 0, stream,
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    T3, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, (size_t)0u);
            }
        } else if ((cfg.num_attention_heads & 3u) == 0u &&
                   (cfg.num_attention_heads / cfg.num_kv_heads) >= 4u) {
            dflash2_block_attention_d128_gqa4x2_kernel<<<dim3(cfg.num_attention_heads >> 2, T3 >> 1), 256, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                T3, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        } else {
            dflash2_block_attention_d128_kernel<<<dim3(cfg.num_attention_heads, T3), 128, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                T3, cfg.num_attention_heads, cfg.num_kv_heads, &st->d_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        }

        if (!dflash2_linear_forward(st, st->d_sub_out, ly.o_proj, st->d_attn_out, T3, stream, true)) return false;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(T3), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, ly.post_attn_norm, st->d_h,
                E, T3, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, reset_row);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T3, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, T3, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true, reset_row);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(T3), dim3(256), 0, stream,
                st->d_residual, ly.post_attn_norm, st->d_h, E, cfg.rms_norm_eps);
        }

        h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.mlp_conv_proj, st->d_h, T3, stream, true)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                df2_pdl_launch(dflash2_grouped_conv_u4_kernel, dim3(T3, ((E >> 3) + 255u) / 256u), dim3(256), 0, stream,
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, T3, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, reset_row);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T3, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, T3, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false, reset_row);
            }
            h_in = st->d_h_in;
        }

        if (ly.gate_up_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<3><<<(inter + 63u) >> 6, 128, 0, stream>>>(
                st->d_mlp_mid,
                (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                h_in, T3, inter, E);
        } else {
            if (!dflash2_linear_forward(st, st->d_gate_up, ly.gate_up_proj, h_in, T3, stream, true)) return false;
            dflash2_swiglu_stacked_kernel<<<(T3 * inter + 255u) / 256u, 256, 0, stream>>>(
                st->d_gate_up, st->d_mlp_mid, T3, inter);
        }
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.down_proj, st->d_mlp_mid, T3, stream, true)) return false;
        const __nv_bfloat16* next_norm_w = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (conv_taps > 0u && E <= 2048u) {
            df2_pdl_launch(dflash2_grouped_conv_residual_norm_kernel, dim3(T3), dim3(256), 0, stream,
                st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, next_norm_w, st->d_h,
                E, T3, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps, reset_row);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T3, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, T3, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true, reset_row);
            }
            df2_pdl_launch(dflash2_rms_norm_kernel, dim3(T3), dim3(256), 0, stream,
                st->d_residual, next_norm_w, st->d_h, E, cfg.rms_norm_eps);
        }
    }

    /* 3. Extract Step-3 mask hidden states: rows [15..21] (or [14..20] if shift_label) */
    const __nv_bfloat16* pred_h3 = cfg.shift_label ? (st->d_h + 14ull * E)
                                                   : (st->d_h + 15ull * E);

    /* 4. Fused 7-row shared target lm_head + top-16 candidate selection */
    const bool use_pruned_draft_head =
        (st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
         st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u && num_pred <= 7u);
    if (use_pruned_draft_head) {
        const bool use_shortlist =
            (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
             st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr &&
             st->d_supp_ids != nullptr && st->d_supp_meta != nullptr);
        const uint32_t M_pad = (num_pred + 7u) & ~7u;
        df2_pdl_launch(dflash2_pruned_prep_s8_bf16_kernel, dim3(M_pad), dim3(256), 0, stream,
            st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, pred_h3, num_pred);
        if (use_shortlist) {
            const uint32_t pass1_ctas   = kDfShortCTAs;
            const uint32_t stage2_s     = kDfShortStage2S_c1;
            const uint32_t total_chunks = stage2_s + kDfSuppChunks;
            if (st->pass1_v2_mode >= 2 && st->shortlist_vocab >= 65536u) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas * 2u, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, true);
            } else if (st->pass1_v2_mode == 1) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab, false);
            } else {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_params->active_vocab);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, stage2_s), dim3(128), 0, stream,
                pred_h3, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, pass1_ctas, top_k, st->d_stage_vals, st->d_stage_ids,
                total_chunks, &st->d_params->active_vocab);
            df2_pdl_launch(dflash2_supp_exact_fp8_kernel, dim3(1u, kDfSuppChunks), dim3(128), 0, stream,
                pred_h3, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_supp_ids, st->d_supp_meta, &st->d_params->active_vocab,
                num_pred, cfg.vocab_size, top_k, stage2_s, total_chunks,
                st->d_stage_vals, st->d_stage_ids);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, total_chunks, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        } else {
            const uint32_t total_cands = kDfPrunedBatchCTAs * kDfPrunedC1CtaK;
            if (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) {
                dflash2_pruned_pass1_topk_c1_1bit_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            } else {
                dflash2_pruned_pass1_topk_c1_int8tc_kernel<<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    num_pred, cfg.vocab_size, st->d_pruned_cands);
            }
            df2_pdl_launch(dflash2_pruned_exact_fp8_stage1_kernel, dim3(num_pred, kDfPrunedStage2S_c1), dim3(128), 0, stream,
                pred_h3, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, total_cands, top_k, st->d_stage_vals, st->d_stage_ids,
                0u, (const uint32_t*)nullptr);
            df2_pdl_launch(dflash2_topk_merge_kernel, dim3(num_pred), dim3(256), 0, stream,
                st->d_stage_vals, st->d_stage_ids, kDfPrunedStage2S_c1, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        }
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW) {
        dflash2_lm_head_topk_d2048_kernel<true><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h3, st->target_lm_head.data, st->target_lm_head.scales,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else if (st->target_lm_head.dtype == Q4GB10_DTYPE_BF16) {
        dflash2_lm_head_topk_d2048_kernel<false><<<kTopkBlocks, 128, 0, stream>>>(
            pred_h3, st->target_lm_head.data, nullptr,
            num_pred, cfg.vocab_size, top_k, st->d_stage_vals, st->d_stage_ids);
        dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
            st->d_stage_vals, st->d_stage_ids, kTopkBlocks, top_k,
            cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
    } else {
        return false;
    }

    /* 5. Step-3 selector projection + bilinear walk extending a14 -> a15..a21 + forks p1..v1 */
    if (!dflash2_linear_forward(st, st->d_h_sel, st->selector_proj, pred_h3, num_pred, stream, true)) return false;
    const float draft_delta_ms = st->quant_nvfp4 ? 0.0f : 0.75f;
    df2_pdl_launch(dflash2_selector_walk_step3_kernel, dim3(1u), dim3(512), 0, stream,
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->pred_codebook, st->succ_codebook, st->d_params,
        num_pred, top_k, cfg.selector_rank, draft_delta_ms, st->chain_step2_damp,
        st->cost_model, st->single_damp);
    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dflash2_draft_eager(DFlash2State* st, cudaStream_t stream) {
    if (!enqueue_dflash2_draft_pass(st, stream)) return false;
    if (st->chain_enabled && st->cfg.block_size == 8u && st->cfg.num_draft() == 7u &&
        st->h_chain_flag_pinned != nullptr) {
        dflash2_chain_gate_eager_kernel<<<1, 32, 0, stream>>>(
            st->d_params, st->cfg.mask_token_id, st->chain_thresh, st->chain_min_p);
        if (cudaMemcpyAsync(st->h_chain_flag_pinned, &st->d_params->chain_triggered,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (*st->h_chain_flag_pinned != 0u) {
            if (!enqueue_dflash2_step2_pass(st, stream)) return false;
            if (st->max_chain_steps >= 3u) {
                dflash2_chain3_gate_eager_kernel<<<1, 32, 0, stream>>>(
                    st->d_params, st->cfg.mask_token_id, st->chain3_thresh, st->chain_min_p);
                if (cudaMemcpyAsync(st->h_chain_flag_pinned, &st->d_params->chain3_triggered,
                                    sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                    return false;
                }
                if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
                if (*st->h_chain_flag_pinned != 0u) {
                    return enqueue_dflash2_step3_pass(st, stream);
                }
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dflash2_draft_pass_batch(DFlash2State* st, uint32_t B, cudaStream_t stream) {
    if (B < 1u || B > st->max_batch) return false;
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk = cfg.block_size;
    const uint32_t T   = B * blk;
    const uint32_t E   = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t conv_taps = cfg.conv_kernel_size;
    const uint32_t conv_group = cfg.conv_group_size;
    const uint32_t conv_groups = cfg.conv_num_groups();
    const uint32_t conv_proj_out = cfg.conv_proj_out();
    const uint32_t conv_side_off = conv_taps * conv_groups;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t M_pred   = B * num_pred;
    const uint32_t top_k    = cfg.selector_top_k;
    const uint32_t sliding  = cfg.use_sliding_window ? cfg.sliding_window : 0u;

    /* 1. Fused Embed block_ids[B * blk] + Layer-0 input RMSNorm */
    if (E <= 2048u && (E & 7u) == 0u) {
        dflash2_embed_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_residual, st->d_h, (const __nv_bfloat16*)st->target_embed.data,
            st->layers[0].input_norm, st->d_batch_params->block_ids, E, cfg.vocab_size, cfg.rms_norm_eps);
    } else {
        dflash2_embed_lookup_kernel<<<dim3(T, (E >> 3) / 256u + (((E >> 3) % 256u) ? 1u : 0u)), 256, 0, stream>>>(
            st->d_residual, (const __nv_bfloat16*)st->target_embed.data,
            st->d_batch_params->block_ids, E, cfg.vocab_size);
        dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_residual, st->layers[0].input_norm, st->d_h, E, cfg.rms_norm_eps);
    }

    /* 2. 5 DFlash2 layers (weight-shared across all B sessions!) */
    for (uint32_t l = 0; l < cfg.num_layers; ++l) {
        const DFlash2LayerWeights& ly = st->layers[l];

        __nv_bfloat16* h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.attn_conv_proj, st->d_h, T, stream)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                dflash2_grouped_conv_u4_kernel<<<dim3(T, ((E >> 3) + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        const uint32_t qkv_cols = q_dim + 2u * kv_dim;
        if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            const uint32_t grid = (qkv_cols + 31u) >> 5;
            if (T <= 16u) {
                dflash2_nvfp4_qkv_split_tc_batch_kernel<2><<<grid, 64, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, T, q_dim, kv_dim, E);
            } else if (T <= 24u) {
                dflash2_nvfp4_qkv_split_tc_batch_kernel<3><<<grid, 64, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, T, q_dim, kv_dim, E);
            } else {
                dflash2_nvfp4_qkv_split_tc_batch_kernel<4><<<grid, 64, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                    h_in, T, q_dim, kv_dim, E);
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_qkv, ly.qkv_proj, h_in, T, stream)) return false;
            dflash2_split_qkv_kernel<<<dim3(T, (qkv_cols + 255u) / 256u), 256, 0, stream>>>(
                st->d_qkv, st->d_q, st->d_k, st->d_v, q_dim, kv_dim);
        }

        if (cfg.head_dim == 128u) {
            dflash2_qk_norm_rope_d128_batch_kernel<<<dim3(blk, cfg.num_attention_heads + cfg.num_kv_heads, B), 64, 0, stream>>>(
                st->d_q, st->d_k, ly.q_norm, ly.k_norm,
                blk, cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                st->d_batch_params->prefix_len, st->rope);
        } else {
            dflash2_rms_norm_kernel<<<T * cfg.num_attention_heads, 128, 0, stream>>>(
                st->d_q, ly.q_norm, st->d_q, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_rms_norm_kernel<<<T * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_batch_kernel<<<dim3(blk, cfg.num_attention_heads + cfg.num_kv_heads, B), 128, 0, stream>>>(
                st->d_q, st->d_k, blk, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                st->d_batch_params->prefix_len, st->rope);
        }

        if (blk == 8u && cfg.head_dim == 128u &&
            cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (st->ring_slots & (st->ring_slots - 1u)) == 0u) {
            const uint32_t n_octs = (blk + 7u) >> 3;
            if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt &&
                cfg.num_kv_heads * n_octs * B <= kDf2AttnFastMaxSlots) {
                const uint32_t s_max = df2_attn_fast_smax(cfg.num_kv_heads, blk, B);
                dflash2_block_attention_d128_gqa8_tc_fast_kernel<<<dim3(cfg.num_kv_heads * n_octs * B, s_max), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, st->session_kv_ring_elems);
            } else {
                dflash2_block_attention_d128_gqa8_tc_kernel<<<dim3(cfg.num_kv_heads, blk >> 1, B), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    blk, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, st->session_kv_ring_elems);
            }
        } else {
            dflash2_block_attention_d128_gqa4x2_batch_kernel<<<dim3(cfg.num_attention_heads >> 2, blk >> 1, B), 256, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->session_kv_ring_elems, st->d_attn_out,
                blk, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        }

        if (!dflash2_linear_forward(st, st->d_sub_out, ly.o_proj, st->d_attn_out, T, stream)) return false;
        if (conv_taps > 0u && E <= 2048u) {
            dflash2_grouped_conv_residual_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, ly.post_attn_norm, st->d_h,
                E, blk, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_residual, ly.post_attn_norm, st->d_h, E, cfg.rms_norm_eps);
        }

        h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.mlp_conv_proj, st->d_h, T, stream)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                dflash2_grouped_conv_u4_kernel<<<dim3(T, ((E >> 3) + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        if (ly.gate_up_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            const uint32_t grid = (inter + 63u) >> 6;
            if (T <= 16u) {
                dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<2><<<grid, 128, 0, stream>>>(
                    st->d_mlp_mid, (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, T, inter, E);
            } else if (T <= 24u) {
                dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<3><<<grid, 128, 0, stream>>>(
                    st->d_mlp_mid, (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, T, inter, E);
            } else {
                dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<4><<<grid, 128, 0, stream>>>(
                    st->d_mlp_mid, (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                    h_in, T, inter, E);
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_gate_up, ly.gate_up_proj, h_in, T, stream)) return false;
            dflash2_swiglu_stacked_kernel<<<(T * inter + 255u) / 256u, 256, 0, stream>>>(
                st->d_gate_up, st->d_mlp_mid, T, inter);
        }
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.down_proj, st->d_mlp_mid, T, stream)) return false;
        const __nv_bfloat16* next_norm_w = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (conv_taps > 0u && E <= 2048u) {
            dflash2_grouped_conv_residual_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, next_norm_w, st->d_h,
                E, blk, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_residual, next_norm_w, st->d_h, E, cfg.rms_norm_eps);
        }
    }

    /* 3. Final norm already fused into layer L-1 post-MLP norm -> compact pred_h [B * num_pred, E] */
    dflash2_gather_pred_h_batch_kernel<<<M_pred, 128, 0, stream>>>(
        st->d_pred_h, st->d_h, B, blk, num_pred, E, cfg.shift_label);

    /* 4. Weight-shared M_pred-row target lm_head + top-16 candidate selection */
    const bool use_pruned_draft_head =
        (st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
         st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u && num_pred <= 7u);
    if (use_pruned_draft_head) {
        const bool use_shortlist =
            (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
             st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr &&
             st->d_supp_ids != nullptr && st->d_supp_meta != nullptr);
        const uint32_t M_pad = (M_pred + 7u) & ~7u;
        static const int batch_pass1_v2_mode = []() -> int {
            const char* ev = getenv("SPARKLES_S40D_DF2_PASS1_V2");
            if (!ev) return 1; /* Default: B=4 (M_pred > 24) where v1 falls off cliff (-672 us/rd, +10.8% tok/s!) */
            if (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0) return 0;
            return atoi(ev) >= 2 ? 2 : 1; /* =2 enables for B=2..4 (M_pred > 8) */
        }();
        const bool use_batch_v2 = (batch_pass1_v2_mode > 0) &&
                                  (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) &&
                                  ((batch_pass1_v2_mode >= 2 ? (M_pred > 8u) : (M_pred > 24u)) && M_pred <= 32u);
        if (use_batch_v2) {
            const uint32_t num_mt = (M_pred <= 16u) ? 2u : ((M_pred <= 24u) ? 3u : 4u);
            dflash2_pruned_prep_s8_packed_kernel<<<num_mt * 8u, 256, 0, stream>>>(
                (uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_pred_h, M_pred, num_mt);
        } else {
            dflash2_pruned_prep_s8_bf16_kernel<<<M_pad, 256, 0, stream>>>(
                st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->d_pred_h, M_pred);
        }
        if (use_shortlist) {
            const uint32_t pass1_ctas   = kDfShortCTAs;
            const uint32_t stage2_s     = kDfShortStage2S_b;
            const uint32_t total_chunks = stage2_s + kDfSuppChunks;
            if (use_batch_v2) {
                const uint32_t v2_ctas = pass1_ctas * 2u; /* 192 CTAs = 4.00 exact waves, halve_short_cta_k=true! */
                if (M_pred <= 16u) {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<2><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                } else if (M_pred <= 24u) {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<3><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                } else {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<4><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                }
            } else if (M_pred <= 14u) {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<14u><<<pass1_ctas, 64, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            } else if (M_pred <= 21u) {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<21u><<<pass1_ctas, 96, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            } else {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<28u><<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            }
            dflash2_pruned_exact_fp8_stage1_kernel<<<dim3(M_pred, stage2_s), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, pass1_ctas, top_k, st->d_stage_vals, st->d_stage_ids,
                total_chunks, &st->d_batch_params->active_vocab);
            dflash2_supp_exact_fp8_kernel<<<dim3(B, kDfSuppChunks), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_supp_ids, st->d_supp_meta, &st->d_batch_params->active_vocab,
                num_pred, cfg.vocab_size, top_k, stage2_s, total_chunks,
                st->d_stage_vals, st->d_stage_ids);
            dflash2_topk_merge_kernel<<<M_pred, 256, 0, stream>>>(
                st->d_stage_vals, st->d_stage_ids, total_chunks, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        } else {
            const uint32_t total_cands = kDfPrunedBatchCTAs * kDfPrunedBatchCtaK;
            if (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) {
                if (use_batch_v2) {
                    if (M_pred <= 16u) {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<2><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    } else if (M_pred <= 24u) {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<3><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    } else {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<4><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    }
                } else if (M_pred <= 14u) {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<14u><<<kDfPrunedBatchCTAs, 64, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                } else if (M_pred <= 21u) {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<21u><<<kDfPrunedBatchCTAs, 96, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                } else {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<28u><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                }
            } else if (M_pred <= 14u) {
                dflash2_pruned_pass1_topk_batch_kernel<14u><<<kDfPrunedBatchCTAs, 64, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            } else if (M_pred <= 21u) {
                dflash2_pruned_pass1_topk_batch_kernel<21u><<<kDfPrunedBatchCTAs, 96, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            } else {
                dflash2_pruned_pass1_topk_batch_kernel<28u><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            }
            dflash2_pruned_exact_fp8_stage1_kernel<<<dim3(M_pred, kDfPrunedStage2S), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, total_cands, top_k, st->d_stage_vals, st->d_stage_ids);
            dflash2_topk_merge_kernel<<<M_pred, 256, 0, stream>>>(
                st->d_stage_vals, st->d_stage_ids, kDfPrunedStage2S, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        }
    } else {
        /* Fallback per-session 7-row exact topk when pruned planes unavailable */
        for (uint32_t s = 0u; s < B; ++s) {
            const __nv_bfloat16* ph_s = st->d_pred_h + (uint64_t)s * num_pred * E;
            float* sv_s    = st->d_stage_vals + (uint64_t)s * num_pred * kTopkBlocks * top_k;
            int32_t* si_s  = st->d_stage_ids  + (uint64_t)s * num_pred * kTopkBlocks * top_k;
            int32_t* ci_s  = st->d_cand_ids   + (uint64_t)s * num_pred * top_k;
            float* ul_s    = st->d_unary_log  + (uint64_t)s * num_pred * top_k;
            if (st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW) {
                dflash2_lm_head_topk_d2048_kernel<true><<<kTopkBlocks, 128, 0, stream>>>(
                    ph_s, st->target_lm_head.data, st->target_lm_head.scales,
                    num_pred, cfg.vocab_size, top_k, sv_s, si_s);
            } else {
                dflash2_lm_head_topk_d2048_kernel<false><<<kTopkBlocks, 128, 0, stream>>>(
                    ph_s, st->target_lm_head.data, nullptr,
                    num_pred, cfg.vocab_size, top_k, sv_s, si_s);
            }
            dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
                sv_s, si_s, kTopkBlocks, top_k, cfg.output_multiplier, cfg.final_logit_softcap, ci_s, ul_s);
        }
    }

    /* 5. Batched selector projection + parallel B-CTA bilinear walk */
    if (!dflash2_linear_forward(st, st->d_h_sel, st->selector_proj, st->d_pred_h, M_pred, stream)) return false;
    dflash2_selector_walk_batch_kernel<<<B, 256, 0, stream>>>(
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->pred_codebook, st->succ_codebook, st->d_batch_params,
        B, blk, num_pred, top_k, cfg.selector_rank,
        st->d_draft_sample_cfg, st->d_batch_draft_dists, st->cost_model);

    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dflash2_batch_lm_head_and_sel_proj(DFlash2State* st, uint32_t B, cudaStream_t stream) {
    const DFlash2Config& cfg = st->cfg;
    const uint32_t E        = cfg.hidden_size;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t M_pred   = B * num_pred;
    const uint32_t top_k    = cfg.selector_top_k;

    const bool use_pruned_draft_head =
        (st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
         st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u && num_pred <= 7u);
    if (use_pruned_draft_head) {
        const bool use_shortlist =
            (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
             st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr &&
             st->d_supp_ids != nullptr && st->d_supp_meta != nullptr);
        const uint32_t M_pad = (M_pred + 7u) & ~7u;
        static const int batch_pass1_v2_mode = []() -> int {
            const char* ev = getenv("SPARKLES_S40D_DF2_PASS1_V2");
            if (!ev) return 1; /* Default: B=4 (M_pred > 24) where v1 falls off cliff (-672 us/rd, +10.8% tok/s!) */
            if (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0) return 0;
            return atoi(ev) >= 2 ? 2 : 1; /* =2 enables for B=2..4 (M_pred > 8) */
        }();
        const bool use_batch_v2 = (batch_pass1_v2_mode > 0) &&
                                  (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) &&
                                  ((batch_pass1_v2_mode >= 2 ? (M_pred > 8u) : (M_pred > 24u)) && M_pred <= 32u);
        if (use_batch_v2) {
            const uint32_t num_mt = (M_pred <= 16u) ? 2u : ((M_pred <= 24u) ? 3u : 4u);
            dflash2_pruned_prep_s8_packed_kernel<<<num_mt * 8u, 256, 0, stream>>>(
                (uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_pred_h, M_pred, num_mt);
        } else {
            dflash2_pruned_prep_s8_bf16_kernel<<<M_pad, 256, 0, stream>>>(
                st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->d_pred_h, M_pred);
        }
        if (use_shortlist) {
            const uint32_t pass1_ctas   = kDfShortCTAs;
            const uint32_t stage2_s     = kDfShortStage2S_b;
            const uint32_t total_chunks = stage2_s + kDfSuppChunks;
            if (use_batch_v2) {
                const uint32_t v2_ctas = pass1_ctas * 2u; /* 192 CTAs = 4.00 exact waves, halve_short_cta_k=true! */
                if (M_pred <= 16u) {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<2><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                } else if (M_pred <= 24u) {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<3><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                } else {
                    dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<4><<<v2_ctas, 128, 0, stream>>>(
                        (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab, true);
                }
            } else if (M_pred <= 14u) {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<14u><<<pass1_ctas, 64, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            } else if (M_pred <= 21u) {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<21u><<<pass1_ctas, 96, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            } else {
                dflash2_pruned_pass1_topk_batch_1bit_kernel<28u><<<pass1_ctas, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                    M_pred, cfg.vocab_size, st->d_pruned_cands, &st->d_batch_params->active_vocab);
            }
            dflash2_pruned_exact_fp8_stage1_kernel<<<dim3(M_pred, stage2_s), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, pass1_ctas, top_k, st->d_stage_vals, st->d_stage_ids,
                total_chunks, &st->d_batch_params->active_vocab);
            dflash2_supp_exact_fp8_kernel<<<dim3(B, kDfSuppChunks), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_supp_ids, st->d_supp_meta, &st->d_batch_params->active_vocab,
                num_pred, cfg.vocab_size, top_k, stage2_s, total_chunks,
                st->d_stage_vals, st->d_stage_ids);
            dflash2_topk_merge_kernel<<<M_pred, 256, 0, stream>>>(
                st->d_stage_vals, st->d_stage_ids, total_chunks, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        } else {
            const uint32_t total_cands = kDfPrunedBatchCTAs * kDfPrunedBatchCtaK;
            if (st->d_df_plane0 != nullptr && st->d_df_meta0 != nullptr) {
                if (use_batch_v2) {
                    if (M_pred <= 16u) {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<2><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    } else if (M_pred <= 24u) {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<3><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    } else {
                        dflash2_pruned_pass1_topk_batch_1bit_v2_kernel<4><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                            (const uint2*)st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                            M_pred, cfg.vocab_size, st->d_pruned_cands, nullptr, false);
                    }
                } else if (M_pred <= 14u) {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<14u><<<kDfPrunedBatchCTAs, 64, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                } else if (M_pred <= 21u) {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<21u><<<kDfPrunedBatchCTAs, 96, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                } else {
                    dflash2_pruned_pass1_topk_batch_1bit_kernel<28u><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                        st->d_df_x8, st->d_df_x8_sum, st->d_df_plane0, st->d_df_meta0,
                        M_pred, cfg.vocab_size, st->d_pruned_cands);
                }
            } else if (M_pred <= 14u) {
                dflash2_pruned_pass1_topk_batch_kernel<14u><<<kDfPrunedBatchCTAs, 64, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            } else if (M_pred <= 21u) {
                dflash2_pruned_pass1_topk_batch_kernel<21u><<<kDfPrunedBatchCTAs, 96, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            } else {
                dflash2_pruned_pass1_topk_batch_kernel<28u><<<kDfPrunedBatchCTAs, 128, 0, stream>>>(
                    st->d_df_x8, st->d_df_delta, st->d_df_x8_sum, st->pruned_plane01, st->pruned_meta01,
                    M_pred, cfg.vocab_size, st->d_pruned_cands);
            }
            dflash2_pruned_exact_fp8_stage1_kernel<<<dim3(M_pred, kDfPrunedStage2S), 128, 0, stream>>>(
                st->d_pred_h, (const uint8_t*)st->target_lm_head.data, st->target_lm_head.scales,
                st->d_pruned_cands, total_cands, top_k, st->d_stage_vals, st->d_stage_ids);
            dflash2_topk_merge_kernel<<<M_pred, 256, 0, stream>>>(
                st->d_stage_vals, st->d_stage_ids, kDfPrunedStage2S, top_k,
                cfg.output_multiplier, cfg.final_logit_softcap, st->d_cand_ids, st->d_unary_log);
        }
    } else {
        for (uint32_t s = 0u; s < B; ++s) {
            const __nv_bfloat16* ph_s = st->d_pred_h + (uint64_t)s * num_pred * E;
            float* sv_s    = st->d_stage_vals + (uint64_t)s * num_pred * kTopkBlocks * top_k;
            int32_t* si_s  = st->d_stage_ids  + (uint64_t)s * num_pred * kTopkBlocks * top_k;
            int32_t* ci_s  = st->d_cand_ids   + (uint64_t)s * num_pred * top_k;
            float* ul_s    = st->d_unary_log  + (uint64_t)s * num_pred * top_k;
            if (st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW) {
                dflash2_lm_head_topk_d2048_kernel<true><<<kTopkBlocks, 128, 0, stream>>>(
                    ph_s, st->target_lm_head.data, st->target_lm_head.scales,
                    num_pred, cfg.vocab_size, top_k, sv_s, si_s);
            } else {
                dflash2_lm_head_topk_d2048_kernel<false><<<kTopkBlocks, 128, 0, stream>>>(
                    ph_s, st->target_lm_head.data, nullptr,
                    num_pred, cfg.vocab_size, top_k, sv_s, si_s);
            }
            dflash2_topk_merge_kernel<<<num_pred, 256, 0, stream>>>(
                sv_s, si_s, kTopkBlocks, top_k, cfg.output_multiplier, cfg.final_logit_softcap, ci_s, ul_s);
        }
    }
    return dflash2_linear_forward(st, st->d_h_sel, st->selector_proj, st->d_pred_h, M_pred, stream);
}

static bool enqueue_dflash2_step2_pass_batch(DFlash2State* st, uint32_t B, cudaStream_t stream) {
    if (B < 1u || B > st->max_batch) return false;
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk2 = DFLASH2_MAX_BATCH_W; /* 16 rows per session */
    const uint32_t T    = B * blk2;            /* 32, 48, or 64 */
    const uint32_t E    = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t conv_taps = cfg.conv_kernel_size;
    const uint32_t conv_group = cfg.conv_group_size;
    const uint32_t conv_groups = cfg.conv_num_groups();
    const uint32_t conv_proj_out = cfg.conv_proj_out();
    const uint32_t conv_side_off = conv_taps * conv_groups;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t M_pred   = B * num_pred;
    const uint32_t top_k    = cfg.selector_top_k;
    const uint32_t sliding  = cfg.use_sliding_window ? cfg.sliding_window : 0u;

    if (E <= 2048u && (E & 7u) == 0u) {
        dflash2_embed_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_residual, st->d_h, (const __nv_bfloat16*)st->target_embed.data,
            st->layers[0].input_norm, st->d_batch_params->chain_block_ids, E, cfg.vocab_size, cfg.rms_norm_eps);
    } else {
        dflash2_embed_lookup_kernel<<<dim3(T, (E >> 3) / 256u + (((E >> 3) % 256u) ? 1u : 0u)), 256, 0, stream>>>(
            st->d_residual, (const __nv_bfloat16*)st->target_embed.data,
            st->d_batch_params->chain_block_ids, E, cfg.vocab_size);
        dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_residual, st->layers[0].input_norm, st->d_h, E, cfg.rms_norm_eps);
    }

    for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
        const DFlash2LayerWeights& ly = st->layers[l];

        __nv_bfloat16* h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.attn_conv_proj, st->d_h, T, stream)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                dflash2_grouped_conv_u4_kernel<<<dim3(T, ((E >> 3) + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.attn_conv_base, st->d_h_in,
                    E, blk2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        const uint32_t qkv_cols = q_dim + 2u * kv_dim;
        if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            const uint32_t grid = (qkv_cols + 31u) >> 5;
            for (uint32_t t0 = 0u; t0 < T; t0 += 32u) {
                const uint32_t nt = std::min(32u, T - t0);
                if (nt <= 16u) {
                    dflash2_nvfp4_qkv_split_tc_batch_kernel<2><<<grid, 64, 0, stream>>>(
                        st->d_q + (uint64_t)t0 * q_dim, st->d_k + (uint64_t)t0 * kv_dim, st->d_v + (uint64_t)t0 * kv_dim,
                        (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                        h_in + (uint64_t)t0 * E, nt, q_dim, kv_dim, E);
                } else {
                    dflash2_nvfp4_qkv_split_tc_batch_kernel<4><<<grid, 64, 0, stream>>>(
                        st->d_q + (uint64_t)t0 * q_dim, st->d_k + (uint64_t)t0 * kv_dim, st->d_v + (uint64_t)t0 * kv_dim,
                        (const uint8_t*)ly.qkv_proj.data, ly.qkv_proj.bscales, ly.qkv_proj.scales,
                        h_in + (uint64_t)t0 * E, nt, q_dim, kv_dim, E);
                }
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_qkv, ly.qkv_proj, h_in, T, stream)) return false;
            dflash2_split_qkv_kernel<<<dim3(T, (qkv_cols + 255u) / 256u), 256, 0, stream>>>(
                st->d_qkv, st->d_q, st->d_k, st->d_v, q_dim, kv_dim);
        }

        if (cfg.head_dim == 128u) {
            dflash2_qk_norm_rope_d128_batch_kernel<<<dim3(blk2, cfg.num_attention_heads + cfg.num_kv_heads, B), 64, 0, stream>>>(
                st->d_q, st->d_k, ly.q_norm, ly.k_norm,
                blk2, cfg.num_attention_heads, cfg.num_kv_heads, cfg.rms_norm_eps,
                st->d_batch_params->prefix_len, st->rope);
        } else {
            dflash2_rms_norm_kernel<<<T * cfg.num_attention_heads, 128, 0, stream>>>(
                st->d_q, ly.q_norm, st->d_q, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_rms_norm_kernel<<<T * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_batch_kernel<<<dim3(blk2, cfg.num_attention_heads + cfg.num_kv_heads, B), 128, 0, stream>>>(
                st->d_q, st->d_k, blk2, cfg.num_attention_heads, cfg.num_kv_heads, cfg.head_dim,
                st->d_batch_params->prefix_len, st->rope);
        }

        if (cfg.head_dim == 128u &&
            cfg.num_attention_heads == cfg.num_kv_heads * 8u &&
            (st->ring_slots & (st->ring_slots - 1u)) == 0u) {
            const uint32_t n_octs = (blk2 + 7u) >> 3;
            if (st->attn_fast_enabled && st->d_attn_split_o && st->d_attn_split_ml && st->d_attn_split_cnt &&
                cfg.num_kv_heads * n_octs * B <= kDf2AttnFastMaxSlots) {
                const uint32_t s_max = df2_attn_fast_smax(cfg.num_kv_heads, blk2, B);
                dflash2_block_attention_d128_gqa8_tc_fast_kernel<<<dim3(cfg.num_kv_heads * n_octs * B, s_max), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    st->d_attn_split_o, st->d_attn_split_ml, st->d_attn_split_cnt,
                    blk2, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, st->session_kv_ring_elems);
            } else {
                dflash2_block_attention_d128_gqa8_tc_kernel<<<dim3(cfg.num_kv_heads, blk2 >> 1, B), 256, 0, stream>>>(
                    st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->d_attn_out,
                    blk2, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                    st->ring_slots, sliding, cfg.is_causal, st->session_kv_ring_elems);
            }
        } else {
            dflash2_block_attention_d128_gqa4x2_batch_kernel<<<dim3(cfg.num_attention_heads >> 2, blk2 >> 1, B), 256, 0, stream>>>(
                st->d_q, st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->session_kv_ring_elems, st->d_attn_out,
                blk2, cfg.num_attention_heads, cfg.num_kv_heads, st->d_batch_params->prefix_len,
                st->ring_slots, sliding, cfg.is_causal);
        }

        if (!dflash2_linear_forward(st, st->d_sub_out, ly.o_proj, st->d_attn_out, T, stream)) return false;
        if (conv_taps > 0u && E <= 2048u) {
            dflash2_grouped_conv_residual_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, ly.post_attn_norm, st->d_h,
                E, blk2, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.attn_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk2, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_residual, ly.post_attn_norm, st->d_h, E, cfg.rms_norm_eps);
        }

        h_in = st->d_h;
        if (conv_taps > 0u) {
            if (!dflash2_linear_forward(st, st->d_conv_coeff, ly.mlp_conv_proj, st->d_h, T, stream)) return false;
            if ((E & 7u) == 0u && (conv_group & 7u) == 0u) {
                dflash2_grouped_conv_u4_kernel<<<dim3(T, ((E >> 3) + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u);
            } else {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_h, st->d_conv_coeff, ly.mlp_conv_base, st->d_h_in,
                    E, blk2, conv_taps, conv_group, conv_groups, conv_proj_out, 0u, false);
            }
            h_in = st->d_h_in;
        }

        if (ly.gate_up_proj.qmode == DF2_QUANT_NVFP4 && (E & 255u) == 0u) {
            const uint32_t grid = (inter + 63u) >> 6;
            for (uint32_t t0 = 0u; t0 < T; t0 += 32u) {
                const uint32_t nt = std::min(32u, T - t0);
                if (nt <= 16u) {
                    dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<2><<<grid, 128, 0, stream>>>(
                        st->d_mlp_mid + (uint64_t)t0 * inter,
                        (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                        h_in + (uint64_t)t0 * E, nt, inter, E);
                } else {
                    dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<4><<<grid, 128, 0, stream>>>(
                        st->d_mlp_mid + (uint64_t)t0 * inter,
                        (const uint8_t*)ly.gate_up_proj.data, ly.gate_up_proj.bscales, ly.gate_up_proj.scales,
                        h_in + (uint64_t)t0 * E, nt, inter, E);
                }
            }
        } else {
            if (!dflash2_linear_forward(st, st->d_gate_up, ly.gate_up_proj, h_in, T, stream)) return false;
            dflash2_swiglu_stacked_kernel<<<(T * inter + 255u) / 256u, 256, 0, stream>>>(
                st->d_gate_up, st->d_mlp_mid, T, inter);
        }
        if (!dflash2_linear_forward(st, st->d_sub_out, ly.down_proj, st->d_mlp_mid, T, stream)) return false;
        const __nv_bfloat16* next_norm_w = (l + 1u < cfg.num_layers) ? st->layers[l + 1u].input_norm : st->final_norm;
        if (conv_taps > 0u && E <= 2048u) {
            dflash2_grouped_conv_residual_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                st->d_residual, next_norm_w, st->d_h,
                E, blk2, conv_taps, conv_group, conv_groups,
                conv_proj_out, conv_side_off, cfg.rms_norm_eps);
        } else {
            if (conv_taps > 0u) {
                dflash2_grouped_conv_kernel<<<dim3(T, (E + 255u) / 256u), 256, 0, stream>>>(
                    st->d_sub_out, st->d_conv_coeff, ly.mlp_conv_base + (uint64_t)conv_taps * E,
                    st->d_residual, E, blk2, conv_taps, conv_group, conv_groups,
                    conv_proj_out, conv_side_off, true);
            }
            dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
                st->d_residual, next_norm_w, st->d_h, E, cfg.rms_norm_eps);
        }
    }

    /* Gather Step-2 mask hidden states: rows [8..14] per session (row_base = 7 -> slot+8) */
    dflash2_gather_pred_h_batch_kernel<<<M_pred, 128, 0, stream>>>(
        st->d_pred_h, st->d_h, B, blk2, num_pred, E, cfg.shift_label, cfg.block_size - 1u);

    if (!enqueue_dflash2_batch_lm_head_and_sel_proj(st, B, stream)) return false;
    dflash2_selector_walk_batch_step2_kernel<<<B, 256, 0, stream>>>(
        st->d_cand_ids, st->d_unary_log, st->d_h_sel,
        st->pred_codebook, st->succ_codebook, st->d_batch_params,
        B, num_pred, top_k, cfg.selector_rank);
    return cudaGetLastError() == cudaSuccess;
}

static bool enqueue_dflash2_draft_batch_eager(DFlash2State* st, uint32_t B, cudaStream_t stream) {
    if (!enqueue_dflash2_draft_pass_batch(st, B, stream)) return false;
    if (st->chain_enabled && st->cfg.block_size == 8u && st->cfg.num_draft() == 7u &&
        st->h_chain_flag_pinned != nullptr) {
        dflash2_batch_chain_gate_eager_kernel<<<1, 32, 0, stream>>>(
            st->d_batch_params, B, st->cfg.block_size, st->cfg.mask_token_id, st->chain_thresh, st->chain_min_p);
        if (cudaMemcpyAsync(st->h_chain_flag_pinned, &st->d_batch_params->chain_triggered,
                            sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            return false;
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        if (*st->h_chain_flag_pinned != 0u) {
            return enqueue_dflash2_step2_pass_batch(st, B, stream);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Public DFlash2 Loader, Reset, Commit, Propose & Teardown
 * ============================================================================ */

void dflash2_set_default_shortlist_vocab(uint32_t vocab_limit) {
    g_df2_default_shortlist_vocab.store(vocab_limit, std::memory_order_relaxed);
}

uint32_t dflash2_get_default_shortlist_vocab() {
    return g_df2_default_shortlist_vocab.load(std::memory_order_relaxed);
}

DFlash2State* dflash2_load(
    const char* dir_path,
    bool quant_fp8,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const WeightTensor& target_embed,
    const WeightTensor& target_lm_head,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    const uint4* pruned_plane01,
    const float4* pruned_meta01,
    bool quant_nvfp4,
    uint32_t max_batch)
{
    if (!dir_path || !dir_path[0]) return nullptr;
    const std::string dir(dir_path);

    DFlash2State* st = new DFlash2State();
    st->max_batch      = std::max(1u, std::min(DFLASH2_MAX_BATCH, max_batch));
    st->quant_fp8      = quant_fp8 || quant_nvfp4;
    st->quant_nvfp4    = quant_nvfp4;
    st->use_cuda_graph = use_cuda_graph;
    st->target_embed   = target_embed;
    st->target_lm_head = target_lm_head;
    st->cublas         = cublas;
    st->pruned_plane01 = pruned_plane01;
    st->pruned_meta01  = pruned_meta01;

    if (!parse_dflash2_config(dir + "/config.json", st->cfg)) {
        dflash2_free(st);
        return nullptr;
    }
    const DFlash2Config& cfg = st->cfg;
    st->ring_slots = cfg.ring_slots(max_ctx);
    st->rope       = make_dflash2_rope_args(cfg.head_dim, cfg.rope_theta);

    const std::string st_path = dir + "/model.safetensors";
    int fd = open(st_path.c_str(), O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "dflash2: failed to open %s\n", st_path.c_str());
        dflash2_free(st);
        return nullptr;
    }

    uint64_t data_base = 0;
    std::unordered_map<std::string, STTensorInfo> tensors;
    if (!parse_safetensors_header(fd, data_base, tensors)) {
        fprintf(stderr, "dflash2: failed to parse safetensors header %s\n", st_path.c_str());
        close(fd);
        dflash2_free(st);
        return nullptr;
    }

    auto find_tensor = [&](const std::string& name) -> const STTensorInfo* {
        auto it = tensors.find(name);
        if (it != tensors.end()) return &it->second;
        it = tensors.find("model." + name);
        if (it != tensors.end()) return &it->second;
        return nullptr;
    };

    /* Host staging buffer + GPU BF16 staging buffer for optional FP8 quantization */
    const uint32_t E = cfg.hidden_size;
    const uint32_t inter = cfg.intermediate_size;
    const uint32_t q_dim = cfg.q_dim();
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t tap_cols = cfg.num_taps() * E;
    const uint32_t conv_proj_out = cfg.conv_proj_out();

    const size_t max_mat_bytes = std::max<size_t>({
        (size_t)cfg.vocab_size * cfg.selector_rank * sizeof(uint16_t),
        (size_t)(2u * inter) * E * sizeof(uint16_t),
        (size_t)(q_dim + 2u * kv_dim) * E * sizeof(uint16_t),
        (size_t)E * tap_cols * sizeof(uint16_t),
        (size_t)std::max(2u * cfg.conv_kernel_size, conv_proj_out) * E * sizeof(uint16_t)
    });
    std::vector<uint8_t> h_stage(max_mat_bytes);
    __nv_bfloat16* d_stage_bf16 = nullptr;
    if (st->quant_fp8 || st->quant_nvfp4) {
        const size_t q_stage_bytes = std::max<size_t>({
            (size_t)(2u * inter) * E * sizeof(uint16_t),
            (size_t)E * tap_cols * sizeof(uint16_t),
            (size_t)(q_dim + 2u * kv_dim) * E * sizeof(uint16_t)
        });
        if (cudaMalloc(&d_stage_bf16, q_stage_bytes) != cudaSuccess) {
            close(fd);
            dflash2_free(st);
            return nullptr;
        }
    }

    auto load_bf16 = [&](const std::string& name, size_t expected_elems, const __nv_bfloat16** out_ptr) -> bool {
        const STTensorInfo* ti = find_tensor(name);
        if (!ti || ti->dtype != "BF16" || (ti->off1 - ti->off0) != expected_elems * 2ull) {
            fprintf(stderr, "dflash2: missing or mismatched tensor %s\n", name.c_str());
            return false;
        }
        __nv_bfloat16* dev = nullptr;
        if (!df_alloc(st, &dev, expected_elems)) return false;
        if (!pread_exact(fd, h_stage.data(), expected_elems * 2ull, data_base + ti->off0)) return false;
        if (cudaMemcpyAsync(dev, h_stage.data(), expected_elems * 2ull, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        *out_ptr = dev;
        return true;
    };

    auto load_stacked_linear = [&](const std::vector<std::string>& names,
                                   const std::vector<uint32_t>& rows_list,
                                   uint32_t K, uint32_t qmode, DFlash2Linear& out) -> bool {
        uint32_t total_N = 0;
        for (uint32_t r : rows_list) total_N += r;
        const size_t total_elems = (size_t)total_N * K;

        size_t off_bytes = 0;
        for (size_t i = 0; i < names.size(); ++i) {
            const STTensorInfo* ti = find_tensor(names[i]);
            const size_t part_bytes = (size_t)rows_list[i] * K * 2ull;
            if (!ti || ti->dtype != "BF16" || (ti->off1 - ti->off0) != part_bytes) {
                fprintf(stderr, "dflash2: missing or mismatched linear tensor %s\n", names[i].c_str());
                return false;
            }
            if (!pread_exact(fd, h_stage.data() + off_bytes, part_bytes, data_base + ti->off0)) return false;
            off_bytes += part_bytes;
        }

        if (qmode == DF2_QUANT_NVFP4 && (K & 255u) != 0u) qmode = DF2_QUANT_FP8;
        out.N = total_N;
        out.K = K;
        out.qmode = qmode;
        if (qmode == DF2_QUANT_BF16) {
            __nv_bfloat16* dev = nullptr;
            if (!df_alloc(st, &dev, total_elems)) return false;
            if (cudaMemcpyAsync(dev, h_stage.data(), total_elems * 2ull, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            cudaError_t serr = cudaStreamSynchronize(stream);
            if (serr != cudaSuccess) {
                fprintf(stderr, "dflash2: sync error %s\n", cudaGetErrorString(serr));
                return false;
            }
            out.data = dev;
            out.bscales = nullptr;
            out.scales = nullptr;
            return true;
        }
        if (qmode == DF2_QUANT_NVFP4) {
            uint8_t* q_dev = nullptr;
            uint8_t* bs_dev = nullptr;
            float* sc_dev = nullptr;
            if (!df_alloc(st, &q_dev, total_elems >> 1)) return false;
            if (!df_alloc(st, &bs_dev, total_elems >> 4)) return false;
            if (!df_alloc(st, &sc_dev, total_N)) return false;
            if (cudaMemcpyAsync(d_stage_bf16, h_stage.data(), total_elems * 2ull, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
            dflash2_bf16_to_nvfp4_rows_kernel<<<total_N, 256, 0, stream>>>(q_dev, bs_dev, sc_dev, d_stage_bf16, total_N, K);
            cudaError_t serr = cudaStreamSynchronize(stream);
            if (serr != cudaSuccess) {
                fprintf(stderr, "dflash2: sync error %s\n", cudaGetErrorString(serr));
                return false;
            }
            out.data = q_dev;
            out.bscales = bs_dev;
            out.scales = sc_dev;
            return true;
        }
        uint8_t* q_dev = nullptr;
        float* sc_dev = nullptr;
        if (!df_alloc(st, &q_dev, total_elems)) return false;
        if (!df_alloc(st, &sc_dev, total_N)) return false;
        if (cudaMemcpyAsync(d_stage_bf16, h_stage.data(), total_elems * 2ull, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
        dflash2_bf16_to_fp8_rows_kernel<<<total_N, 256, 0, stream>>>(q_dev, sc_dev, d_stage_bf16, total_N, K);
        if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
        out.data = q_dev;
        out.bscales = nullptr;
        out.scales = sc_dev;
        return true;
    };

    const uint32_t small_qmode = st->quant_fp8 ? DF2_QUANT_FP8 : DF2_QUANT_BF16;
    const uint32_t fc_qmode    = (st->quant_fp8 || st->quant_nvfp4) ? DF2_QUANT_FP8 : DF2_QUANT_BF16;
    const uint32_t layer_qmode = st->quant_nvfp4 ? DF2_QUANT_NVFP4 : small_qmode;

    bool ok = true;
    ok = ok && load_stacked_linear({"fc.weight"}, {E}, tap_cols, fc_qmode, st->fc);
    ok = ok && load_bf16("hidden_norm.weight", E, &st->hidden_norm);
    ok = ok && load_bf16("norm.weight", E, &st->final_norm);
    ok = ok && load_stacked_linear({"candidate_selector.hidden_projection.weight"},
                                   {cfg.selector_rank}, E, small_qmode, st->selector_proj);
    ok = ok && load_bf16("candidate_selector.predecessor_codebook", (size_t)cfg.vocab_size * cfg.selector_rank, &st->pred_codebook);
    ok = ok && load_bf16("candidate_selector.successor_codebook",   (size_t)cfg.vocab_size * cfg.selector_rank, &st->succ_codebook);

    const size_t layer_kv_elems = (size_t)st->ring_slots * kv_dim;
    st->session_kv_ring_elems = (size_t)cfg.num_layers * 2ull * layer_kv_elems;
    st->kv_ring_bytes = (size_t)st->max_batch * st->session_kv_ring_elems * sizeof(__nv_bfloat16);
    ok = ok && df_alloc(st, &st->kv_ring_base, (size_t)st->max_batch * st->session_kv_ring_elems, true);

    st->layers.resize(cfg.num_layers);
    for (uint32_t l = 0; ok && l < cfg.num_layers; ++l) {
        DFlash2LayerWeights& ly = st->layers[l];
        const std::string pfx = "layers." + std::to_string(l) + ".";
        ok = ok && load_bf16(pfx + "input_layernorm.weight", E, &ly.input_norm);
        ok = ok && load_bf16(pfx + "post_attention_layernorm.weight", E, &ly.post_attn_norm);
        ok = ok && load_bf16(pfx + "self_attn.q_norm.weight", cfg.head_dim, &ly.q_norm);
        ok = ok && load_bf16(pfx + "self_attn.k_norm.weight", cfg.head_dim, &ly.k_norm);
        ok = ok && load_stacked_linear(
            {pfx + "self_attn.q_proj.weight", pfx + "self_attn.k_proj.weight", pfx + "self_attn.v_proj.weight"},
            {q_dim, kv_dim, kv_dim}, E, layer_qmode, ly.qkv_proj);
        if (ok) {
            ly.kv_proj.N = 2u * kv_dim;
            ly.kv_proj.K = E;
            ly.kv_proj.qmode = ly.qkv_proj.qmode;
            if (ly.qkv_proj.qmode == DF2_QUANT_NVFP4) {
                ly.kv_proj.data    = (uint8_t*)ly.qkv_proj.data + (size_t)q_dim * (E >> 1);
                ly.kv_proj.bscales = ly.qkv_proj.bscales + (size_t)q_dim * (E >> 4);
                ly.kv_proj.scales  = ly.qkv_proj.scales + q_dim;
            } else if (ly.qkv_proj.qmode == DF2_QUANT_FP8) {
                ly.kv_proj.data    = (uint8_t*)ly.qkv_proj.data + (size_t)q_dim * E;
                ly.kv_proj.bscales = nullptr;
                ly.kv_proj.scales  = ly.qkv_proj.scales + q_dim;
            } else {
                ly.kv_proj.data    = (__nv_bfloat16*)ly.qkv_proj.data + (size_t)q_dim * E;
                ly.kv_proj.bscales = nullptr;
                ly.kv_proj.scales  = nullptr;
            }
        }
        ok = ok && load_stacked_linear({pfx + "self_attn.o_proj.weight"}, {E}, q_dim, layer_qmode, ly.o_proj);
        ok = ok && load_stacked_linear(
            {pfx + "mlp.gate_proj.weight", pfx + "mlp.up_proj.weight"},
            {inter, inter}, E, layer_qmode, ly.gate_up_proj);
        ok = ok && load_stacked_linear({pfx + "mlp.down_proj.weight"}, {E}, inter, layer_qmode, ly.down_proj);
        if (cfg.conv_kernel_size > 0u) {
            ok = ok && load_bf16(pfx + "attention_conv.base_kernel", (size_t)2u * cfg.conv_kernel_size * E, &ly.attn_conv_base);
            ok = ok && load_stacked_linear({pfx + "attention_conv.kernel_projection.weight"},
                                           {conv_proj_out}, E, small_qmode, ly.attn_conv_proj);
            ok = ok && load_bf16(pfx + "mlp_conv.base_kernel", (size_t)2u * cfg.conv_kernel_size * E, &ly.mlp_conv_base);
            ok = ok && load_stacked_linear({pfx + "mlp_conv.kernel_projection.weight"},
                                           {conv_proj_out}, E, small_qmode, ly.mlp_conv_proj);
        }
        ly.k_ring = st->kv_ring_base + (size_t)l * 2ull * layer_kv_elems;
        ly.v_ring = ly.k_ring + layer_kv_elems;
    }

    if (d_stage_bf16) cudaFree(d_stage_bf16);
    close(fd);

    /* Parse Sprint 25B/26B + chained 2-step/3-step DFlash2 env knobs */
    st->cost_model            = df2_cost_model_post24b_cached() ? 1u : 0u;
    st->single_damp           = df2_single_damp_env_cached() ? 1u : 0u;
    st->cal8_active           = df2_cal8_env_cached() ? 1u : 0u;
    st->cal_sqrt_active       = df2_cal_sqrt_env_cached() ? 1u : 0u;
    st->attn_splitk_enabled   = df2_attn_splitk_env_cached();
    st->attn_fast_enabled     = df2_attn_fast_env_cached();
    {
        const int mlp_opt = df2_env_int("SPARKLES_DF2_MLP_OPT", 1);
        st->gu_opt_mode    = df2_env_int("SPARKLES_DF2_GU_MODE",    0);
        st->down_opt_mode  = df2_env_int("SPARKLES_DF2_DOWN_MODE",  0);
        st->o_opt_mode     = df2_env_int("SPARKLES_DF2_O_MODE",     mlp_opt ? 3 : 0);
        st->qkv_opt_mode   = df2_env_int("SPARKLES_DF2_QKV_MODE",   0);
        st->conv_opt_mode  = df2_env_int("SPARKLES_DF2_CONV_MODE",  0);
        st->pass1_v2_mode  = df2_env_int("SPARKLES_DF2_PASS1_V2",   mlp_opt ? 1 : 0);
    }
    st->sampled_chain_enabled = df2_sampled_chain_env_cached();
    if (const char* ev = getenv("SPARKLES_DFLASH2_CHAIN")) {
        st->chain_enabled = (atoi(ev) != 0);
        if (!st->chain_enabled) st->max_chain_steps = 1u;
    }
    if (const char* ev = getenv("SPARKLES_DF2_MAX_CHAIN")) {
        const int mc = atoi(ev);
        if (mc <= 1) {
            st->max_chain_steps = 1u;
            st->chain_enabled   = false;
        } else if (mc == 2) {
            st->max_chain_steps = 2u;
        } else {
            st->max_chain_steps = 3u;
        }
    }
    if (const char* ev = getenv("SPARKLES_DF2_CHAIN_THRESH")) {
        const float v = (float)atof(ev);
        if (v >= 0.0f && v <= 1.0f) st->chain_thresh = v;
    } else if (const char* ev = getenv("SPARKLES_DFLASH2_CHAIN_THRESH")) {
        const float v = (float)atof(ev);
        if (v >= 0.0f && v <= 1.0f) st->chain_thresh = v;
    }
    if (const char* ev = getenv("SPARKLES_DF2_CHAIN3_THRESH")) {
        const float v = (float)atof(ev);
        if (v >= 0.0f && v <= 1.0f) st->chain3_thresh = v;
    }
    if (const char* ev = getenv("SPARKLES_DFLASH2_CHAIN_MINP")) {
        const float v = (float)atof(ev);
        if (v >= 0.0f && v <= 1.0f) st->chain_min_p = v;
    }
    if (const char* ev = getenv("SPARKLES_DFLASH2_CHAIN_DAMP")) {
        const float v = (float)atof(ev);
        if (v > 0.0f && v <= 1.0f) st->chain_step2_damp = v;
    }
    if (const char* ev = getenv("SPARKLES_DFLASH2_CHAIN_CONV_RESET")) {
        st->chain_conv_reset_row = (atoi(ev) != 0) ? 7u : 0u;
    }
    if (const char* ev = getenv("SPARKLES_DF2_TREE_CAP")) {
        const int v = atoi(ev);
        if (v >= 2 && v <= (int)DFLASH2_MAX_TREE) {
            st->tree_T_cap = (uint32_t)v;
            if (st->tree_T_cap <= 16u && st->max_chain_steps > 2u) {
                st->max_chain_steps = 2u;
            }
        }
    }

    /* Allocate device params, pinned host readback, and scratch buffers */
    const uint32_t blk      = cfg.block_size;
    const uint32_t num_pred = cfg.num_draft();
    const uint32_t MB       = st->max_batch;
    const uint32_t blk_cap  = std::max<uint32_t>(MB * DFLASH2_MAX_BATCH_W, DFLASH2_MAX_TREE);
    const uint32_t pred_cap = MB * num_pred;
    ok = ok && df_alloc(st, &st->d_params,     1u, true);
    ok = ok && (cudaHostAlloc(&st->h_draft_pinned, DFLASH2_MAX_TREE * sizeof(int32_t), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && (cudaHostAlloc(&st->h_chain_flag_pinned, sizeof(uint32_t), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && df_alloc(st, &st->d_draft_sample_cfg, (size_t)MB, true);
    ok = ok && (cudaHostAlloc(&st->h_draft_sample_cfg_pinned, (size_t)MB * sizeof(DFlash2DraftSampleCfg), cudaHostAllocDefault) == cudaSuccess);
    ok = ok && df_alloc(st, &st->d_draft_dists, (size_t)DFLASH2_MAX_DRAFT_DISTS, true);
    if (MB > 1u) {
        ok = ok && df_alloc(st, &st->d_batch_params, 1u, true);
        ok = ok && (cudaHostAlloc(&st->h_batch_params_pinned, sizeof(DFlash2BatchParams), cudaHostAllocDefault) == cudaSuccess);
        ok = ok && df_alloc(st, &st->d_batch_draft_dists, (size_t)MB * DFLASH2_MAX_DRAFT_DISTS, true);
    }
    ok = ok && df_alloc(st, &st->d_residual,   (size_t)blk_cap * E);
    ok = ok && df_alloc(st, &st->d_h,          (size_t)blk_cap * E);
    ok = ok && df_alloc(st, &st->d_pred_h,     (size_t)pred_cap * E);
    ok = ok && df_alloc(st, &st->d_h_in,       (size_t)blk_cap * E);
    ok = ok && df_alloc(st, &st->d_conv_coeff, (size_t)blk_cap * std::max(1u, conv_proj_out));
    ok = ok && df_alloc(st, &st->d_qkv,        (size_t)blk_cap * (q_dim + 2u * kv_dim));
    ok = ok && df_alloc(st, &st->d_q,          (size_t)blk_cap * q_dim);
    ok = ok && df_alloc(st, &st->d_k,          (size_t)kCtxChunkRows * kv_dim);
    ok = ok && df_alloc(st, &st->d_v,          (size_t)kCtxChunkRows * kv_dim);
    ok = ok && df_alloc(st, &st->d_attn_out,   (size_t)blk_cap * q_dim);
    if (cfg.head_dim == 128u && cfg.num_attention_heads == cfg.num_kv_heads * 8u) {
        const size_t max_pairs = (size_t)(DFLASH2_MAX_TREE >> 1); /* 16 pairs covers T=8, 16, 22, 32 */
        const size_t split_o_elems  = std::max((size_t)cfg.num_kv_heads * max_pairs * kDf2AttnSplitK * 16u * 128u,
                                               (size_t)kDf2AttnFastMaxSlots * 64u * 128u);
        const size_t split_ml_elems = std::max((size_t)cfg.num_kv_heads * max_pairs * kDf2AttnSplitK * 16u * 2u,
                                               (size_t)kDf2AttnFastMaxSlots * 64u * 2u);
        ok = ok && df_alloc(st, &st->d_attn_split_o,   split_o_elems);
        ok = ok && df_alloc(st, &st->d_attn_split_ml,  split_ml_elems);
        ok = ok && df_alloc(st, &st->d_attn_split_cnt, (size_t)kDf2AttnFastMaxSlots, true);
    }
    ok = ok && df_alloc(st, &st->d_sub_out,    (size_t)blk_cap * E);
    ok = ok && df_alloc(st, &st->d_gate_up,    (size_t)blk_cap * 2u * inter);
    ok = ok && df_alloc(st, &st->d_mlp_mid,    (size_t)blk_cap * inter);
    ok = ok && df_alloc(st, &st->d_h_sel,      (size_t)pred_cap * cfg.selector_rank);
    ok = ok && df_alloc(st, &st->d_ctx_proj,   (size_t)kCtxChunkRows * E);
    ok = ok && df_alloc(st, &st->d_ctx_h,      (size_t)kCtxChunkRows * E);
    ok = ok && df_alloc(st, &st->d_ctx_kv,     (size_t)kCtxChunkRows * 2u * kv_dim);
    if (st->quant_fp8 || st->quant_nvfp4) {
        ok = ok && df_alloc(st, &st->d_dequant_w, (size_t)256u * std::max(tap_cols, E));
    }
    ok = ok && df_alloc(st, &st->d_stage_vals, (size_t)pred_cap * kTopkBlocks * cfg.selector_top_k);
    ok = ok && df_alloc(st, &st->d_stage_ids,  (size_t)pred_cap * kTopkBlocks * cfg.selector_top_k);
    ok = ok && df_alloc(st, &st->d_cand_ids,   (size_t)pred_cap * cfg.selector_top_k);
    ok = ok && df_alloc(st, &st->d_unary_log,  (size_t)pred_cap * cfg.selector_top_k);
    const uint32_t pred_cap_pad = (pred_cap + 7u) & ~7u;
    ok = ok && df_alloc(st, &st->d_df_bp,      (size_t)pred_cap * kDfPrunedB * 32u);
    ok = ok && df_alloc(st, &st->d_df_delta,   (size_t)pred_cap_pad);
    ok = ok && df_alloc(st, &st->d_df_x8,      (size_t)pred_cap_pad * 512u);
    ok = ok && df_alloc(st, &st->d_df_x8_sum,  (size_t)pred_cap_pad);
    ok = ok && df_alloc(st, &st->d_pruned_cands, (size_t)pred_cap * kDfPrunedCTAs * kDfPrunedCtaK);
    ok = ok && df_alloc(st, &st->d_tree_taps_compact, (size_t)DFLASH2_MAX_TREE * tap_cols);
    ok = ok && df_alloc(st, &st->d_supp_ids,  (size_t)MB * DFLASH2_MAX_SUPP, true);
    ok = ok && df_alloc(st, &st->d_supp_meta, (size_t)MB * 4u, true);
    ok = ok && df_alloc(st, &st->d_gemv_split_buf, (size_t)std::max<size_t>(
        (size_t)3u * std::max<size_t>(q_dim + 2u * kv_dim, E) * 8u,
        (size_t)3u * 2048u * 32u));
    ok = ok && df_alloc(st, &st->d_gemv_split_cnt, (size_t)256u, true);

    const uint32_t req_short = g_df2_default_shortlist_vocab.load(std::memory_order_relaxed);
    st->shortlist_vocab = (req_short > 0u && req_short < cfg.vocab_size) ? req_short : 0u;
    if (ok) {
        for (uint32_t s = 0u; s < MB; ++s) {
            dflash2_supp_reset_session_kernel<<<1, 32, 0, stream>>>(
                st->d_supp_ids, st->d_supp_meta, st->d_params, st->d_batch_params,
                s, st->shortlist_vocab, cfg.vocab_size);
        }
    }

    /* Build compact 1-bit sign-only plane0 (63.6 MB) + FP16 meta0 (0.5 MB) for 2x faster Pass-1! */
    if (ok && st->pruned_plane01 != nullptr && st->pruned_meta01 != nullptr &&
        st->target_lm_head.dtype == Q4GB10_DTYPE_FP8_ROW && E == 2048u) {
        ok = ok && df_alloc(st, &st->d_df_plane0, (size_t)cfg.vocab_size * 16ull);
        ok = ok && df_alloc(st, &st->d_df_meta0,  (size_t)cfg.vocab_size);
        if (ok) {
            const uint32_t grid = (cfg.vocab_size + 15u) >> 4; /* 256 threads = 8 warps = 16 rows/CTA */
            dflash2_build_1bit_plane0_kernel<<<grid, 256, 0, stream>>>(
                st->d_df_plane0, st->d_df_meta0, st->pruned_plane01, st->pruned_meta01, cfg.vocab_size);
            if (cudaStreamSynchronize(stream) != cudaSuccess) ok = false;
        }
    }

    if (!ok) {
        dflash2_free(st);
        return nullptr;
    }

    /* Track 36B: Prefer max SMEM carveout on SM121 for high-occupancy NVFP4/FP8/Attn/Pass1 draft kernels */
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_kernel,               cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<1, 4>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<2, 2>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<2, 1>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_opt_kernel<4, 1>,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gemv_tc_kw4_kernel,                     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gemv_tc_splitk_kernel<3>,               cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gemv_tc_splitk_kernel<2>,               cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gemv_tc_splitk_kernel<1>,               cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_qkv_split_tc_kernel,                    cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_qkv_split_tc_opt_kernel<2>,             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_qkv_split_tc_opt_kernel<1>,             cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_fp8_gemv_tc_n16_splitk3_kernel,               cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_pruned_pass1_topk_c1_1bit_int8tc_v2_kernel,   cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_block_attention_d128_gqa8_tc_fast_kernel,     cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<3>,      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_gate_up_swiglu_tc_batch_kernel<4>,      cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
    cudaFuncSetAttribute(dflash2_nvfp4_qkv_split_tc_batch_kernel<4>,           cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);

    /* Warm up and capture draft CUDA Graph (with CUDA 13.5 Conditional IF nodes for chained Step-2 & Step-3!) */
    if (use_cuda_graph) {
        const bool can_chain_graph  = st->chain_enabled && cfg.block_size == 8u && cfg.num_draft() == 7u;
        const bool can_chain3_graph = can_chain_graph && (st->max_chain_steps >= 3u);
        dflash2_set_params_kernel<<<1, 32, 0, stream>>>(
            st->d_params, 0, cfg.mask_token_id, blk, 0,
            st->d_supp_ids, st->d_supp_meta, st->shortlist_vocab, cfg.vocab_size,
            can_chain_graph ? 1u : 0u, st->d_draft_sample_cfg, 1u, can_chain3_graph ? 1u : 0u);
        if (!enqueue_dflash2_draft_pass(st, stream)) {
            dflash2_free(st);
            return nullptr;
        }
        if (can_chain_graph) {
            dflash2_chain_gate_eager_kernel<<<1, 32, 0, stream>>>(
                st->d_params, cfg.mask_token_id, -1.0f, -1.0f);
            if (!enqueue_dflash2_step2_pass(st, stream)) {
                dflash2_free(st);
                return nullptr;
            }
            if (can_chain3_graph) {
                dflash2_chain3_gate_eager_kernel<<<1, 32, 0, stream>>>(
                    st->d_params, cfg.mask_token_id, -1.0f, -1.0f);
                if (!enqueue_dflash2_step3_pass(st, stream)) {
                    dflash2_free(st);
                    return nullptr;
                }
            }
        }
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            dflash2_free(st);
            return nullptr;
        }

        bool captured_cond = false;
#if CUDART_VERSION >= 12080
        if (can_chain_graph) {
            cudaGraph_t graph = nullptr;
            cudaGraphConditionalHandle chain_handle{};
            cudaGraphConditionalHandle chain3_handle{};
            bool handles_ok = (cudaGraphCreate(&graph, 0) == cudaSuccess) &&
                              (cudaGraphConditionalHandleCreate(&chain_handle, graph, 0, 0) == cudaSuccess);
            if (handles_ok && can_chain3_graph) {
                handles_ok = (cudaGraphConditionalHandleCreate(&chain3_handle, graph, 0, 0) == cudaSuccess);
            }
            if (handles_ok) {
                cudaGraph_t step2_body = nullptr;
                cudaGraph_t step3_body = nullptr;
                bool gok = true;
                auto add_if_node = [&](cudaGraphConditionalHandle hnd, cudaGraph_t& out_body) -> bool {
                    cudaStreamCaptureStatus cap_status{};
                    cudaGraph_t cap_g = nullptr;
                    const cudaGraphNode_t* deps = nullptr;
                    size_t dep_count = 0;
#if CUDART_VERSION >= 13000
                    const cudaGraphEdgeData* edges = nullptr;
                    cudaError_t info_err = cudaStreamGetCaptureInfo(
                        stream, &cap_status, nullptr, &cap_g, &deps, &edges, &dep_count);
#else
                    cudaError_t info_err = cudaStreamGetCaptureInfo(
                        stream, &cap_status, nullptr, &cap_g, &deps, &dep_count);
#endif
                    if (info_err != cudaSuccess) return false;
                    cudaGraphNodeParams np{};
                    np.type = cudaGraphNodeTypeConditional;
                    np.conditional.handle = hnd;
                    np.conditional.type = cudaGraphCondTypeIf;
                    np.conditional.size = 1u;
                    cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
                    cudaError_t aerr = cudaGraphAddNode(&cnode, cap_g, deps, edges, dep_count, &np);
                    if (aerr == cudaSuccess) {
                        out_body = np.conditional.phGraph_out[0];
                        aerr = cudaStreamUpdateCaptureDependencies(
                            stream, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies);
                    }
#else
                    cudaError_t aerr = cudaGraphAddNode(&cnode, cap_g, deps, dep_count, &np);
                    if (aerr == cudaSuccess) {
                        out_body = np.conditional.phGraph_out[0];
                        aerr = cudaStreamUpdateCaptureDependencies(
                            stream, &cnode, 1, cudaStreamSetCaptureDependencies);
                    }
#endif
                    return (aerr == cudaSuccess && out_body != nullptr);
                };

                if (cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    gok = enqueue_dflash2_draft_pass(st, stream);
                    if (gok) {
                        dflash2_chain_gate_kernel<<<1, 32, 0, stream>>>(
                            chain_handle, st->d_params, cfg.mask_token_id, st->chain_thresh, st->chain_min_p);
                        gok = add_if_node(chain_handle, step2_body);
                    }
                    if (gok && can_chain3_graph) {
                        dflash2_chain3_gate_kernel<<<1, 32, 0, stream>>>(
                            chain3_handle, st->d_params, cfg.mask_token_id, st->chain3_thresh, st->chain_min_p);
                        gok = add_if_node(chain3_handle, step3_body);
                    }
                    cudaGraph_t out_g = nullptr;
                    cudaError_t end_err = cudaStreamEndCapture(stream, &out_g);
                    if (!gok || end_err != cudaSuccess) gok = false;
                } else {
                    gok = false;
                }

                if (gok && step2_body &&
                    cudaStreamBeginCaptureToGraph(stream, step2_body, nullptr, nullptr, 0,
                                                  cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool s2ok = enqueue_dflash2_step2_pass(st, stream);
                    cudaGraph_t bout = nullptr;
                    cudaError_t berr = cudaStreamEndCapture(stream, &bout);
                    if (!s2ok || berr != cudaSuccess) gok = false;
                } else {
                    gok = false;
                }

                if (gok && can_chain3_graph) {
                    if (step3_body &&
                        cudaStreamBeginCaptureToGraph(stream, step3_body, nullptr, nullptr, 0,
                                                      cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        bool s3ok = enqueue_dflash2_step3_pass(st, stream);
                        cudaGraph_t bout3 = nullptr;
                        cudaError_t berr3 = cudaStreamEndCapture(stream, &bout3);
                        if (!s3ok || berr3 != cudaSuccess) gok = false;
                    } else {
                        gok = false;
                    }
                }

                if (gok && cudaGraphInstantiate(&st->draft_graph_exec, graph, 0) == cudaSuccess) {
                    st->draft_graph = graph;
                    st->graph_ready = true;
                    captured_cond   = true;
                } else {
                    fprintf(stderr, "dflash2: chained Step-2/Step-3 IF graph capture failed, falling back\n");
                    cudaGraphDestroy(graph);
                }
            } else if (graph) {
                cudaGraphDestroy(graph);
            }
        }
#endif
        (void)cudaGetLastError();
        if (!captured_cond) {
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                bool gok = enqueue_dflash2_draft_pass(st, stream);
                cudaError_t end_err = cudaStreamEndCapture(stream, &st->draft_graph);
                if (gok && end_err == cudaSuccess &&
                    cudaGraphInstantiate(&st->draft_graph_exec, st->draft_graph, 0) == cudaSuccess) {
                    st->graph_ready = true;
                } else {
                    fprintf(stderr, "dflash2: draft CUDA Graph capture failed (%s), falling back to eager\n",
                            cudaGetErrorString(end_err));
                    if (st->draft_graph) {
                        cudaGraphDestroy(st->draft_graph);
                        st->draft_graph = nullptr;
                    }
                }
            }
        }
        cudaMemsetAsync(st->kv_ring_base, 0, st->kv_ring_bytes, stream);
        dflash2_reset_chain_stats_kernel<<<1, 32, 0, stream>>>(st->d_params);
        for (uint32_t s = 0u; s < MB; ++s) {
            dflash2_supp_reset_session_kernel<<<1, 32, 0, stream>>>(
                st->d_supp_ids, st->d_supp_meta, st->d_params, st->d_batch_params,
                s, st->shortlist_vocab, cfg.vocab_size);
        }
        cudaStreamSynchronize(stream);
    }

    if (dflash2_cost_v39_enabled()) {
        dflash2_apply_v39_cost_table(stream);
        cudaStreamSynchronize(stream);
    } else if (dflash2_batch_cost_trellis_enabled()) {
        dflash2_apply_trellis_batch_cost_table(stream);
        cudaStreamSynchronize(stream);
    }
    {
        float conf_alpha = 0.0f;
        if (const char* ev = getenv("SPARKLES_S40D_DF2_CONF_ALPHA")) {
            conf_alpha = (float)atof(ev);
            if (conf_alpha < 0.0f) conf_alpha = 0.0f;
            if (conf_alpha > 1.0f) conf_alpha = 1.0f;
        }
        uint32_t b4_cap = DFLASH2_MAX_BATCH_DRAFT;
        if (const char* ev = getenv("SPARKLES_S40D_DF2_B4_KD_CAP")) {
            int v = atoi(ev);
            if (v >= 1 && v <= (int)DFLASH2_MAX_BATCH_DRAFT) b4_cap = (uint32_t)v;
        }
        cudaMemcpyToSymbolAsync(kDf2BatchConfAlphaDev, &conf_alpha, sizeof(float), 0u, cudaMemcpyHostToDevice, stream);
        cudaMemcpyToSymbolAsync(kDf2BatchB4KdCapDev,   &b4_cap,     sizeof(uint32_t), 0u, cudaMemcpyHostToDevice, stream);
        cudaStreamSynchronize(stream);
    }

    if (out_gpu_bytes) *out_gpu_bytes = st->gpu_bytes;
    return st;
}

void dflash2_free(DFlash2State* st) {
    if (!st) return;
    if (st->tree_commit_vst_graph_exec) cudaGraphExecDestroy(st->tree_commit_vst_graph_exec);
    if (st->tree_commit_vst_graph) cudaGraphDestroy(st->tree_commit_vst_graph);
    if (st->commit_vst_graph_exec) cudaGraphExecDestroy(st->commit_vst_graph_exec);
    if (st->commit_vst_graph) cudaGraphDestroy(st->commit_vst_graph);
    if (st->draft_graph_exec) cudaGraphExecDestroy(st->draft_graph_exec);
    if (st->draft_graph) cudaGraphDestroy(st->draft_graph);
    for (uint32_t b = 0u; b <= DFLASH2_MAX_BATCH; ++b) {
        if (st->batch_draft_graph_exec[b]) cudaGraphExecDestroy(st->batch_draft_graph_exec[b]);
        if (st->batch_draft_graph[b]) cudaGraphDestroy(st->batch_draft_graph[b]);
    }
    for (uint32_t s = 0u; s < DFlash2State::kBatchCommitGraphSlots; ++s) {
        if (st->batch_commit_cache[s].exec) cudaGraphExecDestroy(st->batch_commit_cache[s].exec);
        if (st->batch_commit_cache[s].graph) cudaGraphDestroy(st->batch_commit_cache[s].graph);
    }
    if (st->h_draft_sample_cfg_pinned) cudaFreeHost(st->h_draft_sample_cfg_pinned);
    if (st->h_batch_params_pinned) cudaFreeHost(st->h_batch_params_pinned);
    if (st->h_chain_flag_pinned) cudaFreeHost(st->h_chain_flag_pinned);
    if (st->h_draft_pinned) cudaFreeHost(st->h_draft_pinned);
    for (void* p : st->owned_dev) cudaFree(p);
    delete st;
}

void dflash2_reset(DFlash2State* st, cudaStream_t stream) {
    if (!st) return;
    cudaMemsetAsync(st->kv_ring_base, 0, st->kv_ring_bytes, stream);
    if (st->d_params) {
        dflash2_reset_chain_stats_kernel<<<1, 32, 0, stream>>>(st->d_params);
    }
    if (st->d_batch_params) {
        dflash2_reset_batch_chain_stats_kernel<<<1, 32, 0, stream>>>(st->d_batch_params);
    }
    if (st->d_supp_ids && st->d_supp_meta) {
        for (uint32_t s = 0u; s < st->max_batch; ++s) {
            dflash2_supp_reset_session_kernel<<<1, 32, 0, stream>>>(
                st->d_supp_ids, st->d_supp_meta, st->d_params, st->d_batch_params,
                s, st->shortlist_vocab, st->cfg.vocab_size);
        }
    }
    for (uint32_t s = 0u; s < st->max_batch; ++s) {
        dflash2_clear_lev_session_kernel<<<1, 32, 0, stream>>>(
            st->d_draft_sample_cfg, st->d_draft_dists, st->d_batch_draft_dists, s);
    }
}

void dflash2_reset_session(DFlash2State* st, uint32_t sess, cudaStream_t stream) {
    if (!st || sess >= st->max_batch) return;
    cudaMemsetAsync(
        st->kv_ring_base + (size_t)sess * st->session_kv_ring_elems,
        0, st->session_kv_ring_elems * sizeof(__nv_bfloat16), stream);
    if (st->d_supp_ids && st->d_supp_meta) {
        dflash2_supp_reset_session_kernel<<<1, 32, 0, stream>>>(
            st->d_supp_ids, st->d_supp_meta, st->d_params, st->d_batch_params,
            sess, st->shortlist_vocab, st->cfg.vocab_size);
    }
    dflash2_clear_lev_session_kernel<<<1, 32, 0, stream>>>(
        st->d_draft_sample_cfg, st->d_draft_dists, st->d_batch_draft_dists, sess);
}

void dflash2_clear_draft_dists_session(DFlash2State* st, uint32_t sess, cudaStream_t stream) {
    if (!st || sess >= st->max_batch) return;
    dflash2_clear_lev_session_kernel<<<1, 32, 0, stream>>>(
        st->d_draft_sample_cfg, st->d_draft_dists, st->d_batch_draft_dists, sess);
}

const DFlash2Config& dflash2_config(const DFlash2State* st) { return st->cfg; }
uint32_t dflash2_shortlist_vocab(const DFlash2State* st) { return st ? st->shortlist_vocab : 0u; }

void dflash2_observe_tokens_session(
    DFlash2State* st,
    uint32_t sess,
    const int32_t* d_tokens,
    uint32_t count,
    cudaStream_t stream)
{
    if (!st || !d_tokens || count == 0u || sess >= st->max_batch ||
        st->shortlist_vocab == 0u || st->shortlist_vocab >= st->cfg.vocab_size ||
        !st->d_supp_ids || !st->d_supp_meta) {
        return;
    }
    dflash2_supp_observe_tokens_kernel<<<1, 32, 0, stream>>>(
        st->d_supp_ids, st->d_supp_meta, d_tokens, count, sess,
        st->shortlist_vocab, st->cfg.vocab_size);
}

bool dflash2_commit_taps_session(
    DFlash2State* st,
    uint32_t sess,
    const __nv_bfloat16* d_taps,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream)
{
    if (!st || rows == 0u || sess >= st->max_batch) return true;
    const DFlash2Config& cfg = st->cfg;
    const uint32_t E = cfg.hidden_size;
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t tap_cols = cfg.num_taps() * E;
    const size_t sess_off = (size_t)sess * st->session_kv_ring_elems;

    uint32_t skip = 0u;
    if (rows > st->ring_slots) skip = rows - st->ring_slots;

    for (uint32_t off = skip; off < rows; off += kCtxChunkRows) {
        const uint32_t n = std::min(kCtxChunkRows, rows - off);
        const __nv_bfloat16* taps_chunk = d_taps + (uint64_t)off * tap_cols;

        if (!dflash2_linear_forward(st, st->d_ctx_proj, st->fc, taps_chunk, n, stream)) return false;
        df2_pdl_launch(dflash2_rms_norm_kernel, dim3(n), dim3(256), 0, stream,
            st->d_ctx_proj, st->hidden_norm, st->d_ctx_h, E, cfg.rms_norm_eps);

        if (cfg.head_dim == 128u && cfg.num_layers <= DFLASH2_MAX_LAYERS &&
            (size_t)cfg.num_layers * n <= kCtxChunkRows) {
            DFlash2MultiLayerKvRingArgs kv_args{};
            for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
                const DFlash2LayerWeights& ly = st->layers[l];
                __nv_bfloat16* layer_kv = st->d_ctx_kv + (size_t)l * n * (2u * kv_dim);
                if (!dflash2_linear_forward(st, layer_kv, ly.kv_proj, st->d_ctx_h, n, stream, l == 0u)) return false;
                kv_args.k_norm[l] = ly.k_norm;
                kv_args.k_ring[l] = ly.k_ring + sess_off;
                kv_args.v_ring[l] = ly.v_ring + sess_off;
            }
            df2_pdl_launch(dflash2_kv_split_norm_rope_store_multi_kernel<0>,
                dim3(n, cfg.num_kv_heads, cfg.num_layers), dim3(64), 0, stream,
                st->d_ctx_kv, kv_args, (const DFlash2VerifyState*)nullptr, (const DFlash2TreeVerifyState*)nullptr,
                start_pos + (int64_t)off, n, cfg.num_kv_heads, st->ring_slots, cfg.rms_norm_eps, st->rope);
        } else {
            for (uint32_t l = 0; l < cfg.num_layers; ++l) {
                const DFlash2LayerWeights& ly = st->layers[l];
                if (!dflash2_linear_forward(st, st->d_ctx_kv, ly.kv_proj, st->d_ctx_h, n, stream)) return false;
                dflash2_split_qkv_kernel<<<dim3(n, (2u * kv_dim + 255u) / 256u), 256, 0, stream>>>(
                    st->d_ctx_kv, nullptr, st->d_k, st->d_v, 0u, kv_dim);
                dflash2_rms_norm_kernel<<<n * cfg.num_kv_heads, 128, 0, stream>>>(
                    st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
                dflash2_neox_rope_kernel<<<dim3(n, cfg.num_kv_heads), 128, 0, stream>>>(
                    st->d_k, nullptr, cfg.num_kv_heads, 0u, cfg.head_dim,
                    nullptr, start_pos + (int64_t)off, st->rope);
                dflash2_store_ring_kv_kernel<<<dim3(n, (kv_dim + 255u) / 256u), 256, 0, stream>>>(
                    st->d_k, st->d_v, ly.k_ring + sess_off, ly.v_ring + sess_off,
                    start_pos + (int64_t)off, st->ring_slots, kv_dim);
            }
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dflash2_commit_taps(
    DFlash2State* st,
    const __nv_bfloat16* d_taps,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream)
{
    return dflash2_commit_taps_session(st, 0u, d_taps, rows, start_pos, stream);
}

static void dflash2_fill_draft_sample_cfg(
    DFlash2DraftSampleCfg& out,
    const SamplingRowParams* sp,
    const uint32_t* d_presence_bits,
    uint32_t presence_words)
{
    memset(&out, 0, sizeof(out));
    const DFlash2LeviathanEnvConfig& env = df2_leviathan_env_cached();
    if (!env.enabled || !sp || df2_sampling_is_greedy(*sp)) {
        out.active = 0u;
        return;
    }
    out.active           = 1u;
    out.target_temp      = sp->temperature;
    out.target_top_p     = sp->top_p;
    out.target_min_p     = sp->min_p;
    out.target_top_k     = sp->top_k;
    out.seed             = sp->seed;
    out.counter          = sp->counter;
    out.draft_tau        = env.draft_tau;
    out.slot_tau_slope   = env.slot_tau_slope;
    out.draft_topk       = env.draft_topk;
    out.presence_penalty = sp->presence_penalty;
    out.presence_slot    = sp->presence_slot;
    out.presence_words   = presence_words;
    out.apply_presence   = env.apply_presence ? 1u : 0u;
    out.d_presence_bits  = d_presence_bits;
    out.extra_pres_cnt   = 0u;
}

bool dflash2_leviathan_shape_enabled() {
    return df2_leviathan_env_cached().enabled;
}

DFlash2LeviathanEnvConfig dflash2_get_leviathan_env_config() {
    return df2_leviathan_env_cached();
}

bool dflash2_cost_model_post24b() {
    return df2_cost_model_post24b_cached();
}

bool dflash2_sampled_chain_enabled() {
    return df2_sampled_chain_env_cached();
}

bool dflash2_single_damp_enabled() {
    return df2_single_damp_env_cached();
}

static bool dflash2_propose_batch_impl(
    DFlash2State* st,
    uint32_t B,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    const SamplingRowParams* h_sampling,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    cudaStream_t stream,
    bool allow_chain)
{
    if (!st || B < 1u || B > st->max_batch || !st->d_batch_params || !st->h_batch_params_pinned) return false;
    const uint32_t blk = st->cfg.block_size;
    bool any_lev_active = false;
    for (uint32_t s = 0u; s < B; ++s) {
        st->h_batch_params_pinned->prefix_len[s] = h_prefix_lens[s];
        st->h_batch_params_pinned->block_ids[s * blk] = h_anchor_tokens[s];
        for (uint32_t t = 1u; t < blk; ++t) {
            st->h_batch_params_pinned->block_ids[s * blk + t] = st->cfg.mask_token_id;
        }
        if (st->h_draft_sample_cfg_pinned) {
            dflash2_fill_draft_sample_cfg(
                st->h_draft_sample_cfg_pinned[s],
                h_sampling ? (h_sampling + s) : nullptr,
                d_presence_bits, presence_words);
            if (st->h_draft_sample_cfg_pinned[s].active != 0u) any_lev_active = true;
        }
    }
    if (st->d_draft_sample_cfg && st->h_draft_sample_cfg_pinned) {
        if (cudaMemcpyAsync(st->d_draft_sample_cfg, st->h_draft_sample_cfg_pinned,
                            (size_t)B * sizeof(DFlash2DraftSampleCfg),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
    }
    st->h_batch_params_pinned->chain_allowed = (!any_lev_active && allow_chain && st->chain_enabled) ? 1u : 0u;
    if (cudaMemcpyAsync(st->d_batch_params, st->h_batch_params_pinned,
                        offsetof(DFlash2BatchParams, chain_trigger_count), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    dflash2_batch_prep_supp_kernel<<<1, 32, 0, stream>>>(
        st->d_batch_params, st->d_supp_ids, st->d_supp_meta,
        B, blk, st->shortlist_vocab, st->cfg.vocab_size);
    if (st->use_cuda_graph) {
        if (!st->batch_graph_ready[B]) {
            const bool can_chain = st->chain_enabled && st->cfg.block_size == 8u && st->cfg.num_draft() == 7u && (B <= 3u);
            /* Warm up Step-1 + Step-2 once eagerly before conditional graph capture */
            if (!enqueue_dflash2_draft_pass_batch(st, B, stream)) return false;
            if (can_chain) {
                dflash2_batch_chain_gate_eager_kernel<<<1, 32, 0, stream>>>(
                    st->d_batch_params, B, blk, st->cfg.mask_token_id, -1.0f, -1.0f);
                if (!enqueue_dflash2_step2_pass_batch(st, B, stream)) return false;
                dflash2_reset_batch_chain_stats_kernel<<<1, 32, 0, stream>>>(st->d_batch_params);
            }
            cudaError_t serr = cudaStreamSynchronize(stream);
            if (serr != cudaSuccess) {
                fprintf(stderr, "dflash2: sync error %s\n", cudaGetErrorString(serr));
                return false;
            }
            bool captured_cond = false;
#if CUDART_VERSION >= 12080
            if (can_chain) {
                cudaGraph_t graph = nullptr;
                cudaGraphConditionalHandle chain_handle{};
                if (cudaGraphCreate(&graph, 0) == cudaSuccess &&
                    cudaGraphConditionalHandleCreate(&chain_handle, graph, 0, 0) == cudaSuccess) {
                    cudaGraph_t step2_body = nullptr;
                    bool gok = true;
                    if (cudaStreamBeginCaptureToGraph(stream, graph, nullptr, nullptr, 0,
                                                      cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        gok = enqueue_dflash2_draft_pass_batch(st, B, stream);
                        if (gok) {
                            dflash2_batch_chain_gate_kernel<<<1, 32, 0, stream>>>(
                                chain_handle, st->d_batch_params, B, blk, st->cfg.mask_token_id,
                                st->chain_thresh, st->chain_min_p);
                            cudaStreamCaptureStatus cap_status{};
                            cudaGraph_t cap_g = nullptr;
                            const cudaGraphNode_t* deps = nullptr;
                            size_t dep_count = 0;
#if CUDART_VERSION >= 13000
                            const cudaGraphEdgeData* edges = nullptr;
                            cudaError_t info_err = cudaStreamGetCaptureInfo(
                                stream, &cap_status, nullptr, &cap_g, &deps, &edges, &dep_count);
#else
                            cudaError_t info_err = cudaStreamGetCaptureInfo(
                                stream, &cap_status, nullptr, &cap_g, &deps, &dep_count);
#endif
                            if (info_err != cudaSuccess) {
                                gok = false;
                            } else {
                                cudaGraphNodeParams np{};
                                np.type = cudaGraphNodeTypeConditional;
                                np.conditional.handle = chain_handle;
                                np.conditional.type = cudaGraphCondTypeIf;
                                np.conditional.size = 1u;
                                cudaGraphNode_t cnode = nullptr;
#if CUDART_VERSION >= 13000
                                cudaError_t aerr = cudaGraphAddNode(&cnode, cap_g, deps, edges, dep_count, &np);
                                if (aerr == cudaSuccess) {
                                    step2_body = np.conditional.phGraph_out[0];
                                    aerr = cudaStreamUpdateCaptureDependencies(
                                        stream, &cnode, nullptr, 1, cudaStreamSetCaptureDependencies);
                                }
#else
                                cudaError_t aerr = cudaGraphAddNode(&cnode, cap_g, deps, dep_count, &np);
                                if (aerr == cudaSuccess) {
                                    step2_body = np.conditional.phGraph_out[0];
                                    aerr = cudaStreamUpdateCaptureDependencies(
                                        stream, &cnode, 1, cudaStreamSetCaptureDependencies);
                                }
#endif
                                if (aerr != cudaSuccess || !step2_body) gok = false;
                            }
                        }
                        cudaGraph_t out_g = nullptr;
                        cudaError_t end_err = cudaStreamEndCapture(stream, &out_g);
                        if (!gok || end_err != cudaSuccess) gok = false;
                    } else {
                        gok = false;
                    }

                    if (gok && step2_body &&
                        cudaStreamBeginCaptureToGraph(stream, step2_body, nullptr, nullptr, 0,
                                                      cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        bool s2ok = enqueue_dflash2_step2_pass_batch(st, B, stream);
                        cudaGraph_t bout = nullptr;
                        cudaError_t berr = cudaStreamEndCapture(stream, &bout);
                        if (s2ok && berr == cudaSuccess &&
                            cudaGraphInstantiate(&st->batch_draft_graph_exec[B], graph, 0) == cudaSuccess) {
                            st->batch_draft_graph[B] = graph;
                            st->batch_graph_ready[B] = true;
                            captured_cond = true;
                        } else {
                            cudaGraphDestroy(graph);
                        }
                    } else {
                        cudaGraphDestroy(graph);
                    }
                } else if (graph) {
                    cudaGraphDestroy(graph);
                }
            }
#endif
            (void)cudaGetLastError();
            if (!captured_cond) {
                if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                    bool gok = enqueue_dflash2_draft_pass_batch(st, B, stream);
                    cudaError_t end_err = cudaStreamEndCapture(stream, &st->batch_draft_graph[B]);
                    if (gok && end_err == cudaSuccess &&
                        cudaGraphInstantiate(&st->batch_draft_graph_exec[B], st->batch_draft_graph[B], 0) == cudaSuccess) {
                        st->batch_graph_ready[B] = true;
                    } else {
                        if (st->batch_draft_graph[B]) {
                            cudaGraphDestroy(st->batch_draft_graph[B]);
                            st->batch_draft_graph[B] = nullptr;
                        }
                        (void)cudaGetLastError();
                        return enqueue_dflash2_draft_batch_eager(st, B, stream);
                    }
                } else {
                    (void)cudaGetLastError();
                    return enqueue_dflash2_draft_batch_eager(st, B, stream);
                }
            }
        }
        return cudaGraphLaunch(st->batch_draft_graph_exec[B], stream) == cudaSuccess;
    }
    return enqueue_dflash2_draft_batch_eager(st, B, stream);
}

bool dflash2_propose_batch(
    DFlash2State* st,
    uint32_t B,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    cudaStream_t stream,
    bool allow_chain)
{
    return dflash2_propose_batch_impl(
        st, B, h_anchor_tokens, h_prefix_lens, nullptr, nullptr, 0u, stream, allow_chain);
}

bool dflash2_propose_batch_sampled(
    DFlash2State* st,
    uint32_t B,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    const SamplingRowParams* h_sampling,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    cudaStream_t stream,
    bool allow_chain)
{
    return dflash2_propose_batch_impl(
        st, B, h_anchor_tokens, h_prefix_lens, h_sampling, d_presence_bits, presence_words, stream, allow_chain);
}

const DFlash2DraftDist* dflash2_batch_draft_dists_dev(const DFlash2State* st) {
    return st ? st->d_batch_draft_dists : nullptr;
}

void dflash2_get_batch_chain_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream)
{
    if (out_triggers) *out_triggers = 0ull;
    if (out_evals)    *out_evals    = 0ull;
    if (!st || !st->d_batch_params) return;
    uint64_t trig = 0ull, evals = 0ull;
    if (cudaMemcpyAsync(&trig,  &st->d_batch_params->chain_trigger_count, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaMemcpyAsync(&evals, &st->d_batch_params->chain_eval_count,    sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        if (out_triggers) *out_triggers = trig;
        if (out_evals)    *out_evals    = evals;
    }
}

bool dflash2_read_batch_drafts_and_policy(
    DFlash2State* st,
    uint32_t B,
    DFlash2BatchParams* h_out,
    cudaStream_t stream)
{
    if (!st || !h_out || B < 1u || B > st->max_batch || !st->d_batch_params || !st->h_batch_params_pinned) return false;
    if (cudaMemcpyAsync(st->h_batch_params_pinned, st->d_batch_params,
                        sizeof(DFlash2BatchParams), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    memcpy(h_out, st->h_batch_params_pinned, sizeof(DFlash2BatchParams));
    return true;
}

static bool dflash2_batch_commit_fused_enabled() {
    static const bool enabled = []() -> bool {
        const char* ev = getenv("SPARKLES_DF2_BATCH_COMMIT_FUSED");
        if (ev != nullptr && (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

static bool dflash2_batch_commit_graph_enabled() {
    static const bool enabled = []() -> bool {
        const char* ev = getenv("SPARKLES_DF2_BATCH_COMMIT_GRAPH");
        if (ev != nullptr && (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0)) {
            return false;
        }
        return true;
    }();
    return enabled;
}

/* Chunk T > 32 into <=32-row pure Tensor-Core slices (zero cuBLAS, 100% CUDA Graph safe). */
static bool dflash2_linear_forward_tc_chunked(
    DFlash2State* st,
    __nv_bfloat16* out,
    const DFlash2Linear& w,
    const __nv_bfloat16* x,
    uint32_t T,
    cudaStream_t stream)
{
    constexpr uint32_t kMaxTcRows = DFLASH2_MAX_BATCH * DFLASH2_MAX_BLOCK; /* 32 */
    if (T <= kMaxTcRows || w.qmode == DF2_QUANT_BF16) {
        return dflash2_linear_forward(st, out, w, x, T, stream);
    }
    uint32_t off = 0u;
    while (off < T) {
        const uint32_t chunk = std::min<uint32_t>(kMaxTcRows, T - off);
        if (!dflash2_linear_forward(
                st,
                out + (size_t)off * w.N,
                w,
                x + (size_t)off * w.K,
                chunk,
                stream)) {
            return false;
        }
        off += chunk;
    }
    return true;
}

static bool enqueue_dflash2_commit_taps_batch_from_vst(
    DFlash2State* st,
    const DFlash2BatchVerifyState* d_bvst,
    const __nv_bfloat16* d_taps_step_major,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    bool prep_next_draft,
    bool allow_chain,
    bool preserve_lev)
{
    const DFlash2Config& cfg = st->cfg;
    const uint32_t T      = B * (kd + 1u);
    const uint32_t E      = cfg.hidden_size;
    const uint32_t kv_dim = cfg.kv_dim();
    const bool use_fused = dflash2_batch_commit_fused_enabled() &&
                           cfg.head_dim == 128u &&
                           cfg.num_layers <= DFLASH2_MAX_LAYERS &&
                           T <= kCtxChunkRows;

    if (use_fused) {
        if (!dflash2_linear_forward_tc_chunked(st, st->d_ctx_proj, st->fc, d_taps_step_major, T, stream)) return false;
        dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_ctx_proj, st->hidden_norm, st->d_ctx_h, E, cfg.rms_norm_eps);

        DFlash2MultiLayerKvRingArgs kv_args{};
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            kv_args.k_norm[l] = st->layers[l].k_norm;
            kv_args.k_ring[l] = st->layers[l].k_ring;
            kv_args.v_ring[l] = st->layers[l].v_ring;
        }
        const uint32_t max_l_chunk = std::max<uint32_t>(1u, kCtxChunkRows / T);
        for (uint32_t l0 = 0u; l0 < cfg.num_layers; l0 += max_l_chunk) {
            const uint32_t l_cnt = std::min<uint32_t>(max_l_chunk, cfg.num_layers - l0);
            for (uint32_t lc = 0u; lc < l_cnt; ++lc) {
                const DFlash2LayerWeights& ly = st->layers[l0 + lc];
                __nv_bfloat16* layer_kv = st->d_ctx_kv + (size_t)lc * T * (2u * kv_dim);
                if (!dflash2_linear_forward_tc_chunked(st, layer_kv, ly.kv_proj, st->d_ctx_h, T, stream)) return false;
            }
            dflash2_kv_split_norm_rope_store_batch_multi_kernel<<<
                dim3(T, cfg.num_kv_heads, l_cnt), 64, 0, stream>>>(
                st->d_ctx_kv, kv_args, d_bvst, st->session_kv_ring_elems,
                l0, B, T, cfg.num_kv_heads, st->ring_slots, cfg.rms_norm_eps, st->rope);
        }
    } else {
        if (!dflash2_linear_forward(st, st->d_ctx_proj, st->fc, d_taps_step_major, T, stream)) return false;
        dflash2_rms_norm_kernel<<<T, 256, 0, stream>>>(
            st->d_ctx_proj, st->hidden_norm, st->d_ctx_h, E, cfg.rms_norm_eps);

        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const DFlash2LayerWeights& ly = st->layers[l];
            if (!dflash2_linear_forward(st, st->d_ctx_kv, ly.kv_proj, st->d_ctx_h, T, stream)) return false;
            dflash2_split_qkv_kernel<<<dim3(T, (2u * kv_dim + 255u) / 256u), 256, 0, stream>>>(
                st->d_ctx_kv, nullptr, st->d_k, st->d_v, 0u, kv_dim);
            dflash2_rms_norm_kernel<<<T * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_batch_devpos_kernel<<<dim3(T, cfg.num_kv_heads), 128, 0, stream>>>(
                st->d_k, B, cfg.num_kv_heads, cfg.head_dim, d_bvst, st->rope);
            dflash2_store_ring_kv_batch_devpos_kernel<<<dim3(T, (kv_dim + 255u) / 256u), 256, 0, stream>>>(
                st->d_k, st->d_v, ly.k_ring, ly.v_ring, st->session_kv_ring_elems,
                d_bvst, B, st->ring_slots, kv_dim);
        }
    }

    if (st->shortlist_vocab > 0u && st->shortlist_vocab < cfg.vocab_size &&
        st->d_supp_ids && st->d_supp_meta) {
        dflash2_batch_observe_from_vst_kernel<<<1, 32, 0, stream>>>(
            d_bvst, st->d_supp_ids, st->d_supp_meta, B, st->shortlist_vocab, cfg.vocab_size);
    }
    if (prep_next_draft && st->d_batch_params != nullptr) {
        dflash2_set_batch_params_from_bvst_kernel<<<1, 32, 0, stream>>>(
            st->d_batch_params, d_bvst, st->d_supp_meta, B, cfg.block_size,
            cfg.mask_token_id, st->shortlist_vocab, cfg.vocab_size,
            (allow_chain && st->chain_enabled) ? 1u : 0u,
            st->d_draft_sample_cfg,
            preserve_lev ? 1u : 0u);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool dflash2_commit_taps_batch_from_vst(
    DFlash2State* st,
    const DFlash2BatchVerifyState* d_bvst,
    const __nv_bfloat16* d_taps_step_major,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    bool prep_next_draft,
    bool allow_chain,
    bool preserve_lev)
{
    if (!st || !d_bvst || !d_taps_step_major || B < 1u || B > st->max_batch) return false;
    const uint32_t T = B * (kd + 1u);
    const bool graph_ok = st->use_cuda_graph &&
                          dflash2_batch_commit_graph_enabled() &&
                          dflash2_batch_commit_fused_enabled() &&
                          st->cfg.head_dim == 128u &&
                          T <= kCtxChunkRows &&
                          st->fc.qmode != DF2_QUANT_BF16;
    if (graph_ok) {
        const uint32_t flags = (prep_next_draft ? 1u : 0u) |
                               (allow_chain ? 2u : 0u) |
                               (preserve_lev ? 4u : 0u);
        for (uint32_t s = 0u; s < DFlash2State::kBatchCommitGraphSlots; ++s) {
            auto& sl = st->batch_commit_cache[s];
            if (sl.exec && sl.bvst == d_bvst && sl.taps == d_taps_step_major &&
                sl.B == B && sl.kd == kd && sl.flags == flags) {
                return cudaGraphLaunch(sl.exec, stream) == cudaSuccess;
            }
        }
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone) {
            uint32_t slot_idx = st->batch_commit_cache_next % DFlash2State::kBatchCommitGraphSlots;
            st->batch_commit_cache_next = (slot_idx + 1u) % DFlash2State::kBatchCommitGraphSlots;
            auto& sl = st->batch_commit_cache[slot_idx];
            if (sl.exec) { cudaGraphExecDestroy(sl.exec); sl.exec = nullptr; }
            if (sl.graph) { cudaGraphDestroy(sl.graph); sl.graph = nullptr; }
            if (cudaStreamSynchronize(stream) == cudaSuccess &&
                cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                bool gok = enqueue_dflash2_commit_taps_batch_from_vst(
                    st, d_bvst, d_taps_step_major, B, kd, stream, prep_next_draft, allow_chain, preserve_lev);
                cudaError_t end_err = cudaStreamEndCapture(stream, &sl.graph);
                if (gok && end_err == cudaSuccess &&
                    cudaGraphInstantiate(&sl.exec, sl.graph, 0) == cudaSuccess) {
                    sl.bvst  = d_bvst;
                    sl.taps  = d_taps_step_major;
                    sl.B     = B;
                    sl.kd    = kd;
                    sl.flags = flags;
                    return cudaGraphLaunch(sl.exec, stream) == cudaSuccess;
                }
                if (sl.graph) { cudaGraphDestroy(sl.graph); sl.graph = nullptr; }
            }
        }
    }
    return enqueue_dflash2_commit_taps_batch_from_vst(
        st, d_bvst, d_taps_step_major, B, kd, stream, prep_next_draft, allow_chain, preserve_lev);
}

bool dflash2_launch_draft_batch_only(DFlash2State* st, uint32_t B, cudaStream_t stream) {
    if (!st || B < 1u || B > st->max_batch || !st->d_batch_params) return false;
    if (st->use_cuda_graph && st->batch_graph_ready[B]) {
        return cudaGraphLaunch(st->batch_draft_graph_exec[B], stream) == cudaSuccess;
    }
    return enqueue_dflash2_draft_batch_eager(st, B, stream);
}

bool dflash2_batch_overlap_ready(const DFlash2State* st, uint32_t B) {
    if (!st || B < 1u || B > st->max_batch || !st->d_batch_params) return false;
    return !st->use_cuda_graph || st->batch_graph_ready[B];
}

bool dflash2_commit_taps_batch_and_draft_async_from_vst(
    DFlash2State* st,
    const DFlash2BatchVerifyState* d_bvst,
    const __nv_bfloat16* d_taps_step_major,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    bool allow_chain,
    bool preserve_lev)
{
    if (!dflash2_commit_taps_batch_from_vst(
            st, d_bvst, d_taps_step_major, B, kd, stream, true /* prep_next_draft */, allow_chain, preserve_lev)) {
        return false;
    }
    return dflash2_launch_draft_batch_only(st, B, stream);
}

void launch_dflash2_batch_prep_eager(
    DFlash2BatchVerifyState* d_bvst,
    const DFlash2State* st,
    const DFlash2BatchSwitchInput* d_sw_in,
    cudaStream_t stream)
{
    dflash2_batch_prep_eager_kernel<<<1, 32, 0, stream>>>(
        d_bvst, st ? st->d_batch_params : nullptr, d_sw_in, st ? st->cost_model : 0u);
}

#if CUDART_VERSION >= 12080
void launch_dflash2_batch_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchVerifyState* d_bvst,
    const DFlash2State* st,
    const DFlash2BatchSwitchInput* d_sw_in,
    cudaStream_t stream)
{
    dflash2_batch_switch_select_prep_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_bvst, st ? st->d_batch_params : nullptr, d_sw_in, st ? st->cost_model : 0u);
}

void launch_dflash2_batch_switch_select_prep_sampled(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchVerifyState* d_bvst,
    DFlash2State* st,
    const DFlash2BatchSwitchInput* d_sw_in,
    uint32_t kd_cap,
    cudaStream_t stream)
{
    dflash2_batch_switch_select_prep_sampled_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_bvst,
        st ? st->d_batch_params : nullptr,
        st ? st->d_batch_draft_dists : nullptr,
        d_sw_in, st ? st->cost_model : 0u, kd_cap);
}
#endif

bool dflash2_propose(
    DFlash2State* st,
    int32_t anchor_token,
    int64_t prefix_len,
    cudaStream_t stream,
    bool allow_chain)
{
    if (!st) return false;
    const uint32_t chain_ok  = (allow_chain && st->chain_enabled) ? 1u : 0u;
    const uint32_t chain3_ok = (allow_chain && st->chain_enabled && st->max_chain_steps >= 3u && st->tree_T_cap > 16u) ? 1u : 0u;
    dflash2_set_params_kernel<<<1, 32, 0, stream>>>(
        st->d_params, anchor_token, st->cfg.mask_token_id, st->cfg.block_size, prefix_len,
        st->d_supp_ids, st->d_supp_meta, st->shortlist_vocab, st->cfg.vocab_size,
        chain_ok, st->d_draft_sample_cfg, 1u, chain3_ok);
    if (st->use_cuda_graph && st->graph_ready) {
        return cudaGraphLaunch(st->draft_graph_exec, stream) == cudaSuccess;
    }
    return enqueue_dflash2_draft_eager(st, stream);
}

bool dflash2_propose_sampled(
    DFlash2State* st,
    int32_t anchor_token,
    int64_t prefix_len,
    const SamplingRowParams* sampling,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    cudaStream_t stream,
    bool allow_chain)
{
    if (!st) return false;
    if (!sampling || df2_sampling_is_greedy(*sampling) || !df2_leviathan_env_cached().enabled ||
        !st->d_draft_sample_cfg || !st->h_draft_sample_cfg_pinned) {
        return dflash2_propose(st, anchor_token, prefix_len, stream, allow_chain);
    }
    dflash2_fill_draft_sample_cfg(
        st->h_draft_sample_cfg_pinned[0], sampling, d_presence_bits, presence_words);
    if (cudaMemcpyAsync(st->d_draft_sample_cfg, st->h_draft_sample_cfg_pinned,
                        sizeof(DFlash2DraftSampleCfg), cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        return false;
    }
    const uint32_t chain_ok = (allow_chain && st->chain_enabled && st->sampled_chain_enabled) ? 1u : 0u;
    dflash2_set_params_kernel<<<1, 32, 0, stream>>>(
        st->d_params, anchor_token, st->cfg.mask_token_id, st->cfg.block_size, prefix_len,
        st->d_supp_ids, st->d_supp_meta, st->shortlist_vocab, st->cfg.vocab_size,
        chain_ok, st->d_draft_sample_cfg, 0u, 0u);
    if (st->use_cuda_graph && st->graph_ready) {
        return cudaGraphLaunch(st->draft_graph_exec, stream) == cudaSuccess;
    }
    return enqueue_dflash2_draft_eager(st, stream);
}

const DFlash2DraftDist* dflash2_draft_dists_dev(const DFlash2State* st) {
    return st ? st->d_draft_dists : nullptr;
}

bool dflash2_chain_enabled(const DFlash2State* st) {
    return st && st->chain_enabled && st->cfg.block_size == 8u && st->cfg.num_draft() == 7u;
}

uint32_t dflash2_max_chain_steps(const DFlash2State* st) {
    if (!dflash2_chain_enabled(st)) return 1u;
    return st->max_chain_steps;
}

void dflash2_get_chain_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream)
{
    if (out_triggers) *out_triggers = 0ull;
    if (out_evals)    *out_evals    = 0ull;
    if (!st || !st->d_params) return;
    uint64_t trig = 0ull, evals = 0ull;
    if (cudaMemcpyAsync(&trig,  &st->d_params->chain_trigger_count, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaMemcpyAsync(&evals, &st->d_params->chain_eval_count,    sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        if (out_triggers) *out_triggers = trig;
        if (out_evals)    *out_evals    = evals;
    }
}

void dflash2_get_chain3_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream)
{
    if (out_triggers) *out_triggers = 0ull;
    if (out_evals)    *out_evals    = 0ull;
    if (!st || !st->d_params) return;
    uint64_t trig = 0ull, evals = 0ull;
    if (cudaMemcpyAsync(&trig,  &st->d_params->chain3_trigger_count, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaMemcpyAsync(&evals, &st->d_params->chain3_eval_count,    sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) == cudaSuccess &&
        cudaStreamSynchronize(stream) == cudaSuccess) {
        if (out_triggers) *out_triggers = trig;
        if (out_evals)    *out_evals    = evals;
    }
}

void dflash2_reset_chain_stats(DFlash2State* st, cudaStream_t stream) {
    if (!st || !st->d_params) return;
    dflash2_reset_chain_stats_kernel<<<1, 32, 0, stream>>>(st->d_params);
}

bool dflash2_launch_draft_only(DFlash2State* st, cudaStream_t stream) {
    if (!st) return false;
    if (st->use_cuda_graph && st->graph_ready) {
        return cudaGraphLaunch(st->draft_graph_exec, stream) == cudaSuccess;
    }
    return enqueue_dflash2_draft_eager(st, stream);
}

bool dflash2_launch_draft_only_if_needed(DFlash2State* st, bool skip_draft, cudaStream_t stream) {
    if (skip_draft) return true;
    return dflash2_launch_draft_only(st, stream);
}

void dflash2_set_tree_T_cap(DFlash2State* st, uint32_t T_cap) {
    if (!st) return;
    st->tree_T_cap = (T_cap == 0u || T_cap > DFLASH2_MAX_TREE) ? DFLASH2_MAX_TREE : T_cap;
}

static bool enqueue_dflash2_commit_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2VerifyState* d_vst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream)
{
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk = cfg.block_size;
    const uint32_t commit_cap = (st->chain_enabled && st->sampled_chain_enabled) ? DFLASH2_MAX_BATCH_W : blk;
    const uint32_t E = cfg.hidden_size;
    const uint32_t kv_dim = cfg.kv_dim();

    if (!dflash2_linear_forward(st, st->d_ctx_proj, st->fc, d_taps, commit_cap, stream)) return false;
    df2_pdl_launch(dflash2_rms_norm_kernel, dim3(commit_cap), dim3(256), 0, stream,
        st->d_ctx_proj, st->hidden_norm, st->d_ctx_h, E, cfg.rms_norm_eps);

    if (cfg.head_dim == 128u && cfg.num_layers <= DFLASH2_MAX_LAYERS &&
        (size_t)cfg.num_layers * commit_cap <= kCtxChunkRows) {
        DFlash2MultiLayerKvRingArgs kv_args{};
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const DFlash2LayerWeights& ly = st->layers[l];
            __nv_bfloat16* layer_kv = st->d_ctx_kv + (size_t)l * commit_cap * (2u * kv_dim);
            if (!dflash2_linear_forward(st, layer_kv, ly.kv_proj, st->d_ctx_h, commit_cap, stream, true)) return false;
            kv_args.k_norm[l] = ly.k_norm;
            kv_args.k_ring[l] = ly.k_ring;
            kv_args.v_ring[l] = ly.v_ring;
        }
        df2_pdl_launch(dflash2_kv_split_norm_rope_store_multi_kernel<1>,
            dim3(commit_cap, cfg.num_kv_heads, cfg.num_layers), dim3(64), 0, stream,
            st->d_ctx_kv, kv_args, d_vst, (const DFlash2TreeVerifyState*)nullptr,
            (int64_t)0, commit_cap, cfg.num_kv_heads, st->ring_slots, cfg.rms_norm_eps, st->rope);
    } else {
        for (uint32_t l = 0; l < cfg.num_layers; ++l) {
            const DFlash2LayerWeights& ly = st->layers[l];
            if (!dflash2_linear_forward(st, st->d_ctx_kv, ly.kv_proj, st->d_ctx_h, commit_cap, stream)) return false;
            dflash2_split_qkv_kernel<<<dim3(commit_cap, (2u * kv_dim + 255u) / 256u), 256, 0, stream>>>(
                st->d_ctx_kv, nullptr, st->d_k, st->d_v, 0u, kv_dim);
            dflash2_rms_norm_kernel<<<commit_cap * cfg.num_kv_heads, 128, 0, stream>>>(
                st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
            dflash2_neox_rope_devpos_kernel<<<dim3(commit_cap, cfg.num_kv_heads), 128, 0, stream>>>(
                st->d_k, cfg.num_kv_heads, cfg.head_dim, d_vst, st->rope);
            dflash2_store_ring_kv_devpos_kernel<<<dim3(commit_cap, (kv_dim + 255u) / 256u), 256, 0, stream>>>(
                st->d_k, st->d_v, ly.k_ring, ly.v_ring, d_vst, st->ring_slots, kv_dim);
        }
    }

    df2_pdl_launch(dflash2_set_params_from_vst_kernel, dim3(1u), dim3(32), 0, stream,
        st->d_params, d_vst, cfg.mask_token_id, blk,
        st->d_supp_ids, st->d_supp_meta, st->shortlist_vocab, cfg.vocab_size,
        st->d_draft_sample_cfg, (st->chain_enabled && st->sampled_chain_enabled) ? 1u : 0u);
    return cudaGetLastError() == cudaSuccess;
}

bool dflash2_commit_taps_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2VerifyState* d_vst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream)
{
    if (!st || !d_vst || !d_taps) return false;
    if (st->use_cuda_graph) {
        if (!st->commit_vst_graph_exec ||
            st->commit_bound_vst != d_vst ||
            st->commit_bound_taps != d_taps)
        {
            if (st->commit_vst_graph_exec) {
                cudaGraphExecDestroy(st->commit_vst_graph_exec);
                st->commit_vst_graph_exec = nullptr;
            }
            if (st->commit_vst_graph) {
                cudaGraphDestroy(st->commit_vst_graph);
                st->commit_vst_graph = nullptr;
            }
            cudaError_t serr = cudaStreamSynchronize(stream);
            if (serr != cudaSuccess) {
                fprintf(stderr, "dflash2: sync error %s\n", cudaGetErrorString(serr));
                return false;
            }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                bool gok = enqueue_dflash2_commit_from_vst_and_prep(st, d_vst, d_taps, stream);
                cudaError_t end_err = cudaStreamEndCapture(stream, &st->commit_vst_graph);
                if (gok && end_err == cudaSuccess &&
                    cudaGraphInstantiate(&st->commit_vst_graph_exec, st->commit_vst_graph, 0) == cudaSuccess) {
                    st->commit_bound_vst  = d_vst;
                    st->commit_bound_taps = d_taps;
                } else {
                    if (st->commit_vst_graph) {
                        cudaGraphDestroy(st->commit_vst_graph);
                        st->commit_vst_graph = nullptr;
                    }
                    return enqueue_dflash2_commit_from_vst_and_prep(st, d_vst, d_taps, stream);
                }
            } else {
                return enqueue_dflash2_commit_from_vst_and_prep(st, d_vst, d_taps, stream);
            }
        }
        return cudaGraphLaunch(st->commit_vst_graph_exec, stream) == cudaSuccess;
    }
    return enqueue_dflash2_commit_from_vst_and_prep(st, d_vst, d_taps, stream);
}

#if CUDART_VERSION >= 12080
void launch_dflash2_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* d_vst,
    const DFlash2State* st,
    const DFlash2SwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    cudaStream_t stream)
{
    dflash2_switch_select_prep_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_vst, st->d_params, d_sw_in, d_ctrl);
}

void launch_dflash2_switch_select_prep_external_draft(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* d_vst,
    const int32_t* d_draft_tokens,
    const uint32_t* d_recommended_kd,
    const DFlash2SwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    cudaStream_t stream)
{
    dflash2_switch_select_prep_external_draft_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_vst, d_draft_tokens, d_recommended_kd, d_sw_in, d_ctrl);
}

void launch_dflash2_sampled_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* d_vst,
    const DFlash2State* st,
    const DFlash2SampledSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    uint32_t kd_cap,
    cudaStream_t stream)
{
    dflash2_sampled_switch_select_prep_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_vst, st ? st->d_params : nullptr, d_sw_in, d_ctrl, kd_cap);
}

void launch_dflash2_sampled_switch_select_prep_external(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* d_vst,
    const int32_t* d_draft_tokens,
    const uint32_t* d_recommended_kd,
    const DFlash2SampledSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    uint32_t kd_cap,
    cudaStream_t stream)
{
    dflash2_sampled_switch_select_prep_external_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_vst, d_draft_tokens, d_recommended_kd, d_sw_in, d_ctrl, kd_cap);
}
#endif

const int32_t* dflash2_draft_tokens_dev(const DFlash2State* st) {
    return st ? st->d_params->draft_tokens : nullptr;
}

bool dflash2_copy_drafts_to_host(DFlash2State* st, int32_t* host_out, uint32_t count, cudaStream_t stream) {
    if (!st || !host_out || count == 0u) return true;
    const uint32_t n = std::min<uint32_t>(count, DFLASH2_MAX_TREE);
    if (cudaMemcpyAsync(st->h_draft_pinned, st->d_params->draft_tokens,
                        (size_t)n * sizeof(int32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    memcpy(host_out, st->h_draft_pinned, (size_t)n * sizeof(int32_t));
    return true;
}

uint32_t dflash2_read_recommended_kd(DFlash2State* st, cudaStream_t stream) {
    return dflash2_read_policy(st, stream).recommended_kd;
}

DFlash2PolicyResult dflash2_read_policy(DFlash2State* st, cudaStream_t stream) {
    DFlash2PolicyResult res{};
    if (!st) return res;
    static_assert(sizeof(DFlash2PolicyResult) <= DFLASH2_MAX_TREE * sizeof(int32_t), "pinned buf too small");
    if (cudaMemcpyAsync(st->h_draft_pinned, &st->d_params->recommended_kd,
                        sizeof(uint32_t) + 2u * sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        res.recommended_kd = st->cfg.num_draft();
        return res;
    }
    if (cudaStreamSynchronize(stream) != cudaSuccess) {
        res.recommended_kd = st->cfg.num_draft();
        return res;
    }
    const uint8_t* p = (const uint8_t*)st->h_draft_pinned;
    memcpy(&res.recommended_kd, p, sizeof(uint32_t));
    memcpy(&res.slot0_prob,     p + sizeof(uint32_t), sizeof(float));
    memcpy(&res.best_rate,      p + sizeof(uint32_t) + sizeof(float), sizeof(float));
    const uint32_t max_kd = st->chain_enabled ? DFLASH2_MAX_BATCH_DRAFT : st->cfg.num_draft();
    if (res.recommended_kd > max_kd) res.recommended_kd = max_kd;
    return res;
}

/* ============================================================================
 * Public Target Engine Tap-Extraction & T<=8 Verify/Commit Launchers
 * ============================================================================ */

void launch_dflash2_hc_contract_to_tap(
    const void* d_R, __nv_bfloat16* d_taps,
    uint32_t T, uint32_t E, uint32_t hc,
    uint32_t num_taps, uint32_t tap_slot, cudaStream_t stream, bool r_is_bf16)
{
    const uint64_t total = (uint64_t)T * E;
    const uint32_t grid = (uint32_t)((total + 255ull) >> 8);
    if (r_is_bf16) {
        dflash2_hc_contract_to_tap_kernel<true><<<grid, 256, 0, stream>>>(d_R, d_taps, T, E, hc, num_taps, tap_slot);
    } else {
        dflash2_hc_contract_to_tap_kernel<false><<<grid, 256, 0, stream>>>(d_R, d_taps, T, E, hc, num_taps, tap_slot);
    }
}

static inline void dispatch_dflash2_ple_gather_verify(
    int ple_fmt, float* ple_emb, const void* ple_table, const void* ple_scales,
    const float* q4_lut, const uint64_t* d_row_ids,
    uint32_t T, uint32_t n_heads, uint32_t row_dim, cudaStream_t stream)
{
    if (ple_fmt == PLE_Q4_LM_FP8) {
        dflash2_ple_gather_verify_kernel<PLE_Q4_LM_FP8><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, q4_lut, d_row_ids, T, n_heads, row_dim);
    } else if (ple_fmt == PLE_Q4_LM_FP16) {
        dflash2_ple_gather_verify_kernel<PLE_Q4_LM_FP16><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, q4_lut, d_row_ids, T, n_heads, row_dim);
    } else if (ple_fmt == PLE_FP8) {
        dflash2_ple_gather_verify_kernel<PLE_FP8><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, nullptr, d_row_ids, T, n_heads, row_dim);
    } else {
        dflash2_ple_gather_verify_kernel<PLE_BF16><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, nullptr, nullptr, d_row_ids, T, n_heads, row_dim);
    }
}

void launch_dflash2_ple_hash_gather_verify(
    int ple_fmt, uint64_t* d_row_ids, float* ple_emb, const int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const int32_t* d_tokens,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream, const float* q4_lut)
{
    dflash2_ple_hash_verify_kernel<<<1, 32, 0, stream>>>(
        d_row_ids, ple_prev, d_tokens, multipliers, head_offsets, head_vocabs,
        T, ngram_size, heads_per_ngram, ple_eos_id);
    dispatch_dflash2_ple_gather_verify(ple_fmt, ple_emb, ple_table, ple_scales, q4_lut, d_row_ids, T, n_heads, row_dim, stream);
}

void launch_dflash2_ple_conv_verify(
    float* R_buf, const float* ple_gated, const float* ple_normed, const float* ple_hist,
    float* d_saved_normed, const float* conv1d_w,
    uint32_t T, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation, cudaStream_t stream)
{
    (void)conv_k;
    (void)dilation;
    dflash2_ple_conv_verify_kernel<<<(hc_dim + 255u) / 256u, 256, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist, d_saved_normed, conv1d_w, T, hc_dim);
}

void launch_dflash2_gdn_conv_silu_verify(
    float* qkv, const float* lin_hist, float* d_saved_raw, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, uint32_t conv_k, cudaStream_t stream)
{
    (void)conv_k;
    dflash2_gdn_conv_silu_verify_kernel<<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
        qkv, lin_hist, d_saved_raw, conv1d_w, T, conv_dim);
}

void launch_dflash2_eval_accept(
    DFlash2VerifyState* d_vst, uint32_t* d_n_acc, uint32_t kd, cudaStream_t stream,
    int32_t eos0, int32_t eos1)
{
    dflash2_eval_accept_kernel<<<1, 32, 0, stream>>>(d_vst, d_n_acc, kd, eos0, eos1);
}

bool launch_dflash2_gdn_commit_recovery(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const uint32_t* d_n_acc, uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    cudaStream_t stream, bool state_bf16, uint32_t rec_stride)
{
    const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv);
#define DISPATCH_DF_REC(DIM) do { \
    if (state_bf16) { \
        dflash2_gdn_commit_recovery_kernel<DIM, true><<<grid, 128, 0, stream>>>(state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv, rec_stride); \
    } else { \
        dflash2_gdn_commit_recovery_kernel<DIM, false><<<grid, 128, 0, stream>>>(state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv, rec_stride); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_DF_REC(32);  break;
        case 64:  DISPATCH_DF_REC(64);  break;
        case 96:  DISPATCH_DF_REC(96);  break;
        case 128: DISPATCH_DF_REC(128); break;
        default: return false;
    }
#undef DISPATCH_DF_REC
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dflash2_gdn_scan_verify(
    float* d_lin_o, void* d_lin_state, const float* d_qkv,
    const float* d_ga, const float* d_gb,
    float* d_rec_delta_layer, float* d_rec_k_layer, float* d_rec_decay_layer,
    const DFlash2LazyGdnState* d_lazy_gdn,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    bool commit_inplace, cudaStream_t stream, bool state_bf16)
{
    const dim3 grid((Dl == 128u) ? 16u : ((Dl + 3u) / 4u), Hv);
#define DISPATCH_DF_SCAN(DIM, INP) do { \
    if (state_bf16) { \
        dflash2_gdn_scan_verify_kernel<DIM, true, INP><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_lazy_gdn, T, Hk, Hv, vhead_tiled); \
    } else { \
        dflash2_gdn_scan_verify_kernel<DIM, false, INP><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_lazy_gdn, T, Hk, Hv, vhead_tiled); \
    } } while (0)
    if (commit_inplace) {
        switch (Dl) {
            case 32:  DISPATCH_DF_SCAN(32,  true); break;
            case 64:  DISPATCH_DF_SCAN(64,  true); break;
            case 96:  DISPATCH_DF_SCAN(96,  true); break;
            case 128: DISPATCH_DF_SCAN(128, true); break;
            default: return false;
        }
    } else {
        switch (Dl) {
            case 32:  DISPATCH_DF_SCAN(32,  false); break;
            case 64:  DISPATCH_DF_SCAN(64,  false); break;
            case 96:  DISPATCH_DF_SCAN(96,  false); break;
            case 128: DISPATCH_DF_SCAN(128, false); break;
            default: return false;
        }
    }
#undef DISPATCH_DF_SCAN
    return cudaGetLastError() == cudaSuccess;
}

void launch_dflash2_mark_gdn_pending_linear(
    DFlash2LazyGdnState* d_lazy_gdn, const uint32_t* d_n_acc, cudaStream_t stream)
{
    dflash2_mark_gdn_pending_linear_kernel<<<1, 32, 0, stream>>>(d_lazy_gdn, d_n_acc);
}

void launch_dflash2_mark_gdn_pending_tree(
    DFlash2LazyGdnState* d_lazy_gdn, const DFlash2TreeVerifyState* d_tvst, cudaStream_t stream)
{
    dflash2_mark_gdn_pending_tree_kernel<<<1, 32, 0, stream>>>(d_lazy_gdn, d_tvst);
}

void launch_dflash2_clear_gdn_pending(
    DFlash2LazyGdnState* d_lazy_gdn, cudaStream_t stream)
{
    dflash2_clear_gdn_pending_kernel<<<1, 32, 0, stream>>>(d_lazy_gdn);
}

bool launch_dflash2_gdn_flush_pending(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const DFlash2LazyGdnState* d_lazy_gdn,
    uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    cudaStream_t stream, bool state_bf16)
{
    const dim3 grid((Dl == 128u) ? 16u : ((Dl + 3u) / 4u), num_gdn_layers * Hv);
#define DISPATCH_DF_FLUSH(DIM) do { \
    if (state_bf16) { \
        dflash2_gdn_flush_pending_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_lazy_gdn, Hk, Hv); \
    } else { \
        dflash2_gdn_flush_pending_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_lazy_gdn, Hk, Hv); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_DF_FLUSH(32);  break;
        case 64:  DISPATCH_DF_FLUSH(64);  break;
        case 96:  DISPATCH_DF_FLUSH(96);  break;
        case 128: DISPATCH_DF_FLUSH(128); break;
        default: return false;
    }
#undef DISPATCH_DF_FLUSH
    return cudaGetLastError() == cudaSuccess;
}

void launch_dflash2_commit_conv_ple(
    float** gdn_hist_ptrs, const float* gdn_saved_raw,
    uint32_t num_gdn_layers, uint32_t conv_dim, uint32_t lin_conv_k,
    float* ple_hist, const float* ple_saved_normed, uint32_t hc_dim, uint32_t ple_hist_frames,
    int32_t* ple_prev, const int32_t* d_vtoks, uint32_t ple_ngram_size,
    const uint32_t* d_n_acc, cudaStream_t stream, uint32_t gdn_saved_stride)
{
    const uint64_t work = std::max<uint64_t>((uint64_t)num_gdn_layers * conv_dim, (uint64_t)hc_dim);
    const uint32_t blocks = (uint32_t)std::min<uint64_t>(512ull, std::max<uint64_t>(1ull, (work + 255ull) / 256ull));
    dflash2_commit_conv_ple_kernel<<<blocks, 256, 0, stream>>>(
        gdn_hist_ptrs, gdn_saved_raw, num_gdn_layers, conv_dim, lin_conv_k - 1u,
        ple_hist, ple_saved_normed, hc_dim, ple_hist_frames,
        ple_prev, d_vtoks, ple_ngram_size, d_n_acc, gdn_saved_stride);
}

void launch_dflash2_set_verify_ctrl(
    DecodeControl* ctrl, const DFlash2VerifyState* d_vst, cudaStream_t stream)
{
    dflash2_set_verify_ctrl_kernel<<<1, 32, 0, stream>>>(ctrl, d_vst);
}

void launch_dflash2_prep_verify_from_draft(
    DFlash2VerifyState* d_vst, const int32_t* d_draft_tokens,
    int32_t anchor_token, uint32_t pos0, uint32_t kd, cudaStream_t stream,
    int32_t rope_delta, uint32_t ignore_eos, int32_t spec_stop_tok)
{
    dflash2_prep_verify_from_draft_kernel<<<1, 32, 0, stream>>>(
        d_vst, d_draft_tokens, anchor_token, pos0, kd, rope_delta, ignore_eos, spec_stop_tok);
}

/* ============================================================================
 * Public Batched B in [2, 4] Target Engine Verify & Commit Launchers
 * ============================================================================ */

void launch_batch_df_prep_verify_ctrls(
    BatchDecodeControl* d_bctrls, const DFlash2BatchVerifyState* d_bvst,
    uint32_t B, uint32_t kd, cudaStream_t stream)
{
    batch_df_prep_verify_ctrls_kernel<<<1, 32, 0, stream>>>(d_bctrls, d_bvst, B, kd);
}

void launch_batch_df_ple_hash_gather_verify(
    int ple_fmt, uint64_t* d_row_ids, float* ple_emb, const int32_t* ple_prev_all,
    const void* ple_table, const void* ple_scales, const int32_t* d_vtoks,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t W, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream, const float* q4_lut)
{
    const uint32_t T = B * W;
    batch_df_ple_hash_verify_kernel<<<B, 32, 0, stream>>>(
        d_row_ids, ple_prev_all, d_vtoks, multipliers, head_offsets, head_vocabs,
        B, W, ple_prev_stride, ngram_size, heads_per_ngram, ple_eos_id);
    dispatch_dflash2_ple_gather_verify(ple_fmt, ple_emb, ple_table, ple_scales, q4_lut, d_row_ids, T, n_heads, row_dim, stream);
}

void launch_batch_df_ple_conv_verify(
    float* R_buf, const float* ple_gated, const float* ple_normed, const float* ple_hist_all,
    float* d_saved_normed, const float* conv1d_w,
    uint32_t B, uint32_t W, uint32_t hc_dim, uint64_t ple_hist_stride, cudaStream_t stream)
{
    batch_df_ple_conv_verify_kernel<<<dim3((hc_dim + 255u) / 256u, B), 256, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist_all, d_saved_normed, conv1d_w, B, W, hc_dim, ple_hist_stride);
}

void launch_batch_df_gdn_conv_silu_verify(
    float* qkv, const float* lin_hist_all, float* d_saved_raw_layer, const float* conv1d_w,
    uint32_t B, uint32_t W, uint32_t conv_dim, uint64_t lin_hist_stride, cudaStream_t stream)
{
    batch_df_gdn_conv_silu_verify_kernel<<<dim3((conv_dim + 255u) / 256u, B), 256, 0, stream>>>(
        qkv, lin_hist_all, d_saved_raw_layer, conv1d_w, B, W, conv_dim, lin_hist_stride);
}

bool launch_batch_df_gdn_scan_verify(
    float* d_lin_o, const void* d_lin_state_all,
    const float* d_qkv, const float* d_ga, const float* d_gb,
    float* d_rec_delta_layer, float* d_rec_k_layer, float* d_rec_decay_layer,
    uint32_t B, uint32_t W, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16)
{
    if (Dl == 128u) {
        const dim3 grid128(16u, Hv, B);
        if (state_bf16) {
            batch_df_gdn_scan_verify_d128_kernel<true><<<grid128, 128, 0, stream>>>(
                d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                B, W, Hk, Hv, vhead_tiled, lin_state_stride);
        } else {
            batch_df_gdn_scan_verify_d128_kernel<false><<<grid128, 128, 0, stream>>>(
                d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                B, W, Hk, Hv, vhead_tiled, lin_state_stride);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((Dl + 3u) / 4u, Hv, B);
#define DISPATCH_BDF_SCAN(DIM) do { \
    if (state_bf16) { \
        batch_df_gdn_scan_verify_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            B, W, Hk, Hv, vhead_tiled, lin_state_stride); \
    } else { \
        batch_df_gdn_scan_verify_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            B, W, Hk, Hv, vhead_tiled, lin_state_stride); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_BDF_SCAN(32);  break;
        case 64:  DISPATCH_BDF_SCAN(64);  break;
        case 96:  DISPATCH_BDF_SCAN(96);  break;
        default: return false;
    }
#undef DISPATCH_BDF_SCAN
    return cudaGetLastError() == cudaSuccess;
}

bool launch_batch_df_gdn_scan_verify_lazy(
    float* d_lin_o, void* d_lin_state_all,
    const float* d_qkv, const float* d_ga, const float* d_gb,
    float* d_rec_delta_layer, float* d_rec_k_layer, float* d_rec_decay_layer,
    const DFlash2BatchLazyGdnState* d_lazy_gdn,
    uint32_t B, uint32_t B_stride, uint32_t W, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16, const uint32_t* d_slot_ids)
{
    if (B == 0u || B > DFLASH2_MAX_BATCH || B > B_stride || W == 0u || W > DFLASH2_MAX_BATCH_W) return false;
    if (Dl == 128u) {
        const dim3 grid128(8u, Hv, B);
        if (W <= 8u) {
            if (state_bf16) {
                batch_df_gdn_scan_verify_d128_lazy_kernel<true, 8u><<<grid128, 128, 0, stream>>>(
                    d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb,
                    d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                    d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride);
            } else {
                batch_df_gdn_scan_verify_d128_lazy_kernel<false, 8u><<<grid128, 128, 0, stream>>>(
                    d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb,
                    d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                    d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride);
            }
        } else {
            if (state_bf16) {
                batch_df_gdn_scan_verify_d128_lazy_kernel<true, DFLASH2_MAX_BATCH_W><<<grid128, 128, 0, stream>>>(
                    d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb,
                    d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                    d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride);
            } else {
                batch_df_gdn_scan_verify_d128_lazy_kernel<false, DFLASH2_MAX_BATCH_W><<<grid128, 128, 0, stream>>>(
                    d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb,
                    d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                    d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((Dl + 3u) / 4u, Hv, B);
#define DISPATCH_BDF_LAZY_SCAN(DIM) do { \
    if (state_bf16) { \
        batch_df_gdn_scan_verify_lazy_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, \
            d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride); \
    } else { \
        batch_df_gdn_scan_verify_lazy_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state_all, d_qkv, d_ga, d_gb, \
            d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_lazy_gdn, d_slot_ids, B, B_stride, W, Hk, Hv, vhead_tiled, lin_state_stride); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_BDF_LAZY_SCAN(32);  break;
        case 64:  DISPATCH_BDF_LAZY_SCAN(64);  break;
        case 96:  DISPATCH_BDF_LAZY_SCAN(96);  break;
        default: return false;
    }
#undef DISPATCH_BDF_LAZY_SCAN
    return cudaGetLastError() == cudaSuccess;
}

void launch_batch_df_gdn_lazy_mark_pending(
    DFlash2BatchLazyGdnState* d_lazy_gdn,
    const uint32_t* d_n_acc,
    uint32_t B,
    cudaStream_t stream,
    const uint32_t* d_slot_ids)
{
    if (!d_lazy_gdn || !d_n_acc || B == 0u) return;
    batch_df_gdn_lazy_mark_pending_kernel<<<1, 32, 0, stream>>>(
        d_lazy_gdn, d_n_acc, d_slot_ids, B);
}

bool launch_batch_df_gdn_lazy_materialize(
    void* const* d_state_ptrs, const uint8_t* d_vhead_tiled,
    const float* d_rec_delta, const float* d_rec_k, const float* d_rec_decay,
    DFlash2BatchLazyGdnState* d_lazy_gdn,
    uint32_t B_stride, uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16, uint32_t lane_mask)
{
    if (!d_lazy_gdn || B_stride == 0u || num_gdn_layers == 0u) return true;
    const uint32_t eff_B = (B_stride > DFLASH2_MAX_BATCH) ? DFLASH2_MAX_BATCH : B_stride;
    const uint32_t eff_mask = lane_mask & ((1u << eff_B) - 1u);
    if (eff_mask == 0u) return true;
    if (Dl == 128u) {
        const dim3 grid128(16u, num_gdn_layers * Hv, eff_B);
        if (state_bf16) {
            batch_df_gdn_lazy_materialize_d128_kernel<true><<<grid128, 128, 0, stream>>>(
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay,
                d_lazy_gdn, B_stride, Hk, Hv, lin_state_stride, eff_mask);
        } else {
            batch_df_gdn_lazy_materialize_d128_kernel<false><<<grid128, 128, 0, stream>>>(
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay,
                d_lazy_gdn, B_stride, Hk, Hv, lin_state_stride, eff_mask);
        }
    } else {
        const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv, eff_B);
#define DISPATCH_BDF_LAZY_MAT(DIM) do { \
        if (state_bf16) { \
            batch_df_gdn_lazy_materialize_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
                d_lazy_gdn, B_stride, Hk, Hv, lin_state_stride, eff_mask); \
        } else { \
            batch_df_gdn_lazy_materialize_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
                d_lazy_gdn, B_stride, Hk, Hv, lin_state_stride, eff_mask); \
        } } while (0)
        switch (Dl) {
            case 32:  DISPATCH_BDF_LAZY_MAT(32);  break;
            case 64:  DISPATCH_BDF_LAZY_MAT(64);  break;
            case 96:  DISPATCH_BDF_LAZY_MAT(96);  break;
            default: return false;
        }
#undef DISPATCH_BDF_LAZY_MAT
    }
    /* Race-free post-materialize clear on same stream (never clears while CTAs read d_lazy_gdn!) */
    batch_df_gdn_lazy_clear_kernel<<<1, 32, 0, stream>>>(d_lazy_gdn, eff_mask, 0u);
    return cudaGetLastError() == cudaSuccess;
}

void launch_batch_df_gdn_lazy_reset(
    DFlash2BatchLazyGdnState* d_lazy_gdn,
    cudaStream_t stream,
    uint32_t lane_mask)
{
    if (!d_lazy_gdn) return;
    batch_df_gdn_lazy_clear_kernel<<<1, 32, 0, stream>>>(d_lazy_gdn, lane_mask, 1u);
}

void launch_batch_df_eval_accept(
    DFlash2BatchVerifyState* d_bvst, uint32_t B, uint32_t kd, cudaStream_t stream,
    int32_t eos0, int32_t eos1)
{
    batch_df_eval_accept_kernel<<<1, 32, 0, stream>>>(d_bvst, B, kd, eos0, eos1);
}

bool launch_batch_df_gdn_commit_recovery(
    void* const* d_state_ptrs, const uint8_t* d_vhead_tiled,
    const float* d_rec_delta, const float* d_rec_k, const float* d_rec_decay,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride,
    uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16)
{
    if (Dl == 128u) {
        const dim3 grid128(16u, num_gdn_layers * Hv, B);
        if (state_bf16) {
            batch_df_gdn_commit_recovery_d128_kernel<true><<<grid128, 128, 0, stream>>>(
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay,
                d_n_acc, B, B_stride, Hk, Hv, lin_state_stride);
        } else {
            batch_df_gdn_commit_recovery_d128_kernel<false><<<grid128, 128, 0, stream>>>(
                d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay,
                d_n_acc, B, B_stride, Hk, Hv, lin_state_stride);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv, B);
#define DISPATCH_BDF_REC(DIM) do { \
    if (state_bf16) { \
        batch_df_gdn_commit_recovery_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
            d_n_acc, B, B_stride, Hk, Hv, lin_state_stride); \
    } else { \
        batch_df_gdn_commit_recovery_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_state_ptrs, d_vhead_tiled, d_rec_delta, d_rec_k, d_rec_decay, \
            d_n_acc, B, B_stride, Hk, Hv, lin_state_stride); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_BDF_REC(32);  break;
        case 64:  DISPATCH_BDF_REC(64);  break;
        case 96:  DISPATCH_BDF_REC(96);  break;
        default: return false;
    }
#undef DISPATCH_BDF_REC
    return cudaGetLastError() == cudaSuccess;
}

void launch_batch_df_commit_conv_ple(
    float* const* d_gdn_hist_ptrs, const float* d_gdn_saved_raw,
    uint32_t num_gdn_layers, uint32_t conv_dim, uint32_t lin_conv_k, uint64_t lin_hist_stride,
    float* d_ple_hist_all, const float* d_ple_saved_normed,
    uint32_t hc_dim, uint32_t ple_hist_frames, uint64_t ple_hist_stride,
    int32_t* d_ple_prev_all, const int32_t* d_vtoks, uint32_t ple_ngram_size, uint64_t ple_prev_stride,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride, cudaStream_t stream)
{
    const uint64_t work = std::max<uint64_t>((uint64_t)num_gdn_layers * conv_dim, (uint64_t)hc_dim);
    const uint32_t blocks = (uint32_t)std::min<uint64_t>(256ull, std::max<uint64_t>(1ull, (work + 255ull) / 256ull));
    BatchDfCommitArgs args{};
    args.gdn_hist_ptrs    = d_gdn_hist_ptrs;
    args.gdn_saved_raw    = d_gdn_saved_raw;
    args.ple_hist_all     = d_ple_hist_all;
    args.ple_saved_normed = d_ple_saved_normed;
    args.ple_prev_all     = d_ple_prev_all;
    args.d_vtoks          = d_vtoks;
    args.d_n_acc          = d_n_acc;
    args.lin_hist_stride  = lin_hist_stride;
    args.ple_hist_stride  = ple_hist_stride;
    args.ple_prev_stride  = ple_prev_stride;
    args.num_gdn_layers   = num_gdn_layers;
    args.conv_dim         = conv_dim;
    args.lin_hist_frames  = lin_conv_k - 1u;
    args.hc_dim           = hc_dim;
    args.ple_hist_frames  = ple_hist_frames;
    args.ple_ngram_size   = ple_ngram_size;
    args.B                = B;
    args.B_stride         = B_stride;
    batch_df_commit_conv_ple_kernel<<<dim3(blocks, B), 256, 0, stream>>>(args);
}

/* ============================================================================
 * Public Lossless Multi-Branch / Forked Tree Verify & Commit Launchers (T <= 16)
 * ============================================================================ */

#if CUDART_VERSION >= 12080
void launch_dflash2_tree_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2TreeVerifyState* d_tvst,
    const DFlash2State* st,
    const DFlash2TreeSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    BatchDecodeControl* d_bctrl,
    cudaStream_t stream)
{
    const float draft_delta_ms = (st && !st->quant_nvfp4) ? 0.75f : 0.0f;
    dflash2_tree_switch_select_prep_kernel<<<1, 32, 0, stream>>>(
        cond_handle, d_tvst, st ? st->d_params : nullptr, d_sw_in, d_ctrl, d_bctrl,
        draft_delta_ms, st ? st->cost_model : 1u, st ? st->single_damp : 1u,
        st ? st->chain_step2_damp : 0.0f, st ? st->cal8_active : 0u,
        st ? st->cal_sqrt_active : 0u, st ? st->tree_T_cap : DFLASH2_MAX_TREE);
}
#endif

void launch_dflash2_tree_prep_eager(
    DFlash2TreeVerifyState* d_tvst,
    const DFlash2State* st,
    const DFlash2TreeSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    BatchDecodeControl* d_bctrl,
    cudaStream_t stream)
{
    const float draft_delta_ms = (st && !st->quant_nvfp4) ? 0.75f : 0.0f;
    dflash2_tree_prep_eager_kernel<<<1, 32, 0, stream>>>(
        d_tvst, st ? st->d_params : nullptr, d_sw_in, d_ctrl, d_bctrl,
        draft_delta_ms, st ? st->cost_model : 1u, st ? st->single_damp : 1u,
        st ? st->chain_step2_damp : 0.0f, st ? st->cal8_active : 0u,
        st ? st->cal_sqrt_active : 0u, st ? st->tree_T_cap : DFLASH2_MAX_TREE);
}

void launch_dflash2_tree_ple_hash_gather_verify(
    int ple_fmt, uint64_t* d_row_ids, float* ple_emb, const int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const DFlash2TreeVerifyState* d_tvst,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream, const float* q4_lut)
{
    dflash2_tree_ple_hash_verify_kernel<<<1, 256, 0, stream>>>(
        d_row_ids, ple_prev, d_tvst, multipliers, head_offsets, head_vocabs,
        T, ngram_size, heads_per_ngram, ple_eos_id);
    dispatch_dflash2_ple_gather_verify(ple_fmt, ple_emb, ple_table, ple_scales, q4_lut, d_row_ids, T, n_heads, row_dim, stream);
}

void launch_dflash2_tree_ple_conv_verify(
    float* R_buf, const float* ple_gated, const float* ple_normed, const float* ple_hist,
    float* d_saved_normed, const float* conv1d_w, const DFlash2TreeVerifyState* d_tvst,
    uint32_t T, uint32_t hc_dim, cudaStream_t stream)
{
    dflash2_tree_ple_conv_verify_kernel<<<(hc_dim + 255u) / 256u, 256, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist, d_saved_normed, conv1d_w, d_tvst, T, hc_dim);
}

void launch_dflash2_tree_gdn_conv_silu_verify(
    float* qkv, const float* lin_hist, float* d_saved_raw, const float* conv1d_w,
    const DFlash2TreeVerifyState* d_tvst, uint32_t T, uint32_t conv_dim, cudaStream_t stream)
{
    dflash2_tree_gdn_conv_silu_verify_kernel<<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
        qkv, lin_hist, d_saved_raw, conv1d_w, d_tvst, T, conv_dim);
}

bool launch_dflash2_tree_gdn_scan_verify(
    float* d_lin_o, void* d_lin_state, const float* d_qkv,
    const float* d_ga, const float* d_gb,
    float* d_rec_delta_layer, float* d_rec_k_layer, float* d_rec_decay_layer,
    const DFlash2TreeVerifyState* d_tvst, uint32_t T,
    uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    cudaStream_t stream, bool state_bf16, const DFlash2LazyGdnState* d_lazy_gdn)
{
    if (Dl == 128u) {
        const dim3 grid(16u, Hv);
        if (state_bf16) {
            dflash2_tree_gdn_scan_verify_d128_kernel<true><<<grid, 128, 0, stream>>>(
                d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                d_tvst, d_lazy_gdn, T, Hk, Hv, vhead_tiled);
        } else {
            dflash2_tree_gdn_scan_verify_d128_kernel<false><<<grid, 128, 0, stream>>>(
                d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
                d_tvst, d_lazy_gdn, T, Hk, Hv, vhead_tiled);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((Dl + 3u) / 4u, Hv);
#define DISPATCH_TDF_SCAN(DIM) do { \
    if (state_bf16) { \
        dflash2_tree_gdn_scan_verify_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_tvst, d_lazy_gdn, T, Hk, Hv, vhead_tiled); \
    } else { \
        dflash2_tree_gdn_scan_verify_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            d_lin_o, d_lin_state, d_qkv, d_ga, d_gb, d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer, \
            d_tvst, d_lazy_gdn, T, Hk, Hv, vhead_tiled); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_TDF_SCAN(32);  break;
        case 64:  DISPATCH_TDF_SCAN(64);  break;
        case 96:  DISPATCH_TDF_SCAN(96);  break;
        default: return false;
    }
#undef DISPATCH_TDF_SCAN
    return cudaGetLastError() == cudaSuccess;
}

void launch_dflash2_tree_qsa_prep(
    int kv_mode, float* qout, float* gate,
    void* tree_k_layer, void* tree_v_layer,
    float* tree_ks_layer, float* tree_vs_layer,
    uint8_t* tree_kbs_layer, uint8_t* tree_vbs_layer,
    float* iqout, float* tree_ik_layer,
    const float* qg, const float* kp, const float* vp, const float* iqk,
    const float* gq, const float* gk, const float* giq,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t T, float eps, RopeArgs rp, cudaStream_t stream)
{
    const dim3 grid(H + Hkv + Hi + 1u, T);
    if (kv_mode == 2) {
        dflash2_tree_qsa_prep_kernel<2><<<grid, 32, 0, stream>>>(
            qout, gate, tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            iqout, tree_ik_layer, qg, kp, vp, iqk, gq, gk, giq, d_tvst, H, Hkv, D, Hi, Di, eps, rp);
    } else if (kv_mode == 1) {
        dflash2_tree_qsa_prep_kernel<1><<<grid, 32, 0, stream>>>(
            qout, gate, tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            iqout, tree_ik_layer, qg, kp, vp, iqk, gq, gk, giq, d_tvst, H, Hkv, D, Hi, Di, eps, rp);
    } else {
        dflash2_tree_qsa_prep_kernel<0><<<grid, 32, 0, stream>>>(
            qout, gate, tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            iqout, tree_ik_layer, qg, kp, vp, iqk, gq, gk, giq, d_tvst, H, Hkv, D, Hi, Di, eps, rp);
    }
}

void launch_dflash2_tree_qsa_patch_boundary_scores(
    bool idx_fp8, float* scores, const float* iq, const float* ik_cache, const float* tree_ik_layer,
    const float* idx_k_norm, const DFlash2TreeVerifyState* d_tvst,
    uint32_t score_stride, uint32_t T, uint32_t Hi, uint32_t Di,
    uint32_t ratio, uint32_t k_blocks, uint32_t ik_ring_mask, float eps, RopeArgs rp, cudaStream_t stream)
{
    if (idx_fp8) {
        dflash2_tree_qsa_patch_boundary_scores_kernel<true><<<T, 32, 0, stream>>>(
            scores, iq, ik_cache, tree_ik_layer, idx_k_norm, d_tvst,
            score_stride, Hi, Di, ratio, k_blocks, ik_ring_mask, eps, rp);
    } else {
        dflash2_tree_qsa_patch_boundary_scores_kernel<false><<<T, 32, 0, stream>>>(
            scores, iq, ik_cache, tree_ik_layer, idx_k_norm, d_tvst,
            score_stride, Hi, Di, ratio, k_blocks, ik_ring_mask, eps, rp);
    }
}

bool launch_dflash2_tree_qsa_attention(
    int kv_mode, float* out, float* partial, const float* q, const float* gate,
    const void* kc, const void* vc, const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const void* tree_k_layer, const void* tree_v_layer,
    const float* tree_ks_layer, const float* tree_vs_layer,
    const uint8_t* tree_kbs_layer, const uint8_t* tree_vbs_layer,
    const int32_t* sel, const uint32_t* n_sel, const uint32_t* is_sparse,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t T,
    uint32_t sel_stride, uint32_t splits, float scale, cudaStream_t stream,
    const int32_t* page_table)
{
    if (D != 256u || H != 8u * Hkv || splits == 0u || splits > 64u) return false;
    const dim3 grid(Hkv, T, splits);
    if (kv_mode == 2) {
        dflash2_tree_qsa_attention_gqa8_d256_kernel<2><<<grid, 256, 0, stream>>>(
            partial, q, kc, vc, k_scale, v_scale, k_bscale, v_bscale,
            tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            sel, n_sel, is_sparse, d_tvst, H, Hkv, sel_stride, splits, scale, page_table);
    } else if (kv_mode == 1) {
        dflash2_tree_qsa_attention_gqa8_d256_kernel<1><<<grid, 256, 0, stream>>>(
            partial, q, kc, vc, k_scale, v_scale, k_bscale, v_bscale,
            tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            sel, n_sel, is_sparse, d_tvst, H, Hkv, sel_stride, splits, scale, page_table);
    } else {
        dflash2_tree_qsa_attention_gqa8_d256_kernel<0><<<grid, 256, 0, stream>>>(
            partial, q, kc, vc, k_scale, v_scale, k_bscale, v_bscale,
            tree_k_layer, tree_v_layer, tree_ks_layer, tree_vs_layer, tree_kbs_layer, tree_vbs_layer,
            sel, n_sel, is_sparse, d_tvst, H, Hkv, sel_stride, splits, scale, page_table);
    }
    dflash2_tree_qsa_attn_merge_kernel<<<dim3(H, T), D, 0, stream>>>(out, partial, gate, H, D, splits);
    return cudaGetLastError() == cudaSuccess;
}

void launch_dflash2_tree_eval_accept(
    DFlash2TreeVerifyState* d_tvst, uint32_t* d_n_acc, uint32_t T,
    cudaStream_t stream, int32_t eos0, int32_t eos1)
{
    dflash2_tree_eval_accept_kernel<<<1, 32, 0, stream>>>(d_tvst, d_n_acc, T, eos0, eos1);
}

bool launch_dflash2_tree_gdn_commit_recovery(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const DFlash2TreeVerifyState* d_tvst, uint32_t num_gdn_layers,
    uint32_t Hk, uint32_t Hv, uint32_t Dl, cudaStream_t stream, bool state_bf16)
{
    const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv);
#define DISPATCH_TDF_REC(DIM) do { \
    if (state_bf16) { \
        dflash2_tree_gdn_commit_recovery_kernel<DIM, true><<<grid, 128, 0, stream>>>( \
            state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_tvst, Hk, Hv); \
    } else { \
        dflash2_tree_gdn_commit_recovery_kernel<DIM, false><<<grid, 128, 0, stream>>>( \
            state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_tvst, Hk, Hv); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_TDF_REC(32);  break;
        case 64:  DISPATCH_TDF_REC(64);  break;
        case 96:  DISPATCH_TDF_REC(96);  break;
        case 128: DISPATCH_TDF_REC(128); break;
        default: return false;
    }
#undef DISPATCH_TDF_REC
    return cudaGetLastError() == cudaSuccess;
}

void launch_dflash2_tree_commit_conv_ple(
    float** gdn_hist_ptrs, const float* gdn_saved_raw,
    uint32_t num_gdn_layers, uint32_t conv_dim, uint32_t lin_conv_k,
    float* ple_hist, const float* ple_saved_normed, uint32_t hc_dim, uint32_t ple_hist_frames,
    int32_t* ple_prev, const DFlash2TreeVerifyState* d_tvst, uint32_t ple_ngram_size, cudaStream_t stream)
{
    if ((conv_dim & 3u) == 0u && (hc_dim & 3u) == 0u) {
        const uint32_t max_c4 = std::max<uint32_t>(conv_dim >> 2, hc_dim >> 2);
        const dim3 grid(std::max<uint32_t>(1u, (max_c4 + 255u) / 256u), num_gdn_layers + 1u);
        dflash2_tree_commit_conv_ple_v2_kernel<<<grid, 256, 0, stream>>>(
            gdn_hist_ptrs, gdn_saved_raw, num_gdn_layers, conv_dim, lin_conv_k - 1u,
            ple_hist, ple_saved_normed, hc_dim, ple_hist_frames,
            ple_prev, d_tvst, ple_ngram_size);
        return;
    }
    const uint64_t work = std::max<uint64_t>((uint64_t)num_gdn_layers * conv_dim, (uint64_t)hc_dim);
    const uint32_t blocks = (uint32_t)std::min<uint64_t>(512ull, std::max<uint64_t>(1ull, (work + 255ull) / 256ull));
    dflash2_tree_commit_conv_ple_kernel<<<blocks, 256, 0, stream>>>(
        gdn_hist_ptrs, gdn_saved_raw, num_gdn_layers, conv_dim, lin_conv_k - 1u,
        ple_hist, ple_saved_normed, hc_dim, ple_hist_frames,
        ple_prev, d_tvst, ple_ngram_size);
}

void launch_dflash2_tree_qsa_commit_kv(
    const DFlash2QsaTreeCommitArgs& args,
    const DFlash2TreeVerifyState* d_tvst,
    cudaStream_t stream)
{
    const dim3 grid_kv(args.num_qsa, DFLASH2_MAX_TREE);
    if (args.kv_mode == 2) {
        dflash2_tree_qsa_commit_kv_kernel<2><<<grid_kv, 256, 0, stream>>>(args, d_tvst);
    } else if (args.kv_mode == 1) {
        dflash2_tree_qsa_commit_kv_kernel<1><<<grid_kv, 256, 0, stream>>>(args, d_tvst);
    } else {
        dflash2_tree_qsa_commit_kv_kernel<0><<<grid_kv, 256, 0, stream>>>(args, d_tvst);
    }
    if (args.idx_fp8) {
        dflash2_tree_qsa_commit_bk_kernel<true><<<grid_kv, 32, 0, stream>>>(
            args.ik_caches, args.block_keys, args.block_scales, args.idx_k_norms, d_tvst,
            args.num_qsa, args.Di, args.ratio, args.ik_ring_mask, args.rms_norm_eps, args.rope, args.page_table);
    } else {
        dflash2_tree_qsa_commit_bk_kernel<false><<<grid_kv, 32, 0, stream>>>(
            args.ik_caches, args.block_keys, args.block_scales, args.idx_k_norms, d_tvst,
            args.num_qsa, args.Di, args.ratio, args.ik_ring_mask, args.rms_norm_eps, args.rope, args.page_table);
    }
}

static bool enqueue_dflash2_commit_tree_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2TreeVerifyState* d_tvst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream)
{
    const DFlash2Config& cfg = st->cfg;
    const uint32_t blk = cfg.block_size;
    const uint32_t commit_cap = st->chain_enabled ? DFLASH2_MAX_TREE : blk; /* 16 rows when chained DFlash2 enabled, 8 when disabled */
    const uint32_t E = cfg.hidden_size;
    const uint32_t kv_dim = cfg.kv_dim();
    const uint32_t row_elems = cfg.num_taps() * E;

    dflash2_gather_tree_taps_kernel<<<commit_cap, 256, 0, stream>>>(
        st->d_tree_taps_compact, d_taps, d_tvst, row_elems);

    if (!dflash2_linear_forward(st, st->d_ctx_proj, st->fc, st->d_tree_taps_compact, commit_cap, stream, true)) return false;
    df2_pdl_launch(dflash2_rms_norm_kernel, dim3(commit_cap), dim3(256), 0, stream,
        st->d_ctx_proj, st->hidden_norm, st->d_ctx_h, E, cfg.rms_norm_eps);

    if (cfg.head_dim == 128u && cfg.num_layers <= DFLASH2_MAX_LAYERS &&
        (size_t)cfg.num_layers * commit_cap <= kCtxChunkRows) {
        DFlash2MultiLayerKvRingArgs kv_args{};
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const DFlash2LayerWeights& ly = st->layers[l];
            __nv_bfloat16* layer_kv = st->d_ctx_kv + (size_t)l * commit_cap * (2u * kv_dim);
            if (!dflash2_linear_forward(st, layer_kv, ly.kv_proj, st->d_ctx_h, commit_cap, stream, true)) return false;
            kv_args.k_norm[l] = ly.k_norm;
            kv_args.k_ring[l] = ly.k_ring;
            kv_args.v_ring[l] = ly.v_ring;
        }
        df2_pdl_launch(dflash2_kv_split_norm_rope_store_multi_kernel<2>,
            dim3(commit_cap, cfg.num_kv_heads, cfg.num_layers), dim3(64), 0, stream,
            st->d_ctx_kv, kv_args, (const DFlash2VerifyState*)nullptr, d_tvst,
            (int64_t)0, commit_cap, cfg.num_kv_heads, st->ring_slots, cfg.rms_norm_eps, st->rope);
    } else {
        for (uint32_t l = 0u; l < cfg.num_layers; ++l) {
            const DFlash2LayerWeights& ly = st->layers[l];
            if (!dflash2_linear_forward(st, st->d_ctx_kv, ly.kv_proj, st->d_ctx_h, commit_cap, stream)) return false;
            if (cfg.head_dim == 128u) {
                dflash2_kv_split_norm_rope_store_tree_devpos_kernel<<<dim3(commit_cap, cfg.num_kv_heads), 64, 0, stream>>>(
                    st->d_ctx_kv, ly.k_norm, ly.k_ring, ly.v_ring, d_tvst,
                    cfg.num_kv_heads, st->ring_slots, cfg.rms_norm_eps, st->rope);
            } else {
                dflash2_split_qkv_kernel<<<dim3(commit_cap, (2u * kv_dim + 255u) / 256u), 256, 0, stream>>>(
                    st->d_ctx_kv, nullptr, st->d_k, st->d_v, 0u, kv_dim);
                dflash2_rms_norm_kernel<<<commit_cap * cfg.num_kv_heads, 128, 0, stream>>>(
                    st->d_k, ly.k_norm, st->d_k, cfg.head_dim, cfg.rms_norm_eps);
                dflash2_neox_rope_tree_devpos_kernel<<<dim3(commit_cap, cfg.num_kv_heads), 128, 0, stream>>>(
                    st->d_k, cfg.num_kv_heads, cfg.head_dim, d_tvst, st->rope);
                dflash2_store_ring_kv_tree_devpos_kernel<<<dim3(commit_cap, (kv_dim + 255u) / 256u), 256, 0, stream>>>(
                    st->d_k, st->d_v, ly.k_ring, ly.v_ring, d_tvst, st->ring_slots, kv_dim);
            }
        }
    }

    df2_pdl_launch(dflash2_set_params_from_tvst_kernel, dim3(1u), dim3(32), 0, stream,
        st->d_params, d_tvst, cfg.mask_token_id, blk,
        st->d_supp_ids, st->d_supp_meta, st->shortlist_vocab, cfg.vocab_size,
        st->chain_enabled ? 1u : 0u, st->d_draft_sample_cfg,
        (st->chain_enabled && st->max_chain_steps >= 3u && st->tree_T_cap > 16u) ? 1u : 0u);
    return cudaGetLastError() == cudaSuccess;
}

bool dflash2_commit_taps_tree_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2TreeVerifyState* d_tvst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream)
{
    if (!st || !d_tvst || !d_taps) return false;
    if (st->use_cuda_graph) {
        if (!st->tree_commit_vst_graph_exec ||
            st->tree_commit_bound_tvst != d_tvst ||
            st->tree_commit_bound_taps != d_taps)
        {
            if (st->tree_commit_vst_graph_exec) {
                cudaGraphExecDestroy(st->tree_commit_vst_graph_exec);
                st->tree_commit_vst_graph_exec = nullptr;
            }
            if (st->tree_commit_vst_graph) {
                cudaGraphDestroy(st->tree_commit_vst_graph);
                st->tree_commit_vst_graph = nullptr;
            }
            cudaError_t serr = cudaStreamSynchronize(stream);
            if (serr != cudaSuccess) {
                fprintf(stderr, "dflash2: sync error %s\n", cudaGetErrorString(serr));
                return false;
            }
            if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                bool gok = enqueue_dflash2_commit_tree_from_vst_and_prep(st, d_tvst, d_taps, stream);
                cudaError_t end_err = cudaStreamEndCapture(stream, &st->tree_commit_vst_graph);
                if (gok && end_err == cudaSuccess &&
                    cudaGraphInstantiate(&st->tree_commit_vst_graph_exec, st->tree_commit_vst_graph, 0) == cudaSuccess) {
                    st->tree_commit_bound_tvst = d_tvst;
                    st->tree_commit_bound_taps = d_taps;
                } else {
                    if (st->tree_commit_vst_graph) {
                        cudaGraphDestroy(st->tree_commit_vst_graph);
                        st->tree_commit_vst_graph = nullptr;
                    }
                    return enqueue_dflash2_commit_tree_from_vst_and_prep(st, d_tvst, d_taps, stream);
                }
            } else {
                return enqueue_dflash2_commit_tree_from_vst_and_prep(st, d_tvst, d_taps, stream);
            }
        }
        return cudaGraphLaunch(st->tree_commit_vst_graph_exec, stream) == cudaSuccess;
    }
    return enqueue_dflash2_commit_tree_from_vst_and_prep(st, d_tvst, d_taps, stream);
}

bool launch_dflash2_verify_sampled(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    const int32_t* d_vtoks,
    const DFlash2DraftDist* d_draft_dists,
    uint32_t spec_B,
    uint32_t spec_kd,
    RadixSamplerState* d_state,
    uint32_t B_rows,
    uint32_t vocab_size,
    cudaStream_t stream,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    uint32_t spec_row_base,
    uint32_t draft_dist_sess_mask)
{
    if (B_rows == 0u || B_rows > MAX_BATCH_SESSIONS || vocab_size == 0u ||
        !d_out_tokens || !d_logits || !d_params || !d_state) {
        return false;
    }

    bool any_topk_radix  = false;
    bool any_topp_radix  = false;
    bool any_stoch_radix = false;
    bool any_top20       = false;
    bool any_greedy      = false;
    if (h_params != nullptr) {
        for (uint32_t r = 0u; r < B_rows; ++r) {
            const SamplingRowParams& p = h_params[r];
            if (df2_sampling_is_greedy(p)) {
                any_greedy = true;
            } else if (df2_row_top20_hd(p, vocab_size)) {
                any_top20 = true;
            } else {
                any_stoch_radix = true;
                if (p.top_k > 1u && p.top_k < vocab_size) any_topk_radix = true;
                if (isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) any_topp_radix = true;
            }
        }
    } else {
        /* CUDA Graph capture: 1-pass Top-20 fast path handles greedy + top_k in [2..20],
         * then radix fallback skips fast rows on line 1 while handling top_k == 0 or top_k > 20! */
        any_top20       = (vocab_size > 2u);
        any_stoch_radix = true;
        any_topk_radix  = true;
        any_topp_radix  = true;
    }

    const bool run_fast       = any_top20;
    const bool run_radix      = (h_params == nullptr) ? true : (any_stoch_radix || (!run_fast && any_greedy));
    const bool skip_fast_rows = run_fast;

    if (run_fast) {
        const uint32_t max_useful_splits = (vocab_size > 1024u) ? ((vocab_size + 1023u) / 1024u) : 1u;
        uint32_t fast_splits = 1u;
        if (B_rows < 16u && max_useful_splits > 1u) {
            const uint32_t target = (B_rows == 1u) ? 48u : ((96u + B_rows - 1u) / B_rows);
            fast_splits = target;
            if (fast_splits > 48u) fast_splits = 48u;
            if (fast_splits > max_useful_splits) fast_splits = max_useful_splits;
        }
        if (fast_splits == 1u) {
            df2_top20_single_stage_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                d_out_tokens, d_logits, d_params, d_vtoks, d_draft_dists,
                spec_B, spec_kd, spec_row_base, draft_dist_sess_mask,
                d_presence_bits, presence_words, vocab_size);
        } else {
            const dim3 fast_grid(fast_splits, B_rows);
            /* Standard serialized launches ONLY (NO PDL on SM121 — avoids LDG.E.CONSTANT staleness!) */
            df2_top20_split_stage1_kernel<<<fast_grid, DF2_SAMP_THREADS, 0, stream>>>(
                d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                d_presence_bits, presence_words, vocab_size, fast_splits, d_state);
            df2_top20_split_stage2_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                d_out_tokens, d_logits, d_params, d_vtoks, d_draft_dists,
                spec_B, spec_kd, spec_row_base, draft_dist_sess_mask,
                d_presence_bits, presence_words, vocab_size, fast_splits, d_state);
        }
    }

    if (run_radix) {
        const bool has_drafts = (d_vtoks != nullptr && spec_B > 0u && spec_kd > 0u &&
                                 spec_row_base < spec_B * spec_kd);
        const uint32_t parts = (B_rows == 1u) ? 64u : ((B_rows <= 2u) ? 32u : ((B_rows <= 8u) ? 16u : 8u));
        const dim3 grid(parts, B_rows);

        df2_radix_sampler_init_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
            d_params, vocab_size, skip_fast_rows, d_state);

        df2_radix_max_part_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
            d_logits, d_params, d_vtoks, spec_B, spec_row_base,
            d_presence_bits, presence_words, vocab_size, parts, skip_fast_rows, d_state);
        df2_radix_max_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
            d_out_tokens, d_params, vocab_size, parts, skip_fast_rows, d_state);

        if (any_stoch_radix) {
            if (any_topk_radix) {
                for (int shift = 24; shift >= 0; shift -= 8) {
                    df2_radix_topk_hist_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
                        d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                        d_presence_bits, presence_words, vocab_size, parts, shift, d_state);
                    df2_radix_topk_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                        d_params, vocab_size, shift, d_state);
                }
            }
            if (any_topp_radix) {
                df2_radix_sum_part_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
                    d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
                df2_radix_sum_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                    d_params, parts, d_state);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    df2_radix_topp_hist_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
                        d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                        d_presence_bits, presence_words, vocab_size, parts, shift, d_state);
                    df2_radix_topp_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                        d_params, shift, d_state);
                }
            }
            if (has_drafts) {
                df2_radix_spec_accept_part_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
                    d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
                df2_radix_spec_accept_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                    d_out_tokens, d_logits, d_params, d_vtoks, d_draft_dists,
                    spec_B, spec_kd, spec_row_base, draft_dist_sess_mask,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
            }
            df2_radix_select_part_kernel<<<grid, DF2_SAMP_THREADS, 0, stream>>>(
                d_logits, d_params, d_vtoks, d_draft_dists,
                spec_B, spec_kd, spec_row_base, draft_dist_sess_mask,
                d_presence_bits, presence_words, vocab_size, parts, d_state);
            df2_radix_select_reduce_kernel<<<B_rows, DF2_SAMP_THREADS, 0, stream>>>(
                d_out_tokens, d_params, parts, d_state);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Sprint 29C: T = 64 Linear Suffix Big-Jump, Startup Cost Probe, 8-Bin Cal
 * ============================================================================ */

bool dflash2_suffix_bigjump_enabled() {
    return df2_suffix_bigjump_env_cached();
}

void launch_dflash2_eval_accept_linear64(
    DFlash2Linear64VerifyState* d_vst64,
    uint32_t* d_n_acc,
    uint32_t kd,
    cudaStream_t stream,
    int32_t eos0,
    int32_t eos1)
{
    if (!d_vst64) return;
    dflash2_eval_accept_linear64_kernel<<<1, 32, 0, stream>>>(d_vst64, d_n_acc, kd, eos0, eos1);
}

bool launch_dflash2_gdn_scan_verify_linear64(
    float* d_lin_o,
    void* d_lin_state,
    const float* d_qkv,
    const float* d_ga,
    const float* d_gb,
    float* d_rec_delta_layer,
    float* d_rec_k_layer,
    float* d_rec_decay_layer,
    uint32_t T,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    bool vhead_tiled,
    cudaStream_t stream,
    bool state_bf16)
{
    if (T == 0u || T > DFLASH2_SUFFIX_BIGJUMP_MAX_T) return false;
    return launch_dflash2_gdn_scan_verify(
        d_lin_o, d_lin_state, d_qkv, d_ga, d_gb,
        d_rec_delta_layer, d_rec_k_layer, d_rec_decay_layer,
        /*d_lazy_gdn=*/nullptr, T, Hk, Hv, Dl, vhead_tiled,
        /*commit_inplace=*/false, stream, state_bf16);
}

bool dflash2_cost_v39_enabled() {
    const char* ev = getenv("SPARKLES_DF2_COST_V39");
    if (ev != nullptr && (strcmp(ev, "0") == 0 || strcmp(ev, "false") == 0 || strcmp(ev, "off") == 0)) {
        return false;
    }
    return true;
}

void dflash2_verify_cost_table_init_v39(DFlash2VerifyCostTable* out) {
    if (!out) return;
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 0u; k < DFLASH2_MAX_TREE; ++k) {
            out->cost_ms[gi][k] = kDf2TreeCostV39Defaults[gi][k];
        }
        out->cost_ms_t64[gi] = kDf2TreeCostV39T64Defaults[gi];
    }
    out->probed_mask      = 0u;
    out->probe_elapsed_ms = 0.0f;
}

static bool dflash2_batch_cost_v311_enabled() {
    const char* ev = getenv("SPARKLES_DF2_BATCH_COST_V311");
    if (ev != nullptr && (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0 || strcmp(ev, "on") == 0)) {
        return true;
    }
    return false;
}

bool dflash2_batch_cost_trellis_enabled() {
    const char* ev = getenv("SPARKLES_DF2_BATCH_COST_TRELLIS");
    if (ev != nullptr && (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0 || strcmp(ev, "on") == 0)) {
        return true;
    }
    return false;
}

bool dflash2_apply_trellis_batch_cost_table(cudaStream_t stream) {
    bool ok = true;
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Bf16, kDf2BatchCostTrellisDefaults_Bf16, sizeof(kDf2BatchCostTrellisDefaults_Bf16),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Fp32, kDf2BatchCostTrellisDefaults_Fp32, sizeof(kDf2BatchCostTrellisDefaults_Fp32),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    return ok;
}

static bool dflash2_cost_v313_enabled() {
    const char* ev = getenv("SPARKLES_DF2_COST_V313");
    if (ev != nullptr && (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0 || strcmp(ev, "on") == 0)) {
        return true;
    }
    return false;
}

bool dflash2_cost_v312_enabled() {
    const char* ev = getenv("SPARKLES_DF2_COST_V312");
    if (ev != nullptr && (strcmp(ev, "1") == 0 || strcmp(ev, "true") == 0 || strcmp(ev, "on") == 0)) {
        return true;
    }
    return false;
}

bool dflash2_cal_sqrt_enabled() {
    return df2_cal_sqrt_env_cached();
}

void dflash2_verify_cost_table_init_v312(DFlash2VerifyCostTable* out) {
    if (!out) return;
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 0u; k < DFLASH2_MAX_TREE; ++k) {
            out->cost_ms[gi][k] = kDf2TreeCostV312Defaults[gi][k];
        }
        out->cost_ms_t64[gi] = kDf2TreeCostV312T64Defaults[gi];
    }
    out->probed_mask      = 0u;
    out->probe_elapsed_ms = 0.0f;
}

bool dflash2_apply_v312_cost_table(cudaStream_t stream) {
    bool ok = true;
    const bool use_trellis_batch = dflash2_batch_cost_trellis_enabled();
    const void* src_bf16 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Bf16 : (const void*)kDf2BatchCostV312Defaults_Bf16;
    const void* src_fp32 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Fp32 : (const void*)kDf2BatchCostV312Defaults_Fp32;
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2TreeCostPost24B, kDf2TreeCostV312Defaults, sizeof(kDf2TreeCostV312Defaults),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Bf16, src_bf16, sizeof(kDf2BatchCostV312Defaults_Bf16),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Fp32, src_fp32, sizeof(kDf2BatchCostV312Defaults_Fp32),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    return ok;
}

bool dflash2_apply_v39_cost_table(cudaStream_t stream) {
    const bool use_trellis_batch = dflash2_batch_cost_trellis_enabled();
    if (dflash2_cost_v313_enabled()) {
        bool ok = true;
        const bool use_v311_batch = dflash2_batch_cost_v311_enabled();
        const void* src_bf16 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Bf16
                             : (use_v311_batch   ? (const void*)kDf2BatchCostV311Defaults_Bf16
                                                 : (const void*)kDf2BatchCostV39Defaults_Bf16);
        const void* src_fp32 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Fp32
                             : (use_v311_batch   ? (const void*)kDf2BatchCostV311Defaults_Fp32
                                                 : (const void*)kDf2BatchCostV39Defaults_Fp32);
        ok = ok && (cudaMemcpyToSymbolAsync(
                        kDf2TreeCostPost24B, kDf2TreeCostV313Defaults, sizeof(kDf2TreeCostV313Defaults),
                        0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ok = ok && (cudaMemcpyToSymbolAsync(
                        kDf2BatchCostPost24B_Bf16, src_bf16, sizeof(kDf2BatchCostV39Defaults_Bf16),
                        0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        ok = ok && (cudaMemcpyToSymbolAsync(
                        kDf2BatchCostPost24B_Fp32, src_fp32, sizeof(kDf2BatchCostV39Defaults_Fp32),
                        0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
        return ok;
    }
    if (dflash2_cost_v312_enabled()) {
        return dflash2_apply_v312_cost_table(stream);
    }
    bool ok = true;
    const bool use_v311_batch = dflash2_batch_cost_v311_enabled();
    const void* src_bf16 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Bf16
                         : (use_v311_batch   ? (const void*)kDf2BatchCostV311Defaults_Bf16
                                             : (const void*)kDf2BatchCostV39Defaults_Bf16);
    const void* src_fp32 = use_trellis_batch ? (const void*)kDf2BatchCostTrellisDefaults_Fp32
                         : (use_v311_batch   ? (const void*)kDf2BatchCostV311Defaults_Fp32
                                             : (const void*)kDf2BatchCostV39Defaults_Fp32);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2TreeCostPost24B, kDf2TreeCostV39Defaults, sizeof(kDf2TreeCostV39Defaults),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Bf16, src_bf16, sizeof(kDf2BatchCostV39Defaults_Bf16),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    ok = ok && (cudaMemcpyToSymbolAsync(
                    kDf2BatchCostPost24B_Fp32, src_fp32, sizeof(kDf2BatchCostV39Defaults_Fp32),
                    0u, cudaMemcpyHostToDevice, stream) == cudaSuccess);
    return ok;
}

void dflash2_verify_cost_table_init_defaults(DFlash2VerifyCostTable* out) {
    if (!out) return;
    if (dflash2_cost_v313_enabled()) {
        for (uint32_t gi = 0u; gi < 2u; ++gi) {
            for (uint32_t k = 0u; k < DFLASH2_MAX_TREE; ++k) {
                out->cost_ms[gi][k] = kDf2TreeCostV313Defaults[gi][k];
            }
            out->cost_ms_t64[gi] = kDf2TreeCostV313T64Defaults[gi];
        }
        out->probed_mask      = 0u;
        out->probe_elapsed_ms = 0.0f;
        return;
    }
    if (dflash2_cost_v312_enabled()) {
        dflash2_verify_cost_table_init_v312(out);
        return;
    }
    if (dflash2_cost_v39_enabled()) {
        dflash2_verify_cost_table_init_v39(out);
        return;
    }
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 0u; k < DFLASH2_MAX_TREE; ++k) {
            out->cost_ms[gi][k] = kDf2TreeCostPost24BDefaults[gi][k];
        }
        out->cost_ms_t64[gi] = kDf2TreeCostT64Defaults[gi];
    }
    out->probed_mask      = 0u;
    out->probe_elapsed_ms = 0.0f;
}

float dflash2_verify_cost_ms(
    const DFlash2VerifyCostTable* tbl,
    uint32_t T,
    bool gdn_bf16,
    float draft_delta_ms)
{
    const uint32_t gi = gdn_bf16 ? 1u : 0u;
    const uint32_t t_clamped = (T == 0u) ? 1u : ((T > DFLASH2_SUFFIX_BIGJUMP_MAX_T) ? DFLASH2_SUFFIX_BIGJUMP_MAX_T : T);
    float base_ms = 0.0f;
    if (t_clamped <= DFLASH2_MAX_TREE) {
        base_ms = tbl ? tbl->cost_ms[gi][t_clamped - 1u] : kDf2TreeCostPost24BDefaults[gi][t_clamped - 1u];
    } else {
        const float c32 = tbl ? tbl->cost_ms[gi][DFLASH2_MAX_TREE - 1u] : kDf2TreeCostPost24BDefaults[gi][DFLASH2_MAX_TREE - 1u];
        const float c64 = tbl ? tbl->cost_ms_t64[gi] : kDf2TreeCostT64Defaults[gi];
        const float frac = static_cast<float>(t_clamped - DFLASH2_MAX_TREE) /
                           static_cast<float>(DFLASH2_SUFFIX_BIGJUMP_MAX_T - DFLASH2_MAX_TREE);
        base_ms = c32 + frac * (c64 - c32);
    }
    return fmaxf(0.05f, base_ms + draft_delta_ms);
}

bool dflash2_probe_verify_cost_table(
    DFlash2VerifyCostTable* out_tbl,
    bool gdn_bf16,
    DFlash2VerifyProbeFn probe_fn,
    void* user_ctx,
    cudaStream_t stream,
    float budget_ms)
{
    if (!out_tbl || !probe_fn) return false;
    dflash2_verify_cost_table_init_defaults(out_tbl);

    cudaEvent_t ev_s = nullptr, ev_e = nullptr;
    if (cudaEventCreate(&ev_s) != cudaSuccess) return false;
    if (cudaEventCreate(&ev_e) != cudaSuccess) {
        cudaEventDestroy(ev_s);
        return false;
    }

    const bool full_probe = ([]() {
        const char* v = getenv("SPARKLES_DF2_COST_PROBE_FULL");
        return v != nullptr && v[0] == '1';
    })();

    constexpr uint32_t kMaxAnchors = 9u;
    constexpr uint32_t kDefaultAnchors[6] = {1u, 8u, 16u, 24u, 32u, 64u};
    constexpr uint32_t kFullAnchors[9]    = {1u, 4u, 8u, 12u, 16u, 20u, 24u, 32u, 64u};
    const uint32_t n_anchors = full_probe ? 9u : 6u;
    const uint32_t* anchors  = full_probe ? kFullAnchors : kDefaultAnchors;
    uint32_t meas_T[kMaxAnchors]  = {};
    float    meas_ms[kMaxAnchors] = {};
    uint32_t n_meas = 0u;
    float    total_ms = 0.0f;
    const float eff_budget = full_probe ? 1e6f : ((budget_ms > 0.0f) ? budget_ms : 50.0f);

    bool ok = true;
    for (uint32_t i = 0u; i < n_anchors; ++i) {
        if (!full_probe && i >= 2u && total_ms >= eff_budget) break;
        const uint32_t T = anchors[i];
        float dt_ms = 0.0f;
        if (full_probe) {
            constexpr int kWarm = 2;
            constexpr int kReps = 5;
            float reps[kReps] = {};
            bool probe_ok = true;
            for (int r = 0; r < kWarm + kReps; ++r) {
                if (cudaEventRecord(ev_s, stream) != cudaSuccess ||
                    !probe_fn(T, stream, user_ctx) ||
                    cudaEventRecord(ev_e, stream) != cudaSuccess ||
                    cudaEventSynchronize(ev_e) != cudaSuccess) {
                    probe_ok = false;
                    break;
                }
                float t_ms = 0.0f;
                if (cudaEventElapsedTime(&t_ms, ev_s, ev_e) != cudaSuccess || !std::isfinite(t_ms)) {
                    probe_ok = false;
                    break;
                }
                if (r >= kWarm) reps[r - kWarm] = t_ms;
            }
            if (!probe_ok) {
                if (T == 64u) break; /* T=64 linear64 graph optional */
                ok = false;
                break;
            }
            std::sort(reps, reps + kReps);
            dt_ms = reps[kReps / 2];
            fprintf(stderr, "dflash2_probe_full: T=%2u VerBusy=%.3f ms (reps: %.2f %.2f %.2f %.2f %.2f)\n",
                    T, dt_ms, reps[0], reps[1], reps[2], reps[3], reps[4]);
        } else {
            if (cudaEventRecord(ev_s, stream) != cudaSuccess ||
                !probe_fn(T, stream, user_ctx) ||
                cudaEventRecord(ev_e, stream) != cudaSuccess ||
                cudaEventSynchronize(ev_e) != cudaSuccess) {
                ok = false;
                break;
            }
            if (cudaEventElapsedTime(&dt_ms, ev_s, ev_e) != cudaSuccess || !std::isfinite(dt_ms)) {
                ok = false;
                break;
            }
        }
        dt_ms = fmaxf(dt_ms, 0.05f);
        total_ms += dt_ms;
        if (n_meas > 0u && dt_ms < meas_ms[n_meas - 1u]) {
            dt_ms = meas_ms[n_meas - 1u];
        }
        meas_T[n_meas]  = T;
        meas_ms[n_meas] = dt_ms;
        ++n_meas;
    }

    cudaEventDestroy(ev_s);
    cudaEventDestroy(ev_e);
    if (!ok || n_meas == 0u) return false;

    const uint32_t gi = gdn_bf16 ? 1u : 0u;
    const uint32_t last_T = meas_T[n_meas - 1u];
    const float last_def  = (last_T <= DFLASH2_MAX_TREE)
                                ? kDf2TreeCostPost24BDefaults[gi][last_T - 1u]
                                : kDf2TreeCostT64Defaults[gi];
    const float tail_ratio = fmaxf(0.1f, meas_ms[n_meas - 1u] / fmaxf(last_def, 0.1f));

    for (uint32_t T = 1u; T <= DFLASH2_MAX_TREE; ++T) {
        float v = 0.0f;
        if (T <= meas_T[0]) {
            v = meas_ms[0];
        } else if (T <= last_T) {
            uint32_t seg = 0u;
            while (seg + 1u < n_meas && meas_T[seg + 1u] < T) ++seg;
            const uint32_t t0 = meas_T[seg];
            const uint32_t t1 = meas_T[seg + 1u];
            const float f = (t1 > t0) ? (static_cast<float>(T - t0) / static_cast<float>(t1 - t0)) : 0.0f;
            v = meas_ms[seg] + f * (meas_ms[seg + 1u] - meas_ms[seg]);
        } else {
            v = kDf2TreeCostPost24BDefaults[gi][T - 1u] * tail_ratio;
        }
        if (T > 1u && v < out_tbl->cost_ms[gi][T - 2u]) v = out_tbl->cost_ms[gi][T - 2u];
        out_tbl->cost_ms[gi][T - 1u] = v;
    }
    if (last_T == DFLASH2_SUFFIX_BIGJUMP_MAX_T) {
        out_tbl->cost_ms_t64[gi] = fmaxf(meas_ms[n_meas - 1u], out_tbl->cost_ms[gi][DFLASH2_MAX_TREE - 1u]);
    } else {
        out_tbl->cost_ms_t64[gi] = fmaxf(
            kDf2TreeCostT64Defaults[gi] * tail_ratio,
            out_tbl->cost_ms[gi][DFLASH2_MAX_TREE - 1u]);
    }

    out_tbl->probed_mask     |= (gdn_bf16 ? 2u : 1u);
    out_tbl->probe_elapsed_ms = total_ms;
    return true;
}

bool dflash2_set_verify_cost_table(
    DFlash2State* st,
    const DFlash2VerifyCostTable* tbl,
    cudaStream_t stream)
{
    (void)st;
    if (!tbl) return false;
    return cudaMemcpyToSymbolAsync(
               kDf2TreeCostPost24B, tbl->cost_ms, sizeof(tbl->cost_ms),
               0u, cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

bool dflash2_reset_verify_cost_table(cudaStream_t stream) {
    return cudaMemcpyToSymbolAsync(
               kDf2TreeCostPost24B, kDf2TreeCostPost24BDefaults, sizeof(kDf2TreeCostPost24BDefaults),
               0u, cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

bool dflash2_cal8_enabled() {
    return df2_cal8_env_cached();
}

void dflash2_cal8_init(
    DFlash2Cal8State* st,
    float alpha,
    float min_mult,
    float max_mult,
    float prior_weight)
{
    if (!st) return;
    const float a  = (std::isfinite(alpha) && alpha > 0.0f && alpha <= 1.0f) ? alpha : 0.12f;
    const float lo = (std::isfinite(min_mult) && min_mult > 0.0f) ? min_mult : 0.55f;
    const float hi = (std::isfinite(max_mult) && max_mult >= lo) ? max_mult : fmaxf(lo, 1.05f);
    const float pw = (std::isfinite(prior_weight) && prior_weight >= 0.0f) ? prior_weight : 4.0f;
    st->alpha        = a;
    st->min_mult     = lo;
    st->max_mult     = hi;
    st->prior_weight = pw;
    for (uint32_t b = 0u; b < DFLASH2_CAL8_BINS; ++b) {
        const float mid = (static_cast<float>(b) + 0.5f) / static_cast<float>(DFLASH2_CAL8_BINS);
        st->ema_pred[b] = mid;
        st->ema_acc[b]  = mid;
        st->mult[b]     = 1.0f;
        st->count[b]    = 0u;
    }
}

uint32_t dflash2_cal8_bin(float p) {
    if (!std::isfinite(p) || p <= 0.0f) return 0u;
    if (p >= 1.0f) return DFLASH2_CAL8_BINS - 1u;
    const uint32_t b = static_cast<uint32_t>(p * static_cast<float>(DFLASH2_CAL8_BINS));
    return (b < DFLASH2_CAL8_BINS) ? b : (DFLASH2_CAL8_BINS - 1u);
}

void dflash2_cal8_observe(DFlash2Cal8State* st, float pred_prob, float obs_accept) {
    if (!st || !std::isfinite(pred_prob) || !std::isfinite(obs_accept)) return;
    const float p = fminf(fmaxf(pred_prob, 1e-4f), 1.0f);
    const float y = fminf(fmaxf(obs_accept, 0.0f), 1.0f);
    const uint32_t b = dflash2_cal8_bin(p);
    const float a = st->alpha;
    st->ema_pred[b] = (1.0f - a) * st->ema_pred[b] + a * p;
    st->ema_acc[b]  = (1.0f - a) * st->ema_acc[b]  + a * y;
    st->count[b]   += 1u;
    const float cnt = static_cast<float>(st->count[b]);
    const float w   = cnt / (cnt + st->prior_weight);
    const float raw = st->ema_acc[b] / fmaxf(st->ema_pred[b], 1e-4f);
    const float m   = 1.0f + w * (raw - 1.0f);
    st->mult[b]     = fminf(fmaxf(m, st->min_mult), st->max_mult);
}

void dflash2_cal8_observe_round(
    DFlash2Cal8State* st,
    const float* slot_probs,
    uint32_t kd,
    uint32_t n_acc)
{
    if (!st || !slot_probs || kd == 0u) return;
    const uint32_t acc_clamped = (n_acc < kd) ? n_acc : kd;
    for (uint32_t i = 0u; i < acc_clamped; ++i) {
        dflash2_cal8_observe(st, slot_probs[i], 1.0f);
    }
    if (acc_clamped < kd) {
        dflash2_cal8_observe(st, slot_probs[acc_clamped], 0.0f);
    }
}

float dflash2_cal8_calibrate_prob(const DFlash2Cal8State* st, float raw_prob) {
    if (!std::isfinite(raw_prob)) return 0.0f;
    const float p = fminf(fmaxf(raw_prob, 0.0f), 1.0f);
    if (!st) return p;
    const uint32_t b = dflash2_cal8_bin(p);
    return fminf(fmaxf(p * st->mult[b], 0.0f), 1.0f);
}

float dflash2_cal8_effective_prob_cal(const DFlash2Cal8State* st, float slot0_prob) {
    if (!st) return 1.0f;
    const uint32_t b = dflash2_cal8_bin(slot0_prob);
    return fminf(fmaxf(st->mult[b], st->min_mult), 1.00f);
}

bool dflash2_set_cal8_multipliers(
    DFlash2State* st,
    const DFlash2Cal8State* cal8,
    cudaStream_t stream)
{
    if (!cal8) return false;
    if (st) st->cal8_active = df2_cal8_env_cached() ? 1u : 0u;
    return cudaMemcpyToSymbolAsync(
               kDf2Cal8MultDev, cal8->mult, sizeof(cal8->mult),
               0u, cudaMemcpyHostToDevice, stream) == cudaSuccess;
}

} /* namespace qwen4 */
