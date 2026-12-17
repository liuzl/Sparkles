/*
 * On-GPU Multi-CTA Radix Top-K / Min-P / Top-P / Temperature / Gumbel-Max Sampler
 * for Qwen/Qwen4-35B-A3B on NVIDIA GB10 (sm_121a, CUDA 13.5).
 *
 * Features:
 *   - 100% on-GPU for both single-request (B=1) and batched (B=1..32) decode steps
 *     with zero 248K-logit D2H copies.
 *   - Supports heterogeneous per-row SamplingRowParams (greedy, temperature, top_k,
 *     min_p, top_p, per-request seed + step counter).
 *   - Race-free 2-stage (multi-CTA accumulate -> dedicated 1-CTA reduce) architecture
 *     with zero inter-CTA lock-free polling or barrier hazards.
 *   - Centers logits by finite row max before temperature scaling so tiny positive
 *     temperatures never overflow to +inf, and defines deterministic fallback for
 *     non-finite rows and tiny positive top_p values.
 *   - Deterministic slot-independent Gumbel-Max noise (splitmix64 + 24-bit far-tail
 *     uniform) so a request with a given (seed, counter) samples identically
 *     regardless of which batch slot it occupies.
 *   - Zero local-memory spills, zero compiler warnings.
 */
#include "qwen4_common.cuh"

#include <math_constants.h>
#include <limits.h>

namespace qwen4 {
namespace {

static constexpr uint32_t SAMPLER_THREADS = 256u;
static constexpr uint32_t SAMPLER_WARPS   = SAMPLER_THREADS / 32u;
static constexpr double   MASS_ONE_F64    = 1099511627776.0; /* 2^40 */
static constexpr uint32_t TOP20_MAX_K     = 20u;
static constexpr uint32_t TOP20_K1_MAX    = TOP20_MAX_K + 1u; /* K+1 <= 21 for exact K-th tie detection */

__device__ __forceinline__ uint32_t float_order_key(float x) {
    if (isnan(x)) x = -CUDART_INF_F;
    const uint32_t u = __float_as_uint(x);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ uint32_t radix_pass_mask(int shift) {
    return (shift == 24) ? 0u : ~((1u << (shift + 8)) - 1u);
}

__device__ __forceinline__ unsigned long long fixed_mass_u64(float p) {
    if (p <= 0.0f || isnan(p)) return 0ULL;
    const double scaled = (double)p * MASS_ONE_F64;
    return (scaled >= (double)(1ULL << 62)) ? (1ULL << 62) : (unsigned long long)scaled;
}

__device__ __forceinline__ uint64_t dev_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Slot-independent 64-bit Gumbel draw preserving 24 bits down to 2^-64 */
__device__ __forceinline__ float dev_gumbel_noise(uint64_t seed, uint64_t counter, uint32_t token_idx) {
    const uint64_t k0 = dev_splitmix64(seed ^ (counter * 0xD1B54A32D192ED03ULL));
    const uint64_t k  = dev_splitmix64(k0 ^ (uint64_t)token_idx);
    const int z = min(__clzll((long long)k), 40);
    const float m = (float)((uint32_t)(k >> (40 - z))) + (z == 40 ? 0.5f : 0.0f);
    const float v = m * __int_as_float((127 - 24 - z) << 23);
    const float e = (v < 0.5f) ? -log1pf(-v) : -logf(1.0f - v);
    return -logf(e);
}

/* Slot-independent 53-bit Uniform[0, 1) draw domain-separated from dev_gumbel_noise */
__device__ __forceinline__ double dev_uniform_accept_f64(uint64_t seed, uint64_t counter) {
    const uint64_t k0 = dev_splitmix64(seed ^ 0xA5A5A5A55A5A5A5AULL ^ (counter * 0x94D049BB133111EBULL));
    const uint64_t k  = dev_splitmix64(k0 ^ 0xBF58476D1CE4E5B9ULL);
    return (double)(k >> 11) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ int32_t get_row_draft_token(
    uint32_t r, const int32_t* d_vtoks, uint32_t spec_B, uint32_t spec_kd,
    uint32_t spec_row_base, const int32_t* d_explicit_drafts)
{
    if (d_explicit_drafts != nullptr) return d_explicit_drafts[r];
    const uint32_t gr = r + spec_row_base;
    if (d_vtoks != nullptr && spec_B > 0u && gr < spec_B * spec_kd) return d_vtoks[gr + spec_B];
    return -1;
}

/* Register-only per-row presence_penalty context (zero local memory, zero spills).
 * Tracks both the slot's GPU presence bitset and up to 8 earlier accepted draft tokens
 * within the current multi-token speculative verification step (vtoks[1..step_k]). */
struct PresenceCtx {
    float           pen;
    const uint32_t* pbits;
    int32_t         p0, p1, p2, p3;
    int32_t         p4, p5, p6, p7;

    __device__ __forceinline__ static PresenceCtx make(
        const SamplingRowParams& p,
        uint32_t r,
        const int32_t* __restrict__ d_vtoks,
        uint32_t spec_B,
        uint32_t spec_row_base,
        const uint32_t* __restrict__ d_presence_bits,
        uint32_t presence_words)
    {
        PresenceCtx c;
        c.p0 = c.p1 = c.p2 = c.p3 = -1;
        c.p4 = c.p5 = c.p6 = c.p7 = -1;
        if (d_presence_bits != nullptr && presence_words > 0u &&
            p.presence_slot < MAX_BATCH_SESSIONS &&
            isfinite(p.presence_penalty) && p.presence_penalty != 0.0f) {
            c.pen   = p.presence_penalty;
            c.pbits = d_presence_bits + (size_t)p.presence_slot * presence_words;
            if (d_vtoks != nullptr && spec_B > 0u) {
                const uint32_t gr     = r + spec_row_base;
                const uint32_t step_k = gr / spec_B;
                const uint32_t lane_i = gr - step_k * spec_B;
                if (step_k > 0u) c.p0 = d_vtoks[1u * spec_B + lane_i];
                if (step_k > 1u) c.p1 = d_vtoks[2u * spec_B + lane_i];
                if (step_k > 2u) c.p2 = d_vtoks[3u * spec_B + lane_i];
                if (step_k > 3u) c.p3 = d_vtoks[4u * spec_B + lane_i];
                if (step_k > 4u) c.p4 = d_vtoks[5u * spec_B + lane_i];
                if (step_k > 5u) c.p5 = d_vtoks[6u * spec_B + lane_i];
                if (step_k > 6u) c.p6 = d_vtoks[7u * spec_B + lane_i];
                if (step_k > 7u) c.p7 = d_vtoks[8u * spec_B + lane_i];
            }
        } else {
            c.pen   = 0.0f;
            c.pbits = nullptr;
        }
        return c;
    }

    __device__ __forceinline__ bool in_prefix(int32_t iv) const {
        if (p0 < 0) return false;
        return (iv == p0) || (iv == p1) || (iv == p2) || (iv == p3) ||
               (iv == p4) || (iv == p5) || (iv == p6) || (iv == p7);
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

__host__ __device__ __forceinline__ bool is_row_greedy_hd(const SamplingRowParams& p) {
    return !(p.temperature > 0.0f) || !isfinite(p.temperature) || (p.top_k == 1u);
}

__host__ __device__ __forceinline__ bool is_row_top20_hd(const SamplingRowParams& p, uint32_t vocab) {
    return !is_row_greedy_hd(p) && (p.top_k >= 2u) && (p.top_k <= TOP20_MAX_K) && (p.top_k < vocab);
}

__host__ __device__ __forceinline__ bool is_row_fast_eligible_hd(const SamplingRowParams& p, uint32_t vocab) {
    return is_row_greedy_hd(p) || is_row_top20_hd(p, vocab);
}

__device__ __forceinline__ bool is_row_greedy(const SamplingRowParams& p) {
    return is_row_greedy_hd(p);
}

__device__ __forceinline__ bool is_row_topk(const SamplingRowParams& p, uint32_t vocab) {
    return !is_row_greedy(p) && (p.top_k > 1u) && (p.top_k < vocab);
}

__device__ __forceinline__ bool is_row_minp(const SamplingRowParams& p) {
    return !is_row_greedy(p) && isfinite(p.min_p) && (p.min_p > 0.0f) && (p.min_p < 1.0f);
}

__device__ __forceinline__ bool is_row_topp(const SamplingRowParams& p) {
    return !is_row_greedy(p) && isfinite(p.top_p) && (p.top_p > 0.0f) && (p.top_p < 1.0f);
}

/* Centered temperature-scaled logit: finite x <= xmax => z <= 0.0f (never overflows to +inf!) */
__device__ __forceinline__ float centered_scaled_logit(float x, float xmax, float temp) {
    const float diff = x - xmax; /* <= 0.0f for all finite x <= xmax */
    if (diff == 0.0f) return 0.0f;
    return diff / temp; /* IEEE-754 division handles tiny positive temp cleanly (-> -inf) */
}

__device__ __forceinline__ bool better_pair(float v, int32_t idx, float bv, int32_t bi) {
    return (v > bv) || (v == bv && idx < bi);
}

__device__ __forceinline__ void update_best_pair(float v, int32_t idx, float& bv, int32_t& bi) {
    if (better_pair(v, idx, bv, bi)) {
        bv = v;
        bi = idx;
    }
}

__device__ __forceinline__ void warp_argmax_pair(float& v, int32_t& idx) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, v, o);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, idx, o);
        update_best_pair(ov, oi, v, idx);
    }
}

struct SamplerReduce {
    float   f[SAMPLER_WARPS];
    int32_t i[SAMPLER_WARPS];
};

struct SamplerReduceF64 {
    double   d[SAMPLER_WARPS];
    uint32_t u[SAMPLER_WARPS];
};

__device__ __forceinline__ double warp_sum_f64(double v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, SamplerReduce& red) {
    v = warp_sum(v);
    __syncthreads();
    if ((threadIdx.x & 31u) == 0u) red.f[threadIdx.x >> 5] = v;
    __syncthreads();
    float out = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < SAMPLER_WARPS; ++w) out += red.f[w];
    return out;
}

__device__ __forceinline__ void block_reduce_sum_f64_and_or(
    double v, uint32_t flag, SamplerReduceF64& red, double& out_sum, uint32_t& out_or)
{
    v = warp_sum_f64(v);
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
    for (uint32_t w = 0u; w < SAMPLER_WARPS; ++w) {
        s += red.d[w];
        o |= red.u[w];
    }
    out_sum = s;
    out_or  = o;
}

template <typename T>
__device__ __forceinline__ void radix_run_add(uint32_t bin, T delta, T* h, uint32_t& run_bin, T& run) {
    if (bin != run_bin) {
        if (run != T{0}) atomicAdd(&h[run_bin], run);
        run_bin = bin;
        run = T{0};
    }
    run += delta;
}

template <typename Fn>
__device__ __forceinline__ void for_each_vocab_part(
    const float* __restrict__ row, uint32_t vocab, uint32_t parts, uint32_t part_id,
    const PresenceCtx& pctx, Fn&& fn)
{
    if (pctx.pen == 0.0f) {
        if ((((uintptr_t)row) & 15u) == 0u) {
            const float4* row4 = (const float4*)row;
            const uint32_t v4 = vocab >> 2;
            const uint32_t chunk4 = (v4 + parts - 1u) / parts;
            const uint32_t q0 = part_id * chunk4;
            const uint32_t q1 = min(v4, q0 + chunk4);
            for (uint32_t q = q0 + threadIdx.x; q < q1; q += SAMPLER_THREADS) {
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
            for (uint32_t v = v0 + threadIdx.x; v < v1; v += SAMPLER_THREADS) {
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
            for (uint32_t q = q0 + threadIdx.x; q < q1; q += SAMPLER_THREADS) {
                const float4 f = row4[q];
                const uint32_t base = q << 2;
                /* base is a multiple of 4 => base+0..3 always fall in one 32-bit bitset word */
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
            for (uint32_t v = v0 + threadIdx.x; v < v1; v += SAMPLER_THREADS) {
                fn(pctx.apply_scalar(row[v], v), v);
            }
        }
    }
}

static __global__ void __launch_bounds__(256) presence_set_tokens_kernel(
    uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab_size,
    const PresenceTokenUpdate* __restrict__ d_updates,
    uint32_t n_updates)
{
    for (uint32_t i = threadIdx.x; i < n_updates; i += blockDim.x) {
        const PresenceTokenUpdate u = d_updates[i];
        if (u.slot < MAX_BATCH_SESSIONS && u.token >= 0 && (uint32_t)u.token < vocab_size) {
            const uint32_t tok = (uint32_t)u.token;
            atomicOr(&d_presence_bits[(size_t)u.slot * presence_words + (tok >> 5)], 1u << (tok & 31u));
        }
    }
}

/* 0. Per-row state init (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_sampler_init_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab,
    bool skip_fast_rows,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const SamplingRowParams p = params[r];
    if (skip_fast_rows && is_row_fast_eligible_hd(p, vocab)) {
        if (tid == 0u) st->has_finite[r] = 0;
        return;
    }
    st->hist[r][tid] = 0u;
    st->mass[r][tid] = 0ULL;
    if (tid == 0u) {
        st->prefix[r]         = 0u;
        st->remaining[r]      = is_row_topk(p, vocab) ? (int32_t)p.top_k : 0;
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

/* 1a. Multi-CTA finite row-max & argmax (also solves greedy rows in 1 pass!) */
static __global__ void __launch_bounds__(256) radix_max_part_kernel(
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
    if (skip_fast_rows && is_row_fast_eligible_hd(p, vocab)) return;
    __shared__ SamplerReduce red;
    const float* row = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);

    float bv = -CUDART_INF_F;
    int32_t bi = INT_MAX;
    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
        if (isfinite(x)) {
            update_best_pair(x, (int32_t)v, bv, bi);
        }
    });

    warp_argmax_pair(bv, bi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = bv;
        red.i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < SAMPLER_WARPS; ++w) {
            update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        st->part_bv[r][b] = cbv;
        st->part_bi[r][b] = cbi;
    }
}

/* 1b. 1-CTA reduce for row-max & argmax (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_max_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab,
    uint32_t parts,
    bool skip_fast_rows,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (skip_fast_rows && is_row_fast_eligible_hd(p, vocab)) return;
    __shared__ SamplerReduce red;

    float fv = (threadIdx.x < parts) ? st->part_bv[r][threadIdx.x] : -CUDART_INF_F;
    int32_t fi = (threadIdx.x < parts) ? st->part_bi[r][threadIdx.x] : INT_MAX;
    warp_argmax_pair(fv, fi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = fv;
        red.i[threadIdx.x >> 5] = fi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < SAMPLER_WARPS; ++w) {
            update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        const bool finite = (cbi != INT_MAX);
        st->has_finite[r] = finite ? 1 : 0;
        st->xmax[r]       = finite ? cbv : -CUDART_INF_F;
        st->argmax[r]     = finite ? cbi : 0;
        if (!finite) {
            /* Non-finite row: deterministic fallback to token 0 */
            st->nocut[r] = 1;
            out_tokens[r] = 0;
        } else {
            if (is_row_minp(p)) {
                /* Centered zmax == 0.0f, so min-p logit threshold is simply logf(min_p) <= 0.0f */
                const uint32_t z0_k = float_order_key(0.0f);
                const uint32_t mp_k = min(float_order_key(logf(p.min_p)), z0_k);
                st->thr_z[r] = mp_k;
            }
            if (is_row_greedy(p)) {
                out_tokens[r] = cbi;
            }
        }
    }
}

/* 2a. Multi-CTA 8-bit radix Top-K histogram on raw finite logits (4 passes: shift = 24, 16, 8, 0) */
static __global__ void __launch_bounds__(256) radix_topk_hist_kernel(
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
    if (!is_row_topk(p, vocab) || st->remaining[r] <= 0) return;

    __shared__ uint32_t h[256];
    h[threadIdx.x] = 0u;
    __syncthreads();

    const float* row = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const uint32_t prefix = st->prefix[r];
    const uint32_t mask   = radix_pass_mask(shift);
    uint32_t run_bin = 256u;
    uint32_t run = 0u;

    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        const uint32_t key = float_order_key(x);
        if ((key & mask) == prefix) {
            radix_run_add((key >> shift) & 255u, 1u, h, run_bin, run);
        }
    });
    if (run != 0u) atomicAdd(&h[run_bin], run);
    __syncthreads();

    if (h[threadIdx.x] != 0u) atomicAdd(&st->hist[r][threadIdx.x], h[threadIdx.x]);
}

/* 2b. Dedicated 1-CTA Top-K bin selection & histogram clear (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_topk_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t vocab, int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!is_row_topk(p, vocab) || st->remaining[r] <= 0) return;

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
            if (c >= rem) {
                found = true;
                break;
            }
            rem -= c;
        }
        if (!found) {
            /* Fewer than top_k finite tokens exist: keep all finite tokens */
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

/* 3a. Multi-CTA softmax denominator over finite tokens passing Top-K & Min-P (for Top-P rows) */
static __global__ void __launch_bounds__(256) radix_sum_part_kernel(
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
    if (!is_row_topp(p)) return;

    __shared__ SamplerReduce red;
    const float* row     = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax    = st->xmax[r];
    const float  temp    = p.temperature;
    const uint32_t kth   = st->kth[r];
    const uint32_t thr_z = st->thr_z[r];

    float s = 0.0f;
    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        if (float_order_key(x) < kth) return;
        const float z = centered_scaled_logit(x, xmax, temp);
        if (z >= -32.0f && float_order_key(z) >= thr_z) {
            s += expf(z);
        }
    });
    const float bs = block_reduce_sum(s, red);
    if (threadIdx.x == 0u) st->part_s[r][b] = bs;
}

/* 3b. Dedicated 1-CTA softmax sum reduction (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_sum_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!is_row_topp(p)) return;

    __shared__ SamplerReduce red;
    const float sk = (threadIdx.x < parts) ? st->part_s[r][threadIdx.x] : 0.0f;
    const float sum = block_reduce_sum(sk, red);
    if (threadIdx.x == 0u) {
        st->sum[r]    = fmaxf(sum, 1e-30f);
        st->prefix[r] = 0u;
        st->above[r]  = 0ULL;
        st->nocut[r]  = 0;
    }
}

/* 4a. Multi-CTA 8-bit radix Top-P cumulative probability mass histogram (shift = 24, 16, 8, 0) */
static __global__ void __launch_bounds__(256) radix_topp_hist_kernel(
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
    if (!is_row_topp(p) || st->nocut[r] != 0) return;

    __shared__ unsigned long long h[256];
    h[threadIdx.x] = 0ULL;
    __syncthreads();

    const float* row      = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax     = st->xmax[r];
    const float  temp     = p.temperature;
    const uint32_t prefix = st->prefix[r];
    const uint32_t mask   = radix_pass_mask(shift);
    const uint32_t kth    = st->kth[r];
    const uint32_t thr_z  = st->thr_z[r];
    const float  inv_sum  = 1.0f / st->sum[r];
    uint32_t run_bin = 256u;
    unsigned long long run = 0ULL;

    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t) {
        if (!isfinite(x)) return;
        if (float_order_key(x) < kth) return;
        const float z = centered_scaled_logit(x, xmax, temp);
        /* inv_sum <= 1.0f since xmax contributes expf(0)=1, so z < -30 => expf(z)*inv_sum*2^40 < 0.103 => q == 0ULL */
        if (z < -30.0f) return;
        const uint32_t key = float_order_key(z);
        if (key < thr_z || (key & mask) != prefix) return;
        const unsigned long long q = fixed_mass_u64(expf(z) * inv_sum);
        if (q != 0ULL) {
            radix_run_add((key >> shift) & 255u, q, h, run_bin, run);
        }
    });
    if (run != 0ULL) atomicAdd(&h[run_bin], run);
    __syncthreads();

    if (h[threadIdx.x] != 0ULL) atomicAdd(&st->mass[r][threadIdx.x], h[threadIdx.x]);
}

/* 4b. Dedicated 1-CTA Top-P bin selection & mass-histogram clear (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_topp_reduce_kernel(
    const SamplingRowParams* __restrict__ params,
    int shift,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (!is_row_topp(p) || st->nocut[r] != 0) return;

    __shared__ unsigned long long h[256];
    h[threadIdx.x] = st->mass[r][threadIdx.x];
    st->mass[r][threadIdx.x] = 0ULL;
    __syncthreads();

    if (threadIdx.x == 0u) {
        /* Guarantee strictly nonzero fixed-point target for any positive top_p */
        const unsigned long long raw_lim = (unsigned long long)ceil((double)p.top_p * MASS_ONE_F64);
        const unsigned long long limit   = (raw_lim == 0ULL) ? 1ULL : raw_lim;
        unsigned long long above = st->above[r];
        int d = 255;
        bool hit = false;
        for (; d >= 0; --d) {
            if (above + h[d] >= limit) {
                hit = true;
                break;
            }
            above += h[d];
        }
        st->above[r] = above;
        if (!hit) {
            st->nocut[r] = 1;
        } else {
            const uint32_t np = st->prefix[r] | ((uint32_t)d << shift);
            st->prefix[r] = np;
            if (shift == 0) {
                /* Never exclude xmax (z == 0) even under rounding */
                const uint32_t z0_k = float_order_key(0.0f);
                const uint32_t clamped = min(np, z0_k);
                st->thr_z[r] = max(st->thr_z[r], clamped);
            }
        }
    }
}

/* 4.5a. Multi-CTA exact filtered denominator & non-draft support probe for speculative rejection sampling */
static __global__ void __launch_bounds__(256) radix_spec_accept_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (is_row_greedy(p)) return;

    const int32_t dtok = get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts);
    if (dtok < 0) return;

    __shared__ SamplerReduceF64 red;
    const float* row     = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax    = st->xmax[r];
    const float  temp    = p.temperature;
    const uint32_t kth   = st->kth[r];
    const uint32_t thr_z = st->thr_z[r];

    double local_sum = 0.0;
    uint32_t local_other = 0u;
    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
        if (!isfinite(x)) return;
        if (float_order_key(x) < kth) return;
        const float z = centered_scaled_logit(x, xmax, temp);
        if (float_order_key(z) >= thr_z) {
            if ((int32_t)v != dtok) local_other = 1u;
            if (z >= -40.0f) local_sum += exp((double)z);
        }
    });

    double bs = 0.0;
    uint32_t bo = 0u;
    block_reduce_sum_f64_and_or(local_sum, local_other, red, bs, bo);
    if (threadIdx.x == 0u) {
        st->part_fsum[r][b]  = bs;
        st->part_other[r][b] = bo;
    }
}

/* 4.5b. Dedicated 1-CTA exact rejection decision u < p(draft_tok) (Grid = B_rows, Block = 256) */
static __global__ void __launch_bounds__(256) radix_spec_accept_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0) return;
    const SamplingRowParams p = params[r];
    if (is_row_greedy(p)) return;

    const int32_t dtok = get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts);
    if (dtok < 0) return;

    __shared__ SamplerReduceF64 red;
    const double   sk = (threadIdx.x < parts) ? st->part_fsum[r][threadIdx.x]  : 0.0;
    const uint32_t ok = (threadIdx.x < parts) ? st->part_other[r][threadIdx.x] : 0u;
    double z_filt = 0.0;
    uint32_t has_other = 0u;
    block_reduce_sum_f64_and_or(sk, ok, red, z_filt, has_other);

    if (threadIdx.x == 0u) {
        bool draft_in_supp = false;
        double exp_draft = 0.0;
        if ((uint32_t)dtok < vocab) {
            const PresenceCtx pctx = PresenceCtx::make(
                p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
            const float xd = pctx.apply_scalar(logits[(uint64_t)r * vocab + (uint32_t)dtok], (uint32_t)dtok);
            if (isfinite(xd) && float_order_key(xd) >= st->kth[r]) {
                const float zd = centered_scaled_logit(xd, st->xmax[r], p.temperature);
                if (float_order_key(zd) >= st->thr_z[r]) {
                    draft_in_supp = true;
                    exp_draft = exp((double)zd);
                }
            }
        }
        bool accept = false;
        if (draft_in_supp) {
            if (has_other == 0u) {
                accept = true;
            } else if (z_filt > 0.0) {
                const double p_draft = exp_draft / z_filt;
                const double u = dev_uniform_accept_f64(p.seed, p.counter);
                accept = (u < p_draft);
            }
        }
        st->draft_accepted[r] = accept ? 1 : 0;
        if (accept) {
            out_tokens[r] = dtok;
        }
    }
}

/* 5a. Multi-CTA Gumbel-Max selection for stochastic finite rows (residual excludes rejected draft token!) */
static __global__ void __launch_bounds__(256) radix_select_part_kernel(
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.y;
    const uint32_t b = blockIdx.x;
    if (st->has_finite[r] == 0 || st->draft_accepted[r] != 0) return;
    const SamplingRowParams p = params[r];
    if (is_row_greedy(p)) return;

    __shared__ SamplerReduce red;
    const float* row      = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    const float  xmax     = st->xmax[r];
    const float  temp     = p.temperature;
    const uint32_t kth    = st->kth[r];
    const uint32_t thr_z  = st->thr_z[r];
    const uint64_t seed   = p.seed;
    const uint64_t ctr    = p.counter;
    const int32_t excl    = get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts);

    float bv = -CUDART_INF_F;
    int32_t bi = INT_MAX;
    for_each_vocab_part(row, vocab, parts, b, pctx, [&](float x, uint32_t v) {
        if ((int32_t)v == excl) return;
        if (!isfinite(x)) return;
        if (float_order_key(x) < kth) return;
        const float z = centered_scaled_logit(x, xmax, temp);
        if (float_order_key(z) >= thr_z) {
            const float score = __fadd_rn(z, dev_gumbel_noise(seed, ctr, v));
            update_best_pair(score, (int32_t)v, bv, bi);
        }
    });

    warp_argmax_pair(bv, bi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = bv;
        red.i[threadIdx.x >> 5] = bi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < SAMPLER_WARPS; ++w) {
            update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        st->part_bv[r][b] = cbv;
        st->part_bi[r][b] = cbi;
    }
}

/* 5b. Dedicated 1-CTA Gumbel-Max final reduction (Grid = B, Block = 256) */
static __global__ void __launch_bounds__(256) radix_select_reduce_kernel(
    int32_t* __restrict__ out_tokens,
    const SamplingRowParams* __restrict__ params,
    uint32_t parts,
    RadixSamplerState* __restrict__ st)
{
    const uint32_t r = blockIdx.x;
    if (st->has_finite[r] == 0 || st->draft_accepted[r] != 0) return;
    const SamplingRowParams p = params[r];
    if (is_row_greedy(p)) return;

    __shared__ SamplerReduce red;
    float fv = (threadIdx.x < parts) ? st->part_bv[r][threadIdx.x] : -CUDART_INF_F;
    int32_t fi = (threadIdx.x < parts) ? st->part_bi[r][threadIdx.x] : INT_MAX;
    warp_argmax_pair(fv, fi);
    if ((threadIdx.x & 31u) == 0u) {
        red.f[threadIdx.x >> 5] = fv;
        red.i[threadIdx.x >> 5] = fi;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float cbv = red.f[0];
        int32_t cbi = red.i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < SAMPLER_WARPS; ++w) {
            update_best_pair(red.f[w], red.i[w], cbv, cbi);
        }
        out_tokens[r] = (cbi == INT_MAX) ? st->argmax[r] : cbi;
    }
}

/* ============================================================================
 * 100% Lossless 1-Pass Threshold-Bounded Top-20 Sampler (top_k in [2..20])
 *   - Maintains exact sorted Top-(K+1) (K+1 <= 21) per warp in 2 scalar registers
 *     using branchless __shfl_up_sync insertion.
 *   - Strict threshold pruning (x > tau_v where tau_v = top[K].val) skips >99.5%
 *     of 248K vocab elements in 1 float4 max + 1 ballot, immune to all-tie logits,
 *     and proves mathematically that no token >= kth_val is missed when
 *     top[K-1].val > top[K].val.
 *   - Exact K-th tie detection (top[K-1].val == top[K].val) triggers an inline
 *     exact tie-group scan only in the rare tie-at-K edge case.
 *   - M >= 16 rows: single 1-CTA-per-row kernel (1 DRAM read, 1 launch).
 *   - M < 16 rows:  2-stage split-V (filling 48 SMs, 1 DRAM read) + PDL stage-2 merge.
 * ============================================================================ */

__device__ __forceinline__ unsigned long long pdl_load_dep_u64(const unsigned long long* ptr) {
    unsigned long long v;
    asm volatile("ld.global.u64 %0, [%1];" : "=l"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ unsigned long long pack_val_id(float v, int32_t id) {
    return ((unsigned long long)__float_as_uint(v)) |
           (((unsigned long long)(uint32_t)id) << 32);
}

__device__ __forceinline__ void unpack_val_id(unsigned long long pk, float& v, int32_t& id) {
    v  = __uint_as_float((uint32_t)(pk & 0xFFFFFFFFULL));
    id = (int32_t)(uint32_t)(pk >> 32);
}

__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, o);
    }
    return v;
}

/* Branchless __shfl_up_sync insert of a uniform candidate (cv, cid) already known to satisfy cv > tau_v */
__device__ __forceinline__ void warp_top21_insert_known(
    float& my_v, int32_t& my_id, float& tau_v, uint32_t lane, uint32_t k1,
    float cv, int32_t cid)
{
    const bool beat = better_pair(cv, cid, my_v, my_id);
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

/* Drain all lanes in the warp holding a finite candidate x > tau_v into the warp's sorted Top-k1 */
__device__ __forceinline__ void warp_try_insert_lanes(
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
            warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
        }
    }
}

struct Top20Smem {
    float    warp_v[SAMPLER_WARPS * TOP20_K1_MAX];
    int32_t  warp_id[SAMPLER_WARPS * TOP20_K1_MAX];
    float    top_z[TOP20_K1_MAX];
    uint32_t tie_cnt_w[SAMPLER_WARPS];
    uint32_t tie_flags_w[SAMPLER_WARPS];
    SamplerReduce red;
    uint32_t n_found;
    uint32_t strict_n;
    uint32_t need_tie_scan;
    uint32_t thr_z;
    float    xmax;
    int32_t  argmax;
    float    kth_val;
    float    z_tie;
};

/* Warp-uniform 1-pass threshold-bounded Top-(K+1) scanner over vocab partition (parts, part_id) */
__device__ __forceinline__ void scan_vocab_part_top21(
    const float* __restrict__ row, uint32_t vocab, uint32_t parts, uint32_t part_id,
    const PresenceCtx& pctx, uint32_t k1,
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
        const uint32_t full_iters = nq / SAMPLER_THREADS;

        if (pctx.pen == 0.0f) {
            uint32_t q = q0 + threadIdx.x;
            for (uint32_t it = 0u; it < full_iters; ++it, q += SAMPLER_THREADS) {
                const float4 f = row4[q];
                const float mx = fmaxf(fmaxf(f.x, f.y), fmaxf(f.z, f.w));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    const uint32_t base = q << 2;
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.x, (int32_t)(base + 0u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.y, (int32_t)(base + 1u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.z, (int32_t)(base + 2u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, f.w, (int32_t)(base + 3u));
                }
            }
            if (full_iters * SAMPLER_THREADS < nq) {
                float x0 = -CUDART_INF_F, x1 = -CUDART_INF_F, x2 = -CUDART_INF_F, x3 = -CUDART_INF_F;
                if (q < q1) {
                    const float4 f = row4[q];
                    x0 = f.x; x1 = f.y; x2 = f.z; x3 = f.w;
                }
                const float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    const uint32_t base = q << 2;
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (part_id == parts - 1u && (v4 << 2) < vocab) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                const float xt = (tv < vocab) ? row[tv] : -CUDART_INF_F;
                if (__any_sync(0xFFFFFFFFu, xt > tau_v)) {
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xt, (int32_t)tv);
                }
            }
        } else {
            uint32_t q = q0 + threadIdx.x;
            for (uint32_t it = 0u; it < full_iters; ++it, q += SAMPLER_THREADS) {
                const float4 f = row4[q];
                const uint32_t base = q << 2;
                const uint32_t word = pctx.pbits[base >> 5];
                const float x0 = pctx.apply_with_word(f.x, base + 0u, word);
                const float x1 = pctx.apply_with_word(f.y, base + 1u, word);
                const float x2 = pctx.apply_with_word(f.z, base + 2u, word);
                const float x3 = pctx.apply_with_word(f.w, base + 3u, word);
                const float mx = fmaxf(fmaxf(x0, x1), fmaxf(x2, x3));
                if (__any_sync(0xFFFFFFFFu, mx > tau_v)) {
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (full_iters * SAMPLER_THREADS < nq) {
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
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x0, (int32_t)(base + 0u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x1, (int32_t)(base + 1u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x2, (int32_t)(base + 2u));
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, x3, (int32_t)(base + 3u));
                }
            }
            if (part_id == parts - 1u && (v4 << 2) < vocab) {
                const uint32_t tv = (v4 << 2) + threadIdx.x;
                const float xt = (tv < vocab) ? pctx.apply_scalar(row[tv], tv) : -CUDART_INF_F;
                if (__any_sync(0xFFFFFFFFu, xt > tau_v)) {
                    warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xt, (int32_t)tv);
                }
            }
        }
    } else {
        const uint32_t chunk = (vocab + parts - 1u) / parts;
        const uint32_t v0 = part_id * chunk;
        const uint32_t v1 = min(vocab, v0 + chunk);
        const uint32_t nv = (v1 > v0) ? (v1 - v0) : 0u;
        const uint32_t iters = (nv + SAMPLER_THREADS - 1u) / SAMPLER_THREADS;
        uint32_t v = v0 + threadIdx.x;
        for (uint32_t it = 0u; it < iters; ++it, v += SAMPLER_THREADS) {
            float xv = -CUDART_INF_F;
            if (v < v1) {
                xv = (pctx.pen == 0.0f) ? row[v] : pctx.apply_scalar(row[v], v);
            }
            if (__any_sync(0xFFFFFFFFu, xv > tau_v)) {
                warp_try_insert_lanes(my_v, my_id, tau_v, lane, k1, xv, (int32_t)v);
            }
        }
    }
}

/* Merge 8 warps' sorted Top-k1 arrays into Warp 0's (my_v, my_id) */
__device__ __forceinline__ void block_merge_top21(
    Top20Smem& sm, uint32_t k1, float& my_v, int32_t& my_id, float& tau_v)
{
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    if (lane < k1) {
        sm.warp_v[w * TOP20_K1_MAX + lane]  = my_v;
        sm.warp_id[w * TOP20_K1_MAX + lane] = my_id;
    }
    __syncthreads();

    if (w == 0u) {
        #pragma unroll
        for (uint32_t ow = 1u; ow < SAMPLER_WARPS; ++ow) {
            const uint32_t base = ow * TOP20_K1_MAX;
            for (uint32_t j = 0u; j < k1; ++j) {
                const float cv = sm.warp_v[base + j];
                if (!(cv > tau_v)) break; /* ow's list is sorted descending */
                const int32_t cid = sm.warp_id[base + j];
                warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
            }
        }
    }
}

/* Finalize a Top-20 row from Warp 0's exact sorted Top-(K+1).
 * All 256 threads must enter together. Handles exact min_p, top_p (2^40 fixed-point bin-grouped),
 * exact Leviathan speculative accept/reject, exact Gumbel-Max, and rare tie-at-K rescan. */
__device__ __forceinline__ void top20_finalize_row(
    int32_t* __restrict__ out_tokens,
    uint32_t r,
    const float* __restrict__ row,
    const SamplingRowParams& p,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab,
    uint32_t K,
    float my_v, int32_t my_id,
    Top20Smem& sm)
{
    const uint32_t w    = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k1   = K + 1u;

    if (w == 0u) {
        if (lane < k1) {
            sm.warp_v[lane]  = my_v;
            sm.warp_id[lane] = my_id;
        }
        __syncwarp();
        const uint32_t valid_mask = __ballot_sync(0xFFFFFFFFu, (lane < k1) && (my_id != INT_MAX));
        const uint32_t n_found    = (uint32_t)__popc(valid_mask);
        if (lane == 0u) {
            sm.n_found = n_found;
            sm.need_tie_scan = 0u;
            if (n_found > 0u) {
                const float xmax = sm.warp_v[0];
                sm.xmax   = xmax;
                sm.argmax = sm.warp_id[0];
                uint32_t thr_z = 0u;
                if (is_row_minp(p)) {
                    const uint32_t z0_k = float_order_key(0.0f);
                    thr_z = min(float_order_key(logf(p.min_p)), z0_k);
                }
                sm.thr_z = thr_z;
                const bool has_kth_tie = (n_found == k1) && (sm.warp_v[K - 1u] == sm.warp_v[K]);
                if (!has_kth_tie) {
                    sm.strict_n = (n_found < K) ? n_found : K;
                    sm.kth_val  = 0.0f;
                    sm.z_tie    = -CUDART_INF_F;
                } else {
                    const float kth_val = sm.warp_v[K - 1u];
                    const float z_tie   = centered_scaled_logit(kth_val, xmax, p.temperature);
                    uint32_t m = 0u;
                    while (m < K && sm.warp_v[m] > kth_val) ++m;
                    sm.strict_n = m;
                    sm.kth_val  = kth_val;
                    sm.z_tie    = z_tie;
                    if (float_order_key(z_tie) >= thr_z) {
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

    const int32_t dtok = get_row_draft_token(r, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts);
    uint32_t tie_count     = 0u;
    uint32_t tie_has_other = 0u;
    uint32_t tie_has_draft = 0u;
    float    best_tie_s    = -CUDART_INF_F;
    int32_t  best_tie_i    = INT_MAX;

    /* Ultra-rare path: tie crossing the exact K-th boundary that also survives min_p */
    if (sm.need_tie_scan != 0u) {
        const float kth_val = sm.kth_val;
        const float z_tie   = sm.z_tie;
        const PresenceCtx pctx = PresenceCtx::make(
            p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
        uint32_t l_cnt   = 0u;
        uint32_t l_other = 0u;
        uint32_t l_draft = 0u;
        float    l_bv    = -CUDART_INF_F;
        int32_t  l_bi    = INT_MAX;
        for_each_vocab_part(row, vocab, 1u, 0u, pctx, [&](float x, uint32_t v) {
            if (x == kth_val) {
                ++l_cnt;
                if ((int32_t)v == dtok) {
                    l_draft = 1u;
                } else {
                    l_other = 1u;
                    const float score = __fadd_rn(z_tie, dev_gumbel_noise(p.seed, p.counter, v));
                    update_best_pair(score, (int32_t)v, l_bv, l_bi);
                }
            }
        });
        l_cnt = warp_sum_u32(l_cnt);
        const uint32_t wf = (__any_sync(0xFFFFFFFFu, l_other != 0u) ? 1u : 0u) |
                            (__any_sync(0xFFFFFFFFu, l_draft != 0u) ? 2u : 0u);
        warp_argmax_pair(l_bv, l_bi);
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
            for (uint32_t ow = 0u; ow < SAMPLER_WARPS; ++ow) {
                tc += sm.tie_cnt_w[ow];
                tf |= sm.tie_flags_w[ow];
                if (ow > 0u) update_best_pair(sm.red.f[ow], sm.red.i[ow], bv, bi);
            }
            tie_count     = tc;
            tie_has_other = tf & 1u;
            tie_has_draft = (tf >> 1) & 1u;
            best_tie_s    = bv;
            best_tie_i    = bi;
        }
    }

    if (w != 0u) return;

    const uint32_t strict_n = sm.strict_n;
    const float    xmax     = sm.xmax;
    const int32_t  argmax   = sm.argmax;
    const float    z_tie    = sm.z_tie;
    uint32_t       thr_z    = sm.thr_z;

    if (lane < strict_n) {
        sm.top_z[lane] = centered_scaled_logit(sm.warp_v[lane], xmax, p.temperature);
    }
    __syncwarp();

    /* Exact Top-P over (Top-K & Min-P) matching radix_sum + radix_topp 2^40 fixed-point semantics */
    if (is_row_topp(p)) {
        if (lane == 0u) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < strict_n; ++i) {
                const float zi = sm.top_z[i];
                if (zi >= -32.0f && float_order_key(zi) >= thr_z) {
                    sum += expf(zi);
                }
            }
            if (tie_count > 0u && z_tie >= -32.0f && float_order_key(z_tie) >= thr_z) {
                sum += (float)tie_count * expf(z_tie);
            }
            sum = fmaxf(sum, 1e-30f);
            const float inv_sum = 1.0f / sum;

            const unsigned long long raw_lim = (unsigned long long)ceil((double)p.top_p * MASS_ONE_F64);
            const unsigned long long limit   = (raw_lim == 0ULL) ? 1ULL : raw_lim;
            unsigned long long above = 0ULL;
            bool hit = false;
            bool tie_merged = false;
            uint32_t cut_key = 0u;
            const uint32_t kt = (tie_count > 0u) ? float_order_key(z_tie) : 0u;

            uint32_t i = 0u;
            while (i < strict_n) {
                const float zi = sm.top_z[i];
                if (zi < -30.0f) break;
                const uint32_t ki = float_order_key(zi);
                if (ki < thr_z) break;
                unsigned long long bin_mass = 0ULL;
                while (i < strict_n && float_order_key(sm.top_z[i]) == ki) {
                    bin_mass += fixed_mass_u64(expf(sm.top_z[i]) * inv_sum);
                    ++i;
                }
                if (tie_count > 0u && !tie_merged && z_tie >= -30.0f && kt == ki) {
                    bin_mass += (unsigned long long)tie_count * fixed_mass_u64(expf(z_tie) * inv_sum);
                    tie_merged = true;
                }
                if (above + bin_mass >= limit) {
                    hit = true;
                    cut_key = ki;
                    break;
                }
                above += bin_mass;
            }
            if (!hit && tie_count > 0u && !tie_merged && z_tie >= -30.0f && kt >= thr_z) {
                const unsigned long long tmass =
                    (unsigned long long)tie_count * fixed_mass_u64(expf(z_tie) * inv_sum);
                if (above + tmass >= limit) {
                    hit = true;
                    cut_key = kt;
                }
            }
            if (hit) {
                const uint32_t z0_k = float_order_key(0.0f);
                const uint32_t clamped = min(cut_key, z0_k);
                thr_z = max(thr_z, clamped);
            }
        }
        thr_z = __shfl_sync(0xFFFFFFFFu, thr_z, 0);
    }

    /* Exact Leviathan speculative rejection test u < p(dtok) over filtered support */
    if (dtok >= 0) {
        uint32_t accepted = 0u;
        if (lane == 0u) {
            double z_filt = 0.0;
            uint32_t has_other = 0u;
            bool draft_in_supp = false;
            double exp_draft = 0.0;
            for (uint32_t i = 0u; i < strict_n; ++i) {
                const float zi = sm.top_z[i];
                if (float_order_key(zi) < thr_z) break;
                if (sm.warp_id[i] != dtok) {
                    has_other = 1u;
                } else {
                    draft_in_supp = true;
                    exp_draft = exp((double)zi);
                }
                if (zi >= -40.0f) z_filt += exp((double)zi);
            }
            if (tie_count > 0u && float_order_key(z_tie) >= thr_z) {
                if (tie_has_other != 0u) has_other = 1u;
                if (tie_has_draft != 0u) {
                    draft_in_supp = true;
                    exp_draft = exp((double)z_tie);
                }
                if (z_tie >= -40.0f) z_filt += (double)tie_count * exp((double)z_tie);
            }
            if (draft_in_supp) {
                bool acc = false;
                if (has_other == 0u) {
                    acc = true;
                } else if (z_filt > 0.0) {
                    const double p_draft = exp_draft / z_filt;
                    const double u = dev_uniform_accept_f64(p.seed, p.counter);
                    acc = (u < p_draft);
                }
                if (acc) {
                    accepted = 1u;
                    out_tokens[r] = dtok;
                }
            }
        }
        accepted = __shfl_sync(0xFFFFFFFFu, accepted, 0);
        if (accepted != 0u) return;
    }

    /* 1-warp parallel Gumbel-Max over filtered support (excluding rejected draft token) */
    float   my_s = -CUDART_INF_F;
    int32_t my_i = INT_MAX;
    if (lane < strict_n) {
        const float zi = sm.top_z[lane];
        const int32_t idi = sm.warp_id[lane];
        if (idi != dtok && float_order_key(zi) >= thr_z) {
            my_s = __fadd_rn(zi, dev_gumbel_noise(p.seed, p.counter, (uint32_t)idi));
            my_i = idi;
        }
    }
    warp_argmax_pair(my_s, my_i);
    if (lane == 0u) {
        if (tie_count > 0u && float_order_key(z_tie) >= thr_z) {
            update_best_pair(best_tie_s, best_tie_i, my_s, my_i);
        }
        out_tokens[r] = (my_i == INT_MAX) ? argmax : my_i;
    }
}

/* Single-stage 1-CTA-per-row 1-pass Top-20 (+ greedy) sampler for M >= 16 (or small vocab) */
static __global__ void __launch_bounds__(256) top20_single_stage_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (!is_row_fast_eligible_hd(p, vocab)) return;

    __shared__ Top20Smem sm;
    const float* row = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);

    if (is_row_greedy(p)) {
        float bv = -CUDART_INF_F;
        int32_t bi = INT_MAX;
        for_each_vocab_part(row, vocab, 1u, 0u, pctx, [&](float x, uint32_t v) {
            if (isfinite(x)) update_best_pair(x, (int32_t)v, bv, bi);
        });
        warp_argmax_pair(bv, bi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = bv;
            sm.red.i[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < SAMPLER_WARPS; ++ow) {
                update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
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

    scan_vocab_part_top21(row, vocab, 1u, 0u, pctx, k1, my_v, my_id, tau_v);
    block_merge_top21(sm, k1, my_v, my_id, tau_v);
    top20_finalize_row(
        out_tokens, r, row, p, d_vtoks, spec_B, spec_kd, spec_row_base,
        d_explicit_drafts, d_presence_bits, presence_words, vocab, K, my_v, my_id, sm);
}

/* Split-V Stage 1 (Grid = (splits, B_rows), Block = 256) for M < 16 to saturate all 48 SMs on GB10 */
static __global__ void __launch_bounds__(256) top20_split_stage1_kernel(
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
    if (!is_row_fast_eligible_hd(p, vocab)) {
        pdl_launch_dependents();
        return;
    }

    __shared__ Top20Smem sm;
    const float* row = logits + (uint64_t)r * vocab;
    const PresenceCtx pctx = PresenceCtx::make(
        p, r, d_vtoks, spec_B, spec_row_base, d_presence_bits, presence_words);
    unsigned long long* out_slot = &st->mass[0][0] + ((size_t)r * splits + b) * TOP20_K1_MAX;

    if (is_row_greedy(p)) {
        float bv = -CUDART_INF_F;
        int32_t bi = INT_MAX;
        for_each_vocab_part(row, vocab, splits, b, pctx, [&](float x, uint32_t v) {
            if (isfinite(x)) update_best_pair(x, (int32_t)v, bv, bi);
        });
        warp_argmax_pair(bv, bi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = bv;
            sm.red.i[threadIdx.x >> 5] = bi;
        }
        __syncthreads();
        pdl_launch_dependents();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < SAMPLER_WARPS; ++ow) {
                update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
            }
            out_slot[0] = pack_val_id(cbv, cbi);
        }
        return;
    }

    const uint32_t K  = p.top_k;
    const uint32_t k1 = K + 1u;
    float   my_v  = -CUDART_INF_F;
    int32_t my_id = INT_MAX;
    float   tau_v = -CUDART_INF_F;

    scan_vocab_part_top21(row, vocab, splits, b, pctx, k1, my_v, my_id, tau_v);
    pdl_launch_dependents();
    block_merge_top21(sm, k1, my_v, my_id, tau_v);
    if ((threadIdx.x >> 5) == 0u && threadIdx.x < k1) {
        out_slot[threadIdx.x] = pack_val_id(my_v, my_id);
    }
}

/* Split-V Stage 2 (Grid = B_rows, Block = 256, PDL-dependent on Stage 1) */
static __global__ void __launch_bounds__(256) top20_split_stage2_kernel(
    int32_t* __restrict__ out_tokens,
    const float* __restrict__ logits,
    const SamplingRowParams* __restrict__ params,
    const int32_t* __restrict__ d_vtoks,
    uint32_t spec_B, uint32_t spec_kd, uint32_t spec_row_base,
    const int32_t* __restrict__ d_explicit_drafts,
    const uint32_t* __restrict__ d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab, uint32_t splits,
    RadixSamplerState* __restrict__ st,
    uint32_t zero_opaque)
{
    const uint32_t r = blockIdx.x;
    const SamplingRowParams p = params[r];
    if (!is_row_fast_eligible_hd(p, vocab)) return;

    const bool greedy = is_row_greedy(p);
    const unsigned long long* row_buf = &st->mass[0][0] + (size_t)r * splits * TOP20_K1_MAX;

    /* Fenced PDL wait: ptxas cannot hoist row_buf loads past griddepcontrol.wait */
    pdl_wait_fenced(zero_opaque);

    __shared__ Top20Smem sm;
    if (greedy) {
        float fv = -CUDART_INF_F;
        int32_t fi = INT_MAX;
        if (threadIdx.x < splits) {
            unpack_val_id(pdl_load_dep_u64(row_buf + (size_t)threadIdx.x * TOP20_K1_MAX), fv, fi);
        }
        warp_argmax_pair(fv, fi);
        if ((threadIdx.x & 31u) == 0u) {
            sm.red.f[threadIdx.x >> 5] = fv;
            sm.red.i[threadIdx.x >> 5] = fi;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float cbv = sm.red.f[0];
            int32_t cbi = sm.red.i[0];
            #pragma unroll
            for (uint32_t ow = 1u; ow < SAMPLER_WARPS; ++ow) {
                update_best_pair(sm.red.f[ow], sm.red.i[ow], cbv, cbi);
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

    for (uint32_t s = w; s < splits; s += SAMPLER_WARPS) {
        const unsigned long long* sp = row_buf + (size_t)s * TOP20_K1_MAX;
        for (uint32_t j = 0u; j < k1; ++j) {
            float cv;
            int32_t cid;
            unpack_val_id(pdl_load_dep_u64(sp + j), cv, cid);
            if (!(cv > tau_v)) break; /* Each split's Top-k1 is sorted descending */
            warp_top21_insert_known(my_v, my_id, tau_v, lane, k1, cv, cid);
        }
    }

    block_merge_top21(sm, k1, my_v, my_id, tau_v);
    const float* row = logits + (uint64_t)r * vocab;
    top20_finalize_row(
        out_tokens, r, row, p, d_vtoks, spec_B, spec_kd, spec_row_base,
        d_explicit_drafts, d_presence_bits, presence_words, vocab, K, my_v, my_id, sm);
}

} /* anonymous namespace */

void launch_presence_set_tokens(
    uint32_t* d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab_size,
    const PresenceTokenUpdate* d_updates,
    uint32_t n_updates,
    cudaStream_t stream)
{
    if (!d_presence_bits || !d_updates || presence_words == 0u || vocab_size == 0u || n_updates == 0u) return;
    const uint32_t threads = (n_updates < 256u) ? ((n_updates + 31u) & ~31u) : 256u;
    presence_set_tokens_kernel<<<1u, threads, 0, stream>>>(
        d_presence_bits, presence_words, vocab_size, d_updates, n_updates);
}

bool launch_radix_sample_spec_verify(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    const int32_t* d_vtoks,
    uint32_t spec_B,
    uint32_t spec_kd,
    RadixSamplerState* d_state,
    uint32_t B_rows, uint32_t vocab_size,
    cudaStream_t stream,
    const int32_t* d_explicit_drafts,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    uint32_t spec_row_base)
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
            if (is_row_greedy_hd(p)) {
                any_greedy = true;
            } else if (is_row_top20_hd(p, vocab_size)) {
                any_top20 = true;
            } else {
                any_stoch_radix = true;
                if (p.top_k > 1u && p.top_k < vocab_size) any_topk_radix = true;
                if (isfinite(p.top_p) && p.top_p > 0.0f && p.top_p < 1.0f) any_topp_radix = true;
            }
        }
    } else {
        /* CUDA Graph capture (device-only params): launch 1-pass Top-20 fast path first
         * (handles greedy + top_k in [2..20] in 1 DRAM pass), then radix fallback skips
         * completed rows on line 1 while handling top_k == 0 or top_k > 20 losslessly! */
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
            top20_single_stage_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                d_out_tokens, d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base,
                d_explicit_drafts, d_presence_bits, presence_words, vocab_size);
        } else {
            const dim3 fast_grid(fast_splits, B_rows);
            top20_split_stage1_kernel<<<fast_grid, SAMPLER_THREADS, 0, stream>>>(
                d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                d_presence_bits, presence_words, vocab_size, fast_splits, d_state);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
            pdl_launch(top20_split_stage2_kernel, dim3(B_rows), dim3(SAMPLER_THREADS), 0, stream, true,
                       d_out_tokens, d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base,
                       d_explicit_drafts, d_presence_bits, presence_words, vocab_size, fast_splits,
                       d_state, 0u);
#else
            top20_split_stage2_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                d_out_tokens, d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base,
                d_explicit_drafts, d_presence_bits, presence_words, vocab_size, fast_splits,
                d_state, 0u);
#endif
        }
    }

    if (run_radix) {
        const bool has_drafts = (d_explicit_drafts != nullptr) ||
                                (d_vtoks != nullptr && spec_B > 0u && spec_kd > 0u &&
                                 spec_row_base < spec_B * spec_kd);
        const uint32_t parts = (B_rows == 1u) ? 64u : ((B_rows <= 2u) ? 32u : ((B_rows <= 8u) ? 16u : 8u));
        const dim3 grid(parts, B_rows);

        radix_sampler_init_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
            d_params, vocab_size, skip_fast_rows, d_state);

        /* Stage 1: Finite row max & argmax (also writes out_tokens for greedy & non-finite rows) */
        radix_max_part_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
            d_logits, d_params, d_vtoks, spec_B, spec_row_base,
            d_presence_bits, presence_words, vocab_size, parts, skip_fast_rows, d_state);
        radix_max_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
            d_out_tokens, d_params, vocab_size, parts, skip_fast_rows, d_state);

        if (any_stoch_radix) {
            /* Stage 2: Exact Top-K threshold on raw finite logits */
            if (any_topk_radix) {
                for (int shift = 24; shift >= 0; shift -= 8) {
                    radix_topk_hist_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
                        d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                        d_presence_bits, presence_words, vocab_size, parts, shift, d_state);
                    radix_topk_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                        d_params, vocab_size, shift, d_state);
                }
            }
            /* Stage 3 & 4: Softmax sum over (Top-K & Min-P) + 4-pass 64-bit fixed-point Top-P */
            if (any_topp_radix) {
                radix_sum_part_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
                    d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
                radix_sum_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                    d_params, parts, d_state);
                for (int shift = 24; shift >= 0; shift -= 8) {
                    radix_topp_hist_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
                        d_logits, d_params, d_vtoks, spec_B, spec_row_base,
                        d_presence_bits, presence_words, vocab_size, parts, shift, d_state);
                    radix_topp_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                        d_params, shift, d_state);
                }
            }
            /* Stage 4.5: Exact Leviathan rejection test u < p(draft_tok) over exact filtered support */
            if (has_drafts) {
                radix_spec_accept_part_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
                    d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
                radix_spec_accept_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                    d_out_tokens, d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts,
                    d_presence_bits, presence_words, vocab_size, parts, d_state);
            }
            /* Stage 5: Centered Gumbel-Max selection over filtered support (or exact residual on rejection) */
            radix_select_part_kernel<<<grid, SAMPLER_THREADS, 0, stream>>>(
                d_logits, d_params, d_vtoks, spec_B, spec_kd, spec_row_base, d_explicit_drafts,
                d_presence_bits, presence_words, vocab_size, parts, d_state);
            radix_select_reduce_kernel<<<B_rows, SAMPLER_THREADS, 0, stream>>>(
                d_out_tokens, d_params, parts, d_state);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

bool launch_radix_sample_batch(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    RadixSamplerState* d_state,
    uint32_t B, uint32_t vocab_size,
    cudaStream_t stream,
    const uint32_t* d_presence_bits,
    uint32_t presence_words)
{
    return launch_radix_sample_spec_verify(
        d_out_tokens, d_logits, d_params, h_params,
        nullptr, 0u, 0u, d_state, B, vocab_size, stream, nullptr,
        d_presence_bits, presence_words, 0u);
}

} /* namespace qwen4 */
