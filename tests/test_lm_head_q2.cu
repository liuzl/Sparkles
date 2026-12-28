/*
 * Standalone synthetic GPU parity, CUDA-Graph, sanitizer, and GB10 benchmark suite
 * for Shared Exact 2-Stage Greedy Target lm_head (src/core/lm_head_q2.cuh) AND
 * Certified Exact 0-KL top_p-Only AffQ4-b64 Sampled lm_head (src/core/lm_head_pca32.cuh
 * and Qwen4 wrapper src/models/qwen4/kernels_lm_head_q2.{h,cu}).
 *
 * Build (standalone, Makefile default):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -Isrc \
 *        tests/test_lm_head_q2.cu -o build/test_lm_head_q2
 *
 * Build (Qwen4 AffQ4 wrapper mode, linked against kernels_lm_head_q2.o):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a -Isrc -Isrc/models/qwen4 \
 *        -DTEST_QWEN4_AFFQ4_WRAPPER -c tests/test_lm_head_q2.cu -o build/test_lm_head_q2_w.o
 *   nvcc -gencode arch=compute_121a,code=sm_121a build/test_lm_head_q2_w.o \
 *        build/qwen4/kernels_lm_head_q2.o -o build/test_lm_head_q2_wrapper
 *
 * Modes:
 *   (default)           : Full Q2 greedy + AffQ4 top_p-only parity, fallback, CUDA Graph & GB10 bench
 *   --sanitizer         : Fast < 150 MiB parity + CUDA Graph + edge-cases for compute-sanitizer
 *   --parity-only       : Full real-shape parity + CUDA Graph + edge-cases (no benchmark)
 *   --bench-only        : GB10 L2-cold benchmark tables (Q2 greedy + AffQ4 top_p-only)
 *   --affq4-only        : Only AffQ4 top_p-only certification + GB10 benchmark
 *   --affq4-parity-only : Only AffQ4 top_p-only certification
 *   --affq4-bench-only  : Only AffQ4 top_p-only GB10 benchmark
 */

#ifdef TEST_QWEN4_AFFQ4_WRAPPER
#include "core/sm121_primitives.cuh"
#include "models/qwen4/kernels_lm_head_q2.h"
#else
#include "core/lm_head_q2.cuh"
#include "core/lm_head_pca32.cuh"
#endif

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
#include <algorithm>
#include <utility>

using namespace sparkles::sm121;
#ifndef TEST_QWEN4_AFFQ4_WRAPPER
using namespace sparkles::sm121::lm_head_q2;
namespace affq4 = sparkles::sm121::lm_head_exact_stoch;
#endif

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t _e = (call);                                                      \
    if (_e != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",                       \
                     __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e);        \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

#define TEST_ASSERT(cond, ...) do {                                               \
    if (!(cond)) {                                                                \
        std::fprintf(stderr, "ASSERT FAILED %s:%d: ", __FILE__, __LINE__);        \
        std::fprintf(stderr, __VA_ARGS__);                                        \
        std::fprintf(stderr, "\n");                                               \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

/* ============================================================================
 * 1. Fast Deterministic On-GPU Synthetic Data Generators
 * ============================================================================ */

__device__ __forceinline__ uint32_t hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/* Approximate standard normal via sum of 4 uniform hashes in [-1, 1] (zero CALL.REL). */
__device__ __forceinline__ float rand_norm(uint32_t seed, uint64_t idx) {
    uint32_t h0 = hash_u32(seed ^ (uint32_t)idx ^ ((uint32_t)(idx >> 32) * 0x9e3779b9u));
    uint32_t h1 = hash_u32(h0 + 0x9e3779b9u);
    float u0 = ((int32_t)(h0 & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    float u1 = ((int32_t)(h0 >> 16)     - 32768) * (1.0f / 32768.0f);
    float u2 = ((int32_t)(h1 & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    float u3 = ((int32_t)(h1 >> 16)     - 32768) * (1.0f / 32768.0f);
    return (u0 + u1 + u2 + u3) * 0.8660254f; /* std ~= 1.0 */
}

__global__ void k_fill_bf16_weights(
    __nv_bfloat16* __restrict__ w,
    uint32_t V, uint32_t H, float std_dev, uint32_t seed)
{
    const uint64_t total = (uint64_t)V * H;
    const uint64_t step  = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += step) {
        w[idx] = __float2bfloat16_rn(rand_norm(seed, idx) * std_dev);
    }
}

#ifndef TEST_QWEN4_AFFQ4_WRAPPER
__global__ void k_fill_mxfp8_weights(
    uint8_t* __restrict__ w_data,
    uint8_t* __restrict__ w_scales,
    uint32_t V, uint32_t H, float std_dev, uint32_t seed)
{
    const uint32_t n_blocks = H >> 5;
    const uint64_t total_blks = (uint64_t)V * n_blocks;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t b_start = (uint64_t)blockIdx.x * (blockDim.x >> 5) + warp;
    const uint64_t b_step  = (uint64_t)gridDim.x * (blockDim.x >> 5);

    for (uint64_t b = b_start; b < total_blks; b += b_step) {
        const uint64_t elem = (b << 5) + lane;
        const float val = rand_norm(seed, elem) * std_dev;
        const float amax = warp_max(fabsf(val));
        /* Pick UE8M0 power-of-2 block scale so |val / sc| <= 256 (well inside E4M3 [-448, 448]). */
        float sc_f = fmaxf(amax * (1.0f / 256.0f), 1.0f / 65536.0f);
        int exp_i = 0;
        frexpf(sc_f, &exp_i); /* sc_f = m * 2^exp_i, m in [0.5, 1) -> 2^exp_i >= sc_f */
        int e_u8 = exp_i + 127;
        if (e_u8 < 1) e_u8 = 1;
        if (e_u8 > 254) e_u8 = 254;
        const uint8_t sc_byte = (uint8_t)e_u8;
        const float sc = detail::ue8m0_to_f32(sc_byte);
        const float qv = (sc > 0.0f) ? (val / sc) : 0.0f;
        w_data[elem] = dev_float_to_e4m3_rn(qv);
        if (lane == 0u) w_scales[b] = sc_byte;
    }
}
#endif

__global__ void k_fill_fp8_row_weights(
    uint8_t* __restrict__ w_data,
    float* __restrict__ row_scales,
    uint32_t V, uint32_t H, float std_dev, uint32_t seed)
{
    const uint32_t r = blockIdx.x;
    if (r >= V) return;
    /* Row scale varies slightly per row like real Qwen4 FP8_ROW weights */
    const float r_sc = (std_dev * 4.0f / 256.0f) * (0.75f + 0.5f * ((hash_u32(seed ^ r) & 0xFFu) * (1.0f / 255.0f)));
    if (threadIdx.x == 0u) row_scales[r] = r_sc;
    const float inv_sc = 1.0f / r_sc;
    uint8_t* row_ptr = w_data + (uint64_t)r * H;
    for (uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
        const float val = rand_norm(seed, (uint64_t)r * H + k) * std_dev;
        row_ptr[k] = dev_float_to_e4m3_rn(val * inv_sc);
    }
}

#ifndef TEST_QWEN4_AFFQ4_WRAPPER
__global__ void k_fill_activations_bf16(
    __nv_bfloat16* __restrict__ x, uint32_t T, uint32_t H, float scale, uint32_t seed)
{
    const uint64_t total = (uint64_t)T * H;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        x[idx] = __float2bfloat16_rn(rand_norm(seed, idx) * scale);
    }
}

__global__ void k_fill_activations_f16(
    __half* __restrict__ x, uint32_t T, uint32_t H, float scale, uint32_t seed)
{
    const uint64_t total = (uint64_t)T * H;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        x[idx] = __float2half_rn(rand_norm(seed, idx) * scale);
    }
}

/* Plant realistic signal rows aligned with x[tok] so target logit ~= target_logit!
 * Works for BF16, MXFP8 Group-32, and FP8 Row-Scale weights. */
template <typename ActT>
__global__ void k_plant_row_bf16(
    __nv_bfloat16* __restrict__ w,
    const ActT* __restrict__ x,
    uint32_t H, uint32_t row, uint32_t tok, float coeff, float noise_std, uint32_t seed)
{
    const ActT* xr = x + (uint64_t)tok * H;
    __nv_bfloat16* wr = w + (uint64_t)row * H;
    for (uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
        const float xv = detail::act_to_f32(xr[k]);
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        wr[k] = __float2bfloat16_rn(xv * coeff + nv);
    }
}

template <typename ActT>
__global__ void k_plant_row_mxfp8(
    uint8_t* __restrict__ w_data,
    uint8_t* __restrict__ w_scales,
    const ActT* __restrict__ x,
    uint32_t H, uint32_t row, uint32_t tok, float coeff, float noise_std, uint32_t seed)
{
    const uint32_t n_blocks = H >> 5;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const ActT* xr = x + (uint64_t)tok * H;
    uint8_t* wr = w_data + (uint64_t)row * H;
    uint8_t* sr = w_scales + (uint64_t)row * n_blocks;
    for (uint32_t b = warp; b < n_blocks; b += (blockDim.x >> 5)) {
        const uint32_t k = (b << 5) + lane;
        const float xv = detail::act_to_f32(xr[k]);
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        const float val = xv * coeff + nv;
        const float amax = warp_max(fabsf(val));
        float sc_f = fmaxf(amax * (1.0f / 256.0f), 1.0f / 65536.0f);
        int exp_i = 0;
        frexpf(sc_f, &exp_i);
        int e_u8 = exp_i + 127;
        if (e_u8 < 1) e_u8 = 1;
        if (e_u8 > 254) e_u8 = 254;
        const uint8_t sc_byte = (uint8_t)e_u8;
        const float sc = detail::ue8m0_to_f32(sc_byte);
        wr[k] = dev_float_to_e4m3_rn(val / sc);
        if (lane == 0u) sr[b] = sc_byte;
    }
}

template <typename ActT>
__global__ void k_plant_row_fp8_row(
    uint8_t* __restrict__ w_data,
    float* __restrict__ row_scales,
    const ActT* __restrict__ x,
    uint32_t H, uint32_t row, uint32_t tok, float coeff, float noise_std, uint32_t seed)
{
    const ActT* xr = x + (uint64_t)tok * H;
    uint8_t* wr = w_data + (uint64_t)row * H;
    __shared__ float s_max[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float lmax = 0.0f;
    for (uint32_t k = tid; k < H; k += blockDim.x) {
        const float xv = detail::act_to_f32(xr[k]);
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        lmax = fmaxf(lmax, fabsf(xv * coeff + nv));
    }
    lmax = warp_max(lmax);
    if (lane == 0u) s_max[warp] = lmax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t i = 0; i < (blockDim.x >> 5); ++i) m = fmaxf(m, s_max[i]);
        s_max[0] = fmaxf(m * (1.0f / 256.0f), 1e-6f);
        row_scales[row] = s_max[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_max[0];
    for (uint32_t k = tid; k < H; k += blockDim.x) {
        const float xv = detail::act_to_f32(xr[k]);
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        wr[k] = dev_float_to_e4m3_rn((xv * coeff + nv) * inv_sc);
    }
}

/* ============================================================================
 * 2. Full Exact Reference lm_head Kernel (for 100% Parity & GB10 Baseline)
 * ============================================================================ */

template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_full_exact_lm_head(
    WeightViewT w,
    const ActT* __restrict__ x,
    float* __restrict__ logits,
    uint32_t T,
    float output_multiplier)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t t    = blockIdx.y;
    if (row >= w.V || t >= T) return;

    const ActT* x_row = x + (uint64_t)t * w.H;
    const float dot = detail::exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, row, lane);
    if (lane == 0u) {
        logits[(uint64_t)t * w.V + row] = dot * output_multiplier;
    }
}

/* Fast persistent multi-token exact baseline for realistic GB10 benchmark comparison
 * (streams full weights ONCE across all T tokens with L2::evict_first!). */
template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_full_exact_lm_head_batched_bench(
    WeightViewT w,
    const ActT* __restrict__ x,
    float* __restrict__ logits,
    uint32_t T)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row_step = gridDim.x * 4u;
    for (uint32_t row = blockIdx.x * 4u + warp; row < w.V; row += row_step) {
        for (uint32_t t = 0u; t < T; ++t) {
            const ActT* x_row = x + (uint64_t)t * w.H;
            const float dot = detail::exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, row, lane);
            if (lane == 0u) logits[(uint64_t)t * w.V + row] = dot;
        }
    }
}

__global__ void __launch_bounds__(256) k_ref_argmax_top2(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_id,
    float* __restrict__ out_top1,
    float* __restrict__ out_top2,
    uint32_t T,
    uint32_t V,
    float softcap)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const float* row = logits + (uint64_t)t * V;
    detail::Top2 best = {-FLT_MAX, INT32_MAX, -FLT_MAX, INT32_MAX};
    for (uint32_t r = tid; r < V; r += 256u) {
        best = detail::top2_insert(best, row[r], (int32_t)r);
    }
    best = detail::warp_reduce_top2(best);

    __shared__ float   sv1[8], sv2[8];
    __shared__ int32_t si1[8], si2[8];
    if (lane == 0u) {
        sv1[warp] = best.v1; si1[warp] = best.id1;
        sv2[warp] = best.v2; si2[warp] = best.id2;
    }
    __syncthreads();
    if (tid == 0u) {
        detail::Top2 fin = {-FLT_MAX, INT32_MAX, -FLT_MAX, INT32_MAX};
        for (int w = 0; w < 8; ++w) {
            detail::Top2 wb = {sv1[w], si1[w], sv2[w], si2[w]};
            fin = detail::top2_merge(fin, wb);
        }
        out_id[t]   = fin.id1;
        out_top1[t] = detail::apply_softcap_f32(fin.v1, softcap);
        out_top2[t] = detail::apply_softcap_f32(fin.v2, softcap);
    }
}
#endif /* !TEST_QWEN4_AFFQ4_WRAPPER */

__global__ void k_l2_flush(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc += buf[i];
    }
    if (acc == 0xdeadbeefu) buf[0] = acc;
}

#ifndef TEST_QWEN4_AFFQ4_WRAPPER
/* ============================================================================
 * 3. Parity & CUDA Graph Verification Harness
 * ============================================================================ */

struct ShapeSpec {
    const char* name;
    uint32_t V;
    uint32_t H;
    int fmt; /* 0 = BF16, 1 = MXFP8_G32, 2 = FP8_ROW */
    float output_multiplier;
    float softcap;
};

template <typename ActT>
static void run_shape_parity(
    const ShapeSpec& sp,
    const std::vector<uint32_t>& T_list,
    uint32_t max_candidates,
    bool test_cuda_graph)
{
    const uint32_t V = sp.V;
    const uint32_t H = sp.H;
    const uint32_t max_T = *std::max_element(T_list.begin(), T_list.end());

    /* Allocate exact target weights (one format at a time to keep UMA < 2 GiB!) */
    __nv_bfloat16* d_w_bf16 = nullptr;
    uint8_t*       d_w_fp8  = nullptr;
    uint8_t*       d_sc_u8  = nullptr;
    float*         d_sc_f32 = nullptr;

    const float w_std = 0.025f;
    if (sp.fmt == 0) {
        CUDA_CHECK(cudaMalloc(&d_w_bf16, (size_t)V * H * sizeof(__nv_bfloat16)));
        k_fill_bf16_weights<<<384, 256>>>(d_w_bf16, V, H, w_std, 0x1234u ^ V);
    } else if (sp.fmt == 1) {
        CUDA_CHECK(cudaMalloc(&d_w_fp8, (size_t)V * H));
        CUDA_CHECK(cudaMalloc(&d_sc_u8, (size_t)V * (H >> 5)));
        k_fill_mxfp8_weights<<<384, 256>>>(d_w_fp8, d_sc_u8, V, H, w_std, 0x5678u ^ V);
    } else {
        CUDA_CHECK(cudaMalloc(&d_w_fp8, (size_t)V * H));
        CUDA_CHECK(cudaMalloc(&d_sc_f32, (size_t)V * sizeof(float)));
        k_fill_fp8_row_weights<<<V, 256>>>(d_w_fp8, d_sc_f32, V, H, w_std, 0x9abcu ^ V);
    }

    /* Allocate activations [max_T, H] */
    ActT* d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)max_T * H * sizeof(ActT)));
    if (std::is_same<ActT, __nv_bfloat16>::value) {
        k_fill_activations_bf16<<<64, 256>>>(reinterpret_cast<__nv_bfloat16*>(d_x), max_T, H, 1.0f, 0x4242u ^ H);
    } else {
        k_fill_activations_f16<<<64, 256>>>(reinterpret_cast<__half*>(d_x), max_T, H, 1.0f, 0x4242u ^ H);
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Plant realistic & adversarial token distributions across tokens 0..max_T-1:
     *   - t % 4 == 0: Peaked distribution (clear winner at high row index near V-1)
     *   - t % 4 == 1: Heavy-tailed realistic LLM distribution (32 strong runner-ups)
     *   - t % 4 == 2: Near-tie case (top-1 vs top-2 gap ~0.04)
     *   - t % 4 == 3: Exact-tie case (two distinct rows with identical weights -> smaller ID wins!) */
    const float inv_h = 1.0f / (float)H;
    const float mult_comp = (sp.output_multiplier > 0.0f) ? (1.0f / sp.output_multiplier) : 1.0f;
    auto plant = [&](uint32_t row, uint32_t tok, float target_logit, float noise, uint32_t seed) {
        if (row >= V) return;
        const float coeff = target_logit * mult_comp * inv_h;
        if (sp.fmt == 0) {
            k_plant_row_bf16<<<1, 256>>>(d_w_bf16, d_x, H, row, tok, coeff, noise, seed);
        } else if (sp.fmt == 1) {
            k_plant_row_mxfp8<<<1, 256>>>(d_w_fp8, d_sc_u8, d_x, H, row, tok, coeff, noise, seed);
        } else {
            k_plant_row_fp8_row<<<1, 256>>>(d_w_fp8, d_sc_f32, d_x, H, row, tok, coeff, noise, seed);
        }
    };

    for (uint32_t t = 0u; t < max_T; ++t) {
        const uint32_t base_r = (V > 4096u) ? (V - 2048u + t * 97u) % V : (t * 53u + 17u) % V;
        if ((t & 3u) == 0u) {
            /* Peaked distribution */
            plant(base_r, t, 16.0f, 0.005f, 1000u + t);
            plant((base_r + 13u) % V, t, 10.5f, 0.005f, 2000u + t);
        } else if ((t & 3u) == 1u) {
            /* Heavy-tailed distribution with 24 competing runner-ups */
            plant(base_r, t, 15.0f, 0.005f, 3000u + t);
            for (uint32_t j = 1u; j <= 24u; ++j) {
                const float lg = 14.4f - 0.25f * (float)j;
                plant((base_r + j * 17u) % V, t, lg, 0.005f, 4000u + t * 64u + j);
            }
        } else if ((t & 3u) == 2u) {
            /* Near-tie: gap ~0.04 between top-1 and top-2 */
            plant(base_r, t, 14.50f, 0.002f, 5000u + t);
            plant((base_r + 7u) % V, t, 14.46f, 0.002f, 6000u + t);
            plant((base_r + 19u) % V, t, 12.00f, 0.005f, 6100u + t);
        } else {
            /* Exact tie between two distinct rows: identical weights (noise=0) -> smaller ID must win! */
            const uint32_t r_lo = (base_r < ((base_r + 111u) % V)) ? base_r : ((base_r + 111u) % V);
            const uint32_t r_hi = (base_r < ((base_r + 111u) % V)) ? ((base_r + 111u) % V) : base_r;
            plant(r_lo, t, 15.2f, 0.0f, 7000u + t);
            plant(r_hi, t, 15.2f, 0.0f, 7000u + t);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Build Q2 screening table on GPU */
    Q2ScreenWeights q2{};
    q2.V = V;
    q2.H = H;
    CUDA_CHECK(cudaMalloc(&q2.codes, q2_codes_bytes(V, H)));
    CUDA_CHECK(cudaMalloc(&q2.meta,  q2_meta_bytes(V, H)));

    Bf16WeightView     v_bf16  = {d_w_bf16, V, H};
    Mxfp8G32WeightView v_mxfp8 = {d_w_fp8, d_sc_u8, V, H};
    Fp8RowWeightView   v_fp8   = {d_w_fp8, d_sc_f32, V, H, 1.0f};

    if (sp.fmt == 0) {
        CUDA_CHECK(build_q2_from_bf16(v_bf16, q2));
    } else if (sp.fmt == 1) {
        CUDA_CHECK(build_q2_from_mxfp8_g32(v_mxfp8, q2));
    } else {
        CUDA_CHECK(build_q2_from_fp8_rowscale(v_fp8, q2));
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Allocate workspace + outputs + exact reference buffers */
    const size_t ws_sz = workspace_bytes((int)max_T, (int)max_candidates, V, H);
    void* d_ws_buf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws_buf, ws_sz));
    Q2ScreenWorkspace ws{};
    TEST_ASSERT(ws.bind(d_ws_buf, ws_sz, (int)max_T, (int)max_candidates, V, H), "workspace bind failed");

    int32_t*  d_tok_q2 = nullptr; float* d_l1_q2 = nullptr; float* d_l2_q2 = nullptr;
    uint32_t* d_cnt_q2 = nullptr; uint32_t* d_ov_q2 = nullptr; uint32_t* d_flg_q2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok_q2, max_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_l1_q2,  max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_l2_q2,  max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt_q2, max_T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ov_q2,  max_T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_flg_q2, max_T * sizeof(uint32_t)));

    float*   d_ref_logits = nullptr;
    int32_t* d_ref_tok    = nullptr;
    float*   d_ref_l1     = nullptr;
    float*   d_ref_l2     = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_logits, (size_t)max_T * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_tok,    max_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ref_l1,     max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref_l2,     max_T * sizeof(float)));

    /* Compute full exact reference once for all max_T tokens */
    const dim3 ref_grid((V + 3u) / 4u, max_T);
    if (sp.fmt == 0) {
        k_full_exact_lm_head<<<ref_grid, 128>>>(v_bf16, d_x, d_ref_logits, max_T, sp.output_multiplier);
    } else if (sp.fmt == 1) {
        k_full_exact_lm_head<<<ref_grid, 128>>>(v_mxfp8, d_x, d_ref_logits, max_T, sp.output_multiplier);
    } else {
        k_full_exact_lm_head<<<ref_grid, 128>>>(v_fp8, d_x, d_ref_logits, max_T, sp.output_multiplier);
    }
    k_ref_argmax_top2<<<max_T, 256>>>(d_ref_logits, d_ref_tok, d_ref_l1, d_ref_l2, max_T, V, sp.softcap);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<int32_t> h_ref_tok(max_T);
    std::vector<float>   h_ref_l1(max_T), h_ref_l2(max_T);
    CUDA_CHECK(cudaMemcpy(h_ref_tok.data(), d_ref_tok, max_T * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_l1.data(),  d_ref_l1,  max_T * sizeof(float),   cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref_l2.data(),  d_ref_l2,  max_T * sizeof(float),   cudaMemcpyDeviceToHost));

    Q2ScreenParams params{};
    params.margin_lo               = 3.5f;
    params.margin_hi               = 7.5f;
    params.ambiguity_guard         = 1.0f;
    params.output_multiplier       = sp.output_multiplier;
    params.final_logit_softcapping = sp.softcap;

    Q2ScreenOutput out{};
    out.token_id       = d_tok_q2;
    out.top1_logit     = d_l1_q2;
    out.top2_logit     = d_l2_q2;
    out.cand_count     = d_cnt_q2;
    out.overflow_flag  = d_ov_q2;
    out.fallback_flags = d_flg_q2;

    auto run_launch = [&](uint32_t T, cudaStream_t stream) {
        if (sp.fmt == 0) {
            CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_bf16, d_x, T, ws, params, out, stream));
        } else if (sp.fmt == 1) {
            CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_mxfp8, d_x, T, ws, params, out, stream));
        } else {
            CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_fp8, d_x, T, ws, params, out, stream));
        }
    };

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    for (uint32_t T : T_list) {
        run_launch(T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t>  h_tok(T);
        std::vector<float>    h_l1(T), h_l2(T);
        std::vector<uint32_t> h_cnt(T), h_ov(T), h_flg(T);
        CUDA_CHECK(cudaMemcpy(h_tok.data(), d_tok_q2, T * sizeof(int32_t),  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_l1.data(),  d_l1_q2,  T * sizeof(float),    cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_l2.data(),  d_l2_q2,  T * sizeof(float),    cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt_q2, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ov.data(),  d_ov_q2,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_flg.data(), d_flg_q2, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        float max_l1_err = 0.0f;
        uint32_t min_c = UINT32_MAX, max_c = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            TEST_ASSERT(h_tok[t] == h_ref_tok[t],
                        "[%s T=%u t=%u] argmax mismatch: q2=%d (%.6f) vs ref=%d (%.6f), cand=%u flags=0x%x",
                        sp.name, T, t, h_tok[t], h_l1[t], h_ref_tok[t], h_ref_l1[t], h_cnt[t], h_flg[t]);
            const float err1 = fabsf(h_l1[t] - h_ref_l1[t]);
            max_l1_err = fmaxf(max_l1_err, err1);
            TEST_ASSERT(err1 == 0.0f,
                        "[%s T=%u t=%u] top1 logit error %.8g (q2=%.8f vs ref=%.8f)",
                        sp.name, T, t, err1, h_l1[t], h_ref_l1[t]);
            TEST_ASSERT(h_flg[t] == 0u,
                        "[%s T=%u t=%u] unexpected fallback flag 0x%x (cand=%u)",
                        sp.name, T, t, h_flg[t], h_cnt[t]);
            min_c = std::min(min_c, h_cnt[t]);
            max_c = std::max(max_c, h_cnt[t]);
        }

        /* Verify CUDA Graph capture + replay matches eager execution bit-for-bit! */
        if (test_cuda_graph) {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_launch(T, stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            /* Poison output buffers before graph replay so we prove graph actually wrote them */
            CUDA_CHECK(cudaMemsetAsync(d_tok_q2, 0xFF, T * sizeof(int32_t), stream));
            CUDA_CHECK(cudaMemsetAsync(d_l1_q2,  0x00, T * sizeof(float),   stream));
            CUDA_CHECK(cudaMemsetAsync(d_l2_q2,  0x00, T * sizeof(float),   stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<int32_t>  g_tok(T);
            std::vector<float>    g_l1(T), g_l2(T);
            std::vector<uint32_t> g_cnt(T), g_ov(T), g_flg(T);
            CUDA_CHECK(cudaMemcpy(g_tok.data(), d_tok_q2, T * sizeof(int32_t),  cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_l1.data(),  d_l1_q2,  T * sizeof(float),    cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_l2.data(),  d_l2_q2,  T * sizeof(float),    cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_cnt.data(), d_cnt_q2, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_ov.data(),  d_ov_q2,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(g_flg.data(), d_flg_q2, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            TEST_ASSERT(std::memcmp(g_tok.data(), h_tok.data(), T * sizeof(int32_t))  == 0, "Graph token_id mismatch");
            TEST_ASSERT(std::memcmp(g_l1.data(),  h_l1.data(),  T * sizeof(float))    == 0, "Graph top1_logit mismatch");
            TEST_ASSERT(std::memcmp(g_l2.data(),  h_l2.data(),  T * sizeof(float))    == 0, "Graph top2_logit mismatch");
            TEST_ASSERT(std::memcmp(g_cnt.data(), h_cnt.data(), T * sizeof(uint32_t)) == 0, "Graph cand_count mismatch");
            TEST_ASSERT(std::memcmp(g_ov.data(),  h_ov.data(),  T * sizeof(uint32_t)) == 0, "Graph overflow_flag mismatch");
            TEST_ASSERT(std::memcmp(g_flg.data(), h_flg.data(), T * sizeof(uint32_t)) == 0, "Graph fallback_flags mismatch");

            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
        }

        std::printf("  [PASS] %-22s (%s) T=%2u | 100%% exact argmax | max_l1_err=%.1f | cand=[%u..%u] | graph=bit-exact\n",
                    sp.name, std::is_same<ActT, __nv_bfloat16>::value ? "BF16x" : "FP16x",
                    T, max_l1_err, min_c, max_c);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_ref_l2));
    CUDA_CHECK(cudaFree(d_ref_l1));
    CUDA_CHECK(cudaFree(d_ref_tok));
    CUDA_CHECK(cudaFree(d_ref_logits));
    CUDA_CHECK(cudaFree(d_flg_q2));
    CUDA_CHECK(cudaFree(d_ov_q2));
    CUDA_CHECK(cudaFree(d_cnt_q2));
    CUDA_CHECK(cudaFree(d_l2_q2));
    CUDA_CHECK(cudaFree(d_l1_q2));
    CUDA_CHECK(cudaFree(d_tok_q2));
    CUDA_CHECK(cudaFree(d_ws_buf));
    CUDA_CHECK(cudaFree(q2.meta));
    CUDA_CHECK(cudaFree(q2.codes));
    CUDA_CHECK(cudaFree(d_x));
    if (d_w_bf16) CUDA_CHECK(cudaFree(d_w_bf16));
    if (d_w_fp8)  CUDA_CHECK(cudaFree(d_w_fp8));
    if (d_sc_u8)  CUDA_CHECK(cudaFree(d_sc_u8));
    if (d_sc_f32) CUDA_CHECK(cudaFree(d_sc_f32));
}

/* ============================================================================
 * 4. Overflow, Ambiguity, Tail-H (H % 256 == 128), and Bypass Contract Tests
 * ============================================================================ */

static void run_edge_case_tests() {
    std::printf("\n=== Edge-Case, Overflow, Ambiguity & Bypass Contract Tests ===\n");

    /* 4.1 Bypass contract unit checks */
    TEST_ASSERT( can_use_q2_greedy_screen(0.0f, false, false, false, false), "greedy should allow Q2");
    TEST_ASSERT(!can_use_q2_greedy_screen(0.7f, false, false, false, false), "temp>0 must bypass");
    TEST_ASSERT(!can_use_q2_greedy_screen(0.0f, true,  false, false, false), "logprobs must bypass");
    TEST_ASSERT(!can_use_q2_greedy_screen(0.0f, false, true,  false, false), "echo must bypass");
    TEST_ASSERT(!can_use_q2_greedy_screen(0.0f, false, false, true,  false), "logit_bias must bypass");
    TEST_ASSERT(!can_use_q2_greedy_screen(0.0f, false, false, false, true),  "penalties must bypass");
    std::printf("  [PASS] Bypass contract gate (temp>0 / logprobs / echo / bias / penalties)\n");

    /* 4.2 H % 256 == 128 tail path + non-multiple-of-16 V=4099 + M_TILES=4 (T=20) coverage */
    run_shape_parity<__nv_bfloat16>({"TailH384-V4099-BF16", 4099u, 384u, 0, 1.0f, 0.0f}, {1u, 4u, 9u, 20u}, 512u, true);

    /* 4.3 Overflow & Ambiguity detection */
    const uint32_t V = 8192u, H = 512u, T = 4u, K_cap = 64u;
    __nv_bfloat16* d_w = nullptr;
    __nv_bfloat16* d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, (size_t)V * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)T * H * sizeof(__nv_bfloat16)));
    k_fill_bf16_weights<<<64, 256>>>(d_w, V, H, 0.025f, 0xaaaa1u);
    k_fill_activations_bf16<<<16, 256>>>(d_x, T, H, 1.0f, 0xbbbb2u);

    Q2ScreenWeights q2{nullptr, nullptr, V, H};
    CUDA_CHECK(cudaMalloc(&q2.codes, q2_codes_bytes(V, H)));
    CUDA_CHECK(cudaMalloc(&q2.meta,  q2_meta_bytes(V, H)));
    Bf16WeightView vw{d_w, V, H};
    CUDA_CHECK(build_q2_from_bf16(vw, q2));

    const size_t ws_sz = workspace_bytes((int)T, (int)K_cap, V, H);
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_sz));
    Q2ScreenWorkspace ws{};
    TEST_ASSERT(ws.bind(d_ws, ws_sz, (int)T, (int)K_cap, V, H), "bind edge ws");

    int32_t* d_tok = nullptr; uint32_t *d_cnt = nullptr, *d_ov = nullptr, *d_flg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt, T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ov,  T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_flg, T * sizeof(uint32_t)));

    Q2ScreenOutput out{};
    out.token_id = d_tok; out.cand_count = d_cnt; out.overflow_flag = d_ov; out.fallback_flags = d_flg;

    /* Test A: Unpeaked flat random weights with K_cap=64 -> MUST trigger overflow! */
    {
        Q2ScreenParams p{};
        p.margin_lo = 3.5f; p.margin_hi = 7.5f; p.ambiguity_guard = 1.0f;
        CUDA_CHECK(launch_lm_head_q2_greedy(q2, vw, d_x, T, ws, p, out));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_cnt(T), h_ov(T), h_flg(T);
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ov.data(),  d_ov,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_flg.data(), d_flg, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0u; t < T; ++t) {
            TEST_ASSERT(h_cnt[t] == K_cap, "expected capped cand_count=%u, got %u", K_cap, h_cnt[t]);
            TEST_ASSERT((h_ov[t] & kFlagOverflowTotal) != 0u, "expected overflow_flag on unpeaked K_cap=64");
            TEST_ASSERT((h_flg[t] & kFlagOverflowTotal) != 0u, "expected fallback_flags overflow");
        }
        std::printf("  [PASS] Overflow detection triggered cleanly on tight K_cap=%u (flags=0x%x)\n", K_cap, h_flg[0]);
    }

    /* Test B: Plant strong peak, then pass intentionally tight margin (0.01/0.02) -> MUST trigger kFlagAmbiguousMargin! */
    for (uint32_t t = 0u; t < T; ++t) {
        k_plant_row_bf16<<<1, 256>>>(d_w, d_x, H, 100u + t, t, 18.0f / (float)H, 0.002f, 999u + t);
    }
    CUDA_CHECK(build_q2_from_bf16(vw, q2));
    {
        Q2ScreenParams p{};
        p.margin_lo = 0.01f; p.margin_hi = 0.02f; p.ambiguity_guard = 2.0f;
        CUDA_CHECK(launch_lm_head_q2_greedy(q2, vw, d_x, T, ws, p, out));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_ov(T), h_flg(T);
        CUDA_CHECK(cudaMemcpy(h_ov.data(),  d_ov,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_flg.data(), d_flg, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0u; t < T; ++t) {
            TEST_ASSERT(h_ov[t] == 0u, "tight margin on peaked distro should not overflow");
            TEST_ASSERT((h_flg[t] & kFlagAmbiguousMargin) != 0u,
                        "expected kFlagAmbiguousMargin on tight margin, got 0x%x", h_flg[t]);
        }
        std::printf("  [PASS] Ambiguity guard triggered cleanly on tight margin (flags=0x%x)\n", h_flg[0]);
    }

    /* Test C: Completely zero weights -> all V rows tied -> primary overflow MUST trigger! */
    CUDA_CHECK(cudaMemset(d_w, 0, (size_t)V * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(build_q2_from_bf16(vw, q2));
    {
        Q2ScreenParams p{};
        CUDA_CHECK(launch_lm_head_q2_greedy(q2, vw, d_x, T, ws, p, out));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint32_t> h_ov(T);
        CUDA_CHECK(cudaMemcpy(h_ov.data(), d_ov, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0u; t < T; ++t) {
            TEST_ASSERT((h_ov[t] & kFlagOverflowPrimary) != 0u,
                        "expected kFlagOverflowPrimary on all-zero weights, got 0x%x", h_ov[t]);
        }
        std::printf("  [PASS] Primary overflow triggered cleanly on all-tied zero weights (ov=0x%x)\n", h_ov[0]);
    }

    CUDA_CHECK(cudaFree(d_flg)); CUDA_CHECK(cudaFree(d_ov));
    CUDA_CHECK(cudaFree(d_cnt)); CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(q2.meta)); CUDA_CHECK(cudaFree(q2.codes));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w));
}

/* ============================================================================
 * 5. GB10 L2-Cold Performance Benchmark
 * ============================================================================ */

static void run_shape_benchmark(const ShapeSpec& sp) {
    const uint32_t V = sp.V;
    const uint32_t H = sp.H;
    const uint32_t max_T = 16u;
    const uint32_t K_cap = 2048u;
    const std::vector<uint32_t> T_list = {1u, 4u, 8u, 16u};

    __nv_bfloat16* d_w_bf16 = nullptr;
    uint8_t*       d_w_fp8  = nullptr;
    uint8_t*       d_sc_u8  = nullptr;
    float*         d_sc_f32 = nullptr;

    const float w_std = 0.025f;
    size_t exact_bytes = 0u;
    if (sp.fmt == 0) {
        exact_bytes = (size_t)V * H * sizeof(__nv_bfloat16);
        CUDA_CHECK(cudaMalloc(&d_w_bf16, exact_bytes));
        k_fill_bf16_weights<<<384, 256>>>(d_w_bf16, V, H, w_std, 0x1001u ^ V);
    } else if (sp.fmt == 1) {
        exact_bytes = (size_t)V * H + (size_t)V * (H >> 5);
        CUDA_CHECK(cudaMalloc(&d_w_fp8, (size_t)V * H));
        CUDA_CHECK(cudaMalloc(&d_sc_u8, (size_t)V * (H >> 5)));
        k_fill_mxfp8_weights<<<384, 256>>>(d_w_fp8, d_sc_u8, V, H, w_std, 0x2002u ^ V);
    } else {
        exact_bytes = (size_t)V * H + (size_t)V * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_w_fp8, (size_t)V * H));
        CUDA_CHECK(cudaMalloc(&d_sc_f32, (size_t)V * sizeof(float)));
        k_fill_fp8_row_weights<<<V, 256>>>(d_w_fp8, d_sc_f32, V, H, w_std, 0x3003u ^ V);
    }

    __nv_bfloat16* d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)max_T * H * sizeof(__nv_bfloat16)));
    k_fill_activations_bf16<<<64, 256>>>(d_x, max_T, H, 1.0f, 0x7777u);

    /* Plant realistic peaked + heavy-tailed LLM logits (typical ~30..250 candidates per token) */
    const float inv_h = 1.0f / (float)H;
    for (uint32_t t = 0u; t < max_T; ++t) {
        const uint32_t r0 = (10000u + t * 1337u) % V;
        if (sp.fmt == 0) {
            k_plant_row_bf16<<<1, 256>>>(d_w_bf16, d_x, H, r0, t, 14.5f * inv_h, 0.005f, 100u + t);
            for (uint32_t j = 1u; j <= 16u; ++j)
                k_plant_row_bf16<<<1, 256>>>(d_w_bf16, d_x, H, (r0 + j * 31u) % V, t, (13.0f - 0.35f * j) * inv_h, 0.005f, 200u + t * 32u + j);
        } else if (sp.fmt == 1) {
            k_plant_row_mxfp8<<<1, 256>>>(d_w_fp8, d_sc_u8, d_x, H, r0, t, 14.5f * inv_h, 0.005f, 100u + t);
            for (uint32_t j = 1u; j <= 16u; ++j)
                k_plant_row_mxfp8<<<1, 256>>>(d_w_fp8, d_sc_u8, d_x, H, (r0 + j * 31u) % V, t, (13.0f - 0.35f * j) * inv_h, 0.005f, 200u + t * 32u + j);
        } else {
            k_plant_row_fp8_row<<<1, 256>>>(d_w_fp8, d_sc_f32, d_x, H, r0, t, 14.5f * inv_h, 0.005f, 100u + t);
            for (uint32_t j = 1u; j <= 16u; ++j)
                k_plant_row_fp8_row<<<1, 256>>>(d_w_fp8, d_sc_f32, d_x, H, (r0 + j * 31u) % V, t, (13.0f - 0.35f * j) * inv_h, 0.005f, 200u + t * 32u + j);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    Q2ScreenWeights q2{nullptr, nullptr, V, H};
    const size_t q2_bytes = q2_total_bytes(V, H);
    CUDA_CHECK(cudaMalloc(&q2.codes, q2_codes_bytes(V, H)));
    CUDA_CHECK(cudaMalloc(&q2.meta,  q2_meta_bytes(V, H)));

    Bf16WeightView     v_bf16  = {d_w_bf16, V, H};
    Mxfp8G32WeightView v_mxfp8 = {d_w_fp8, d_sc_u8, V, H};
    Fp8RowWeightView   v_fp8   = {d_w_fp8, d_sc_f32, V, H, 1.0f};

    /* Time on-GPU build_q2_* */
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    auto run_build = [&]() {
        if (sp.fmt == 0)      CUDA_CHECK(build_q2_from_bf16(v_bf16, q2));
        else if (sp.fmt == 1) CUDA_CHECK(build_q2_from_mxfp8_g32(v_mxfp8, q2));
        else                  CUDA_CHECK(build_q2_from_fp8_rowscale(v_fp8, q2));
    };
    run_build(); /* warmup */
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    run_build();
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float build_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&build_ms, ev0, ev1));

    const size_t ws_sz = workspace_bytes((int)max_T, (int)K_cap, V, H);
    void* d_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ws, ws_sz));
    Q2ScreenWorkspace ws{};
    TEST_ASSERT(ws.bind(d_ws, ws_sz, (int)max_T, (int)K_cap, V, H), "bench bind");

    int32_t* d_tok = nullptr; float *d_l1 = nullptr, *d_l2 = nullptr;
    uint32_t *d_cnt = nullptr, *d_ov = nullptr, *d_flg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tok, max_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_l1,  max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_l2,  max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cnt, max_T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ov,  max_T * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_flg, max_T * sizeof(uint32_t)));

    /* 32 MiB L2 flush buffer */
    const uint32_t flush_n = 8u * 1024u * 1024u;
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, (size_t)flush_n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 1, (size_t)flush_n * sizeof(uint32_t)));

    Q2ScreenParams params{};
    params.output_multiplier       = sp.output_multiplier;
    params.final_logit_softcapping = sp.softcap;

    Q2ScreenOutput out{};
    out.token_id = d_tok; out.top1_logit = d_l1; out.top2_logit = d_l2;
    out.cand_count = d_cnt; out.overflow_flag = d_ov; out.fallback_flags = d_flg;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::printf("\n--- %s (V=%u, H=%u | Q2 VRAM: %.2f MB [codes %.2f + meta %.2f] vs Exact %.2f MB | build_q2: %.2f ms) ---\n",
                sp.name, V, H,
                (double)q2_bytes / 1e6, (double)q2_codes_bytes(V, H) / 1e6, (double)q2_meta_bytes(V, H) / 1e6,
                (double)exact_bytes / 1e6, build_ms);
    std::printf("  %3s | %10s | %10s | %10s | %10s | %8s | %8s\n",
                "T", "Q2 Eager", "Q2 Graph", "Q2 GB/s", "Exact ms", "Speedup", "AvgCand");

    /* Exact reference logits buffer for T=1 baseline timing (only V floats = 1 MB!) */
    float* d_exact_logits = nullptr;
    CUDA_CHECK(cudaMalloc(&d_exact_logits, (size_t)max_T * V * sizeof(float)));

    for (uint32_t T : T_list) {
        auto launch_q2 = [&](cudaStream_t st) {
            if (sp.fmt == 0)      CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_bf16, d_x, T, ws, params, out, st));
            else if (sp.fmt == 1) CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_mxfp8, d_x, T, ws, params, out, st));
            else                  CUDA_CHECK(launch_lm_head_q2_greedy(q2, v_fp8, d_x, T, ws, params, out, st));
        };

        /* Capture CUDA Graph for this T */
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        launch_q2(stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        /* Warmup */
        for (int w = 0; w < 3; ++w) {
            launch_q2(stream);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Measure avg candidates */
        std::vector<uint32_t> h_cnt(T);
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), d_cnt, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        double avg_cand = 0.0;
        for (uint32_t c : h_cnt) avg_cand += (double)c;
        avg_cand /= (double)T;

        constexpr int ITERS = 15;
        auto measure_fn = [&](auto&& fn) -> float {
            std::vector<float> times;
            times.reserve(ITERS);
            for (int it = 0; it < ITERS; ++it) {
                k_l2_flush<<<192, 256, 0, stream>>>(d_flush, flush_n);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                fn();
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            return times[ITERS / 2]; /* median */
        };

        const float eager_ms = measure_fn([&]() { launch_q2(stream); });
        const float graph_ms = measure_fn([&]() { CUDA_CHECK(cudaGraphLaunch(exec, stream)); });
        const float exact_ms = measure_fn([&]() {
            if (sp.fmt == 0) {
                k_full_exact_lm_head_batched_bench<<<192, 128, 0, stream>>>(v_bf16, d_x, d_exact_logits, T);
            } else if (sp.fmt == 1) {
                k_full_exact_lm_head_batched_bench<<<192, 128, 0, stream>>>(v_mxfp8, d_x, d_exact_logits, T);
            } else {
                k_full_exact_lm_head_batched_bench<<<192, 128, 0, stream>>>(v_fp8, d_x, d_exact_logits, T);
            }
        });

        /* Effective streaming bandwidth based on Q2 table read + approx_logits write + Stage 2 exact cand read */
        const double cand_row_bytes = (double)exact_bytes / (double)V;
        const double total_bytes = (double)q2_bytes + (double)T * avg_cand * cand_row_bytes;
        const double eff_gbs = (total_bytes / ((double)graph_ms * 1e-3)) / 1e9;
        const double speedup = (double)exact_ms / (double)graph_ms;

        std::printf("  %3u | %7.3f ms | %7.3f ms | %6.1f GB/s | %7.3f ms | %7.2fx | %8.1f\n",
                    T, eager_ms, graph_ms, eff_gbs, exact_ms, speedup, avg_cand);

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaFree(d_exact_logits));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_flg)); CUDA_CHECK(cudaFree(d_ov));
    CUDA_CHECK(cudaFree(d_cnt)); CUDA_CHECK(cudaFree(d_l2));
    CUDA_CHECK(cudaFree(d_l1));  CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(q2.meta)); CUDA_CHECK(cudaFree(q2.codes));
    CUDA_CHECK(cudaFree(d_x));
    if (d_w_bf16) CUDA_CHECK(cudaFree(d_w_bf16));
    if (d_w_fp8)  CUDA_CHECK(cudaFree(d_w_fp8));
    if (d_sc_u8)  CUDA_CHECK(cudaFree(d_sc_u8));
    if (d_sc_f32) CUDA_CHECK(cudaFree(d_sc_f32));
}
#endif /* !TEST_QWEN4_AFFQ4_WRAPPER */

/* ============================================================================
 * 6. Stage 3C-A: Exact 0-KL top_p-Only AffQ4-b64 Certification & GB10 Benchmark
 *
 * Works in BOTH:
 *   - Standalone mode (default Makefile build): tests src/core/lm_head_pca32.cuh
 *   - Wrapper mode (-DTEST_QWEN4_AFFQ4_WRAPPER): tests src/models/qwen4/kernels_lm_head_q2.{h,cu}
 * ============================================================================ */

__device__ __forceinline__ float affq4_test_fp8_quad_dot(uint32_t qw, const float4& xv) {
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(__half2(h01_r));
    const float2 f23 = __half22float2(__half2(h23_r));
    return fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, f23.y * xv.w)));
}

__global__ void k_fill_activations_f32(
    float* __restrict__ x, uint32_t T, uint32_t H, float scale, uint32_t seed)
{
    const uint64_t total = (uint64_t)T * H;
    for (uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
         idx += (uint64_t)gridDim.x * blockDim.x) {
        x[idx] = rand_norm(seed, idx) * scale;
    }
}

__global__ void k_plant_row_bf16_f32(
    __nv_bfloat16* __restrict__ w,
    const float* __restrict__ x,
    uint32_t H, uint32_t row, uint32_t tok, float coeff, float noise_std, uint32_t seed)
{
    const float* xr = x + (uint64_t)tok * H;
    __nv_bfloat16* wr = w + (uint64_t)row * H;
    for (uint32_t k = threadIdx.x; k < H; k += blockDim.x) {
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        wr[k] = __float2bfloat16_rn(xr[k] * coeff + nv);
    }
}

__global__ void k_plant_row_fp8_row_f32(
    uint8_t* __restrict__ w_data,
    float* __restrict__ row_scales,
    const float* __restrict__ x,
    uint32_t H, uint32_t row, uint32_t tok, float coeff, float noise_std, uint32_t seed)
{
    const float* xr = x + (uint64_t)tok * H;
    uint8_t* wr = w_data + (uint64_t)row * H;
    __shared__ float s_max[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float lmax = 0.0f;
    for (uint32_t k = tid; k < H; k += blockDim.x) {
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        lmax = fmaxf(lmax, fabsf(xr[k] * coeff + nv));
    }
    lmax = warp_max(lmax);
    if (lane == 0u) s_max[warp] = lmax;
    __syncthreads();
    if (tid == 0u) {
        float m = 0.0f;
        for (uint32_t i = 0u; i < (blockDim.x >> 5); ++i) m = fmaxf(m, s_max[i]);
        s_max[0] = fmaxf(m * (1.0f / 256.0f), 1e-6f);
        row_scales[row] = s_max[0];
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_max[0];
    for (uint32_t k = tid; k < H; k += blockDim.x) {
        const float nv = (noise_std > 0.0f) ? (rand_norm(seed, (uint64_t)row * H + k) * noise_std) : 0.0f;
        wr[k] = dev_float_to_e4m3_rn((xr[k] * coeff + nv) * inv_sc);
    }
}

/* Exact FP8_ROW reference matching exact_row_dot_fp8_ext<float> bit-for-bit. */
__global__ void __launch_bounds__(128) k_ref_fp8_row_f32(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t T, uint32_t V, uint32_t H, float output_multiplier)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t t    = blockIdx.y;
    if (row >= V || t >= T) return;

    const uint8_t* wp = w_data + (uint64_t)row * H;
    const float*   xp = x + (uint64_t)t * H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < H; k += 512u) {
        const uint4 wv = ld_cs_u4(wp + k);
        acc += affq4_test_fp8_quad_dot(wv.x, *reinterpret_cast<const float4*>(xp + k + 0u));
        acc += affq4_test_fp8_quad_dot(wv.y, *reinterpret_cast<const float4*>(xp + k + 4u));
        acc += affq4_test_fp8_quad_dot(wv.z, *reinterpret_cast<const float4*>(xp + k + 8u));
        acc += affq4_test_fp8_quad_dot(wv.w, *reinterpret_cast<const float4*>(xp + k + 12u));
    }
    const float dot = warp_sum(acc);
    if (lane == 0u) {
        const float sc = row_scales ? row_scales[row] : 1.0f;
        logits[(uint64_t)t * V + row] = dot * sc * output_multiplier;
    }
}

/* Exact BF16 reference matching exact_row_dot_bf16_ext<float> bit-for-bit. */
__global__ void __launch_bounds__(128) k_ref_bf16_f32(
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t T, uint32_t V, uint32_t H, float output_multiplier)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    const uint32_t t    = blockIdx.y;
    if (row >= V || t >= T) return;

    const __nv_bfloat16* wp = w_data + (uint64_t)row * H;
    const float*         xp = x + (uint64_t)t * H;
    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < H; k += 256u) {
        const uint4  wv = ld_cs_u4(wp + k);
        const float4 x0 = *reinterpret_cast<const float4*>(xp + k + 0u);
        const float4 x1 = *reinterpret_cast<const float4*>(xp + k + 4u);
        acc += bf16_oct_dot(wv, x0, x1);
    }
    const float dot = warp_sum(acc);
    if (lane == 0u) {
        logits[(uint64_t)t * V + row] = dot * output_multiplier;
    }
}

/* Single-pass streaming FP8_ROW baseline across all T tokens (reads 510 MB FP8 weights ONCE!).
 * Zero stack/local memory (100% registers for T_MAX in {1, 4, 8, 16, 24, 32}). */
template <int T_MAX>
__global__ void __launch_bounds__(128, 1) k_bench_fp8_row_1pass_f32(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ logits,
    uint32_t V, uint32_t H)
{
    const uint32_t warp     = threadIdx.x >> 5;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t row_step = gridDim.x * 4u;

    for (uint32_t row = blockIdx.x * 4u + warp; row < V; row += row_step) {
        const uint8_t* wp = w_data + (uint64_t)row * H;
        float acc[T_MAX];
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) acc[t] = 0.0f;

        for (uint32_t k = lane * 16u; k < H; k += 512u) {
            const uint4 wv = ld_cs_u4(wp + k);
            auto accum_quad = [&](uint32_t qw, uint32_t kc) {
                const __half2_raw ha = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw & 0xFFFFu), __NV_E4M3);
                const __half2_raw hb = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw >> 16), __NV_E4M3);
                const float2 fa = __half22float2(__half2(ha));
                const float2 fb = __half22float2(__half2(hb));
                #pragma unroll
                for (int t = 0; t < T_MAX; ++t) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + (uint64_t)t * H + kc);
                    acc[t] += fmaf(fa.x, xv.x, fmaf(fa.y, xv.y, fmaf(fb.x, xv.z, fb.y * xv.w)));
                }
            };
            accum_quad(wv.x, k + 0u);
            accum_quad(wv.y, k + 4u);
            accum_quad(wv.z, k + 8u);
            accum_quad(wv.w, k + 12u);
        }
        const float sc = row_scales ? row_scales[row] : 1.0f;
        #pragma unroll
        for (int t = 0; t < T_MAX; ++t) {
            const float dot = warp_sum(acc[t]);
            if (lane == 0u) logits[(uint64_t)t * V + row] = dot * sc;
        }
    }
}

#ifndef TEST_QWEN4_AFFQ4_WRAPPER
/* On-device exact fallback for standalone core/lm_head_pca32.cuh test mode. */
__global__ void __launch_bounds__(128) k_standalone_affq4_fallback_fp8(
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    const uint32_t* __restrict__ flags,
    float* __restrict__ logits,
    uint32_t T, uint32_t V, uint32_t H, float output_multiplier)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    bool any_fb = false;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] != 0u) { any_fb = true; break; }
    }
    if (!any_fb) return;
    const uint32_t row_start = blockIdx.x * 4u + warp;
    const uint32_t row_step  = gridDim.x * 4u;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] == 0u) continue;
        const float* xp = x + (uint64_t)t * H;
        float* out_row  = logits + (uint64_t)t * V;
        for (uint32_t r = row_start; r < V; r += row_step) {
            const uint8_t* wp = w_data + (uint64_t)r * H;
            float acc = 0.0f;
            for (uint32_t k = lane * 16u; k < H; k += 512u) {
                const uint4 wv = ld_cs_u4(wp + k);
                acc += affq4_test_fp8_quad_dot(wv.x, *reinterpret_cast<const float4*>(xp + k + 0u));
                acc += affq4_test_fp8_quad_dot(wv.y, *reinterpret_cast<const float4*>(xp + k + 4u));
                acc += affq4_test_fp8_quad_dot(wv.z, *reinterpret_cast<const float4*>(xp + k + 8u));
                acc += affq4_test_fp8_quad_dot(wv.w, *reinterpret_cast<const float4*>(xp + k + 12u));
            }
            const float dot = warp_sum(acc);
            if (lane == 0u) {
                const float sc = row_scales ? row_scales[r] : 1.0f;
                out_row[r] = dot * sc * output_multiplier;
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_standalone_affq4_fallback_bf16(
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    const uint32_t* __restrict__ flags,
    float* __restrict__ logits,
    uint32_t T, uint32_t V, uint32_t H, float output_multiplier)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    bool any_fb = false;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] != 0u) { any_fb = true; break; }
    }
    if (!any_fb) return;
    const uint32_t row_start = blockIdx.x * 4u + warp;
    const uint32_t row_step  = gridDim.x * 4u;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] == 0u) continue;
        const float* xp = x + (uint64_t)t * H;
        float* out_row  = logits + (uint64_t)t * V;
        for (uint32_t r = row_start; r < V; r += row_step) {
            const __nv_bfloat16* wp = w_data + (uint64_t)r * H;
            float acc = 0.0f;
            for (uint32_t k = lane * 8u; k < H; k += 256u) {
                const uint4  wv = ld_cs_u4(wp + k);
                const float4 x0 = *reinterpret_cast<const float4*>(xp + k + 0u);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + k + 4u);
                acc += bf16_oct_dot(wv, x0, x1);
            }
            const float dot = warp_sum(acc);
            if (lane == 0u) out_row[r] = dot * output_multiplier;
        }
    }
}
#endif

struct TopPDistResult {
    std::vector<int32_t> ids;
    std::vector<double>  probs;
};

static TopPDistResult extract_exact_topp_dist(
    const float* logits, uint32_t V, float temperature, float top_p)
{
    double mx = -1e300;
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            mx = std::max(mx, (double)logits[v]);
        }
    }
    const double inv_t = 1.0 / (double)temperature;
    double Z = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        if (std::isfinite(logits[v])) {
            Z += std::exp(((double)logits[v] - mx) * inv_t);
        }
    }
    const double target = (double)top_p * Z;

    /* Fast path: gather tokens within [mx - 24*T, mx]; fallback to all finite tokens if needed. */
    const double fast_floor = mx - 24.0 * (double)temperature;
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(1024u);
    double fast_sum = 0.0;
    for (uint32_t v = 0u; v < V; ++v) {
        const float lv = logits[v];
        if (std::isfinite(lv) && (double)lv >= fast_floor) {
            cand.emplace_back(lv, (int32_t)v);
            fast_sum += std::exp(((double)lv - mx) * inv_t);
        }
    }
    if (fast_sum < target || cand.empty()) {
        cand.clear();
        cand.reserve(V);
        for (uint32_t v = 0u; v < V; ++v) {
            if (std::isfinite(logits[v])) {
                cand.emplace_back(logits[v], (int32_t)v);
            }
        }
    }
    std::sort(cand.begin(), cand.end(), [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    });

    double acc = 0.0;
    size_t cut = cand.size() - 1u;
    for (size_t m = 0u; m < cand.size(); ++m) {
        acc += std::exp(((double)cand[m].first - mx) * inv_t);
        if (acc >= target) {
            cut = m;
            break;
        }
    }
    const float cut_val = cand[cut].first;
    while (cut + 1u < cand.size() && cand[cut + 1u].first >= cut_val) {
        ++cut;
    }

    TopPDistResult res;
    res.ids.resize(cut + 1u);
    res.probs.resize(cut + 1u);
    double Z_nuc = 0.0;
    for (size_t m = 0u; m <= cut; ++m) {
        res.ids[m] = cand[m].second;
        const double w = std::exp(((double)cand[m].first - mx) * inv_t);
        res.probs[m] = w;
        Z_nuc += w;
    }
    const double inv_zn = (Z_nuc > 0.0) ? (1.0 / Z_nuc) : 0.0;
    for (size_t m = 0u; m <= cut; ++m) {
        res.probs[m] *= inv_zn;
    }
    return res;
}

static void verify_topp_row_exact(
    const float* ref_row,
    const float* out_row,
    uint32_t V,
    float temperature,
    float top_p,
    const char* label,
    uint32_t row_idx,
    uint32_t flag,
    double& out_max_kl,
    double& out_max_prob_err,
    uint32_t& out_finite_count)
{
    uint32_t fin_cnt = 0u;
    for (uint32_t v = 0u; v < V; ++v) {
        const float ov = out_row[v];
        if (std::isfinite(ov)) {
            ++fin_cnt;
            TEST_ASSERT(ov == ref_row[v],
                        "[%s row=%u v=%u] finite logit mismatch: out=%.8f vs ref=%.8f (flag=0x%x)",
                        label, row_idx, v, ov, ref_row[v], flag);
        } else {
            TEST_ASSERT(std::isinf(ov) && ov < 0.0f,
                        "[%s row=%u v=%u] non-finite entry must be -INF, got %.6g (flag=0x%x)",
                        label, row_idx, v, ov, flag);
            TEST_ASSERT(flag == 0u,
                        "[%s row=%u v=%u] fallback row (flag=0x%x) still contains -INF!",
                        label, row_idx, v, flag);
        }
    }
    out_finite_count = fin_cnt;

    const TopPDistResult d_ref = extract_exact_topp_dist(ref_row, V, temperature, top_p);
    const TopPDistResult d_out = extract_exact_topp_dist(out_row, V, temperature, top_p);

    TEST_ASSERT(d_ref.ids == d_out.ids,
                "[%s row=%u T=%.2f top_p=%.2f] nucleus set mismatch! ref_size=%zu out_size=%zu (flag=0x%x fin=%u)",
                label, row_idx, temperature, top_p, d_ref.ids.size(), d_out.ids.size(), flag, fin_cnt);

    double kl = 0.0;
    double max_pe = 0.0;
    for (size_t i = 0u; i < d_ref.ids.size(); ++i) {
        const double pr = d_ref.probs[i];
        const double po = d_out.probs[i];
        max_pe = std::max(max_pe, std::fabs(pr - po));
        if (pr > 0.0) {
            TEST_ASSERT(po > 0.0, "[%s row=%u] zero prob in out for nucleus token %d", label, row_idx, d_ref.ids[i]);
            kl += pr * std::log(pr / po);
        }
    }
    if (kl < 0.0 && kl > -1e-15) kl = 0.0;
    TEST_ASSERT(kl <= 1e-12 && max_pe <= 1e-12,
                "[%s row=%u T=%.2f top_p=%.2f] non-zero KL=%.12g max_prob_err=%.12g (flag=0x%x)",
                label, row_idx, temperature, top_p, kl, max_pe, flag);
    out_max_kl       = std::max(out_max_kl, kl);
    out_max_prob_err = std::max(out_max_prob_err, max_pe);
}

struct AffQ4Runner {
    uint32_t V = 0u;
    uint32_t H = 0u;
    uint32_t max_T = 32u;
    bool     is_fp8 = true;
    const uint8_t*       w_fp8 = nullptr;
    const float*         w_sc  = nullptr;
    const __nv_bfloat16* w_bf16 = nullptr;

#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    Qwen4LmHeadAffQ4 st{};
#else
    affq4::Q4Block64Weights    q4{};
    affq4::ExactStochWorkspace ws{};
    void*                      d_ws_buf = nullptr;
    affq4::StochSampleParams*  d_params = nullptr;
    uint32_t*                  d_flags  = nullptr;
    uint32_t*                  d_cnt    = nullptr;
#endif

    void init_fp8(const uint8_t* dw, const float* dsc, uint32_t V_in, uint32_t H_in, uint32_t mT, cudaStream_t stream) {
        V = V_in; H = H_in; max_T = mT; is_fp8 = true; w_fp8 = dw; w_sc = dsc; w_bf16 = nullptr;
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        TEST_ASSERT(qwen4_lm_head_affq4_init_fp8(&st, dw, dsc, V, H, 1.0f, max_T, 16384u, stream),
                    "qwen4_lm_head_affq4_init_fp8 failed");
#else
        q4.V = V; q4.H = H;
        CUDA_CHECK(cudaMalloc(&q4.codes,      affq4::q4_codes_bytes(V, H)));
        CUDA_CHECK(cudaMalloc(&q4.meta,       affq4::q4_meta_bytes(V, H)));
        CUDA_CHECK(cudaMalloc(&q4.row_err_l2, affq4::q4_err_bytes(V)));
        CUDA_CHECK(cudaMalloc(&q4.d_max_w_l2, 256u));
        const size_t ws_sz = affq4::workspace_bytes((int)max_T, 16384, V, H);
        CUDA_CHECK(cudaMalloc(&d_ws_buf, ws_sz));
        CUDA_CHECK(cudaMemsetAsync(d_ws_buf, 0, ws_sz, stream));
        TEST_ASSERT(ws.bind(d_ws_buf, ws_sz, (int)max_T, 16384, V, H), "affq4 ws.bind failed");
        CUDA_CHECK(cudaMalloc(&d_params, max_T * sizeof(affq4::StochSampleParams)));
        CUDA_CHECK(cudaMalloc(&d_flags,  max_T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt,    max_T * sizeof(uint32_t)));
        Fp8RowWeightView wv{dw, dsc, V, H, 1.0f};
        CUDA_CHECK(affq4::build_q4_from_fp8_rowscale(wv, q4, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
#endif
    }

    void init_bf16(const __nv_bfloat16* dw, uint32_t V_in, uint32_t H_in, uint32_t mT, cudaStream_t stream) {
        V = V_in; H = H_in; max_T = mT; is_fp8 = false; w_fp8 = nullptr; w_sc = nullptr; w_bf16 = dw;
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        TEST_ASSERT(qwen4_lm_head_affq4_init_bf16(&st, dw, V, H, max_T, 16384u, stream),
                    "qwen4_lm_head_affq4_init_bf16 failed");
#else
        q4.V = V; q4.H = H;
        CUDA_CHECK(cudaMalloc(&q4.codes,      affq4::q4_codes_bytes(V, H)));
        CUDA_CHECK(cudaMalloc(&q4.meta,       affq4::q4_meta_bytes(V, H)));
        CUDA_CHECK(cudaMalloc(&q4.row_err_l2, affq4::q4_err_bytes(V)));
        CUDA_CHECK(cudaMalloc(&q4.d_max_w_l2, 256u));
        const size_t ws_sz = affq4::workspace_bytes((int)max_T, 16384, V, H);
        CUDA_CHECK(cudaMalloc(&d_ws_buf, ws_sz));
        CUDA_CHECK(cudaMemsetAsync(d_ws_buf, 0, ws_sz, stream));
        TEST_ASSERT(ws.bind(d_ws_buf, ws_sz, (int)max_T, 16384, V, H), "affq4 ws.bind failed");
        CUDA_CHECK(cudaMalloc(&d_params, max_T * sizeof(affq4::StochSampleParams)));
        CUDA_CHECK(cudaMalloc(&d_flags,  max_T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_cnt,    max_T * sizeof(uint32_t)));
        Bf16WeightView wv{dw, V, H};
        CUDA_CHECK(affq4::build_q4_from_bf16(wv, q4, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
#endif
    }

    void launch_uniform(
        const float* d_x, uint32_t T, float temperature, float top_p, float min_p, uint32_t top_k,
        float* d_logits, uint32_t* d_out_flags, cudaStream_t stream)
    {
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(
                        &st, d_x, T, temperature, top_p, min_p, top_k, d_logits, stream, d_out_flags, true),
                    "qwen4_lm_head_affq4_launch_uniform failed");
#else
        std::vector<affq4::StochSampleParams> hp(T);
        for (uint32_t t = 0u; t < T; ++t) {
            hp[t].temperature = temperature;
            hp[t].top_p       = top_p;
            hp[t].min_p       = min_p;
            hp[t].top_k       = top_k;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_params, hp.data(), T * sizeof(affq4::StochSampleParams),
                                   cudaMemcpyHostToDevice, stream));
        uint32_t* fdst = d_out_flags ? d_out_flags : d_flags;
        if (is_fp8) {
            Fp8RowWeightView wv{w_fp8, w_sc, V, H, 1.0f};
            CUDA_CHECK(affq4::launch_lm_head_exact_stoch_logits(
                q4, wv, d_x, d_params, T, ws, d_logits, fdst, d_cnt, 1.0f, stream, true, -INFINITY));
            const uint32_t row_ctas = (V + 63u) / 64u;
            const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
            k_standalone_affq4_fallback_fp8<<<fb_grid, 128, 0, stream>>>(
                w_fp8, w_sc, d_x, ws.fallback_flags, d_logits, T, V, H, 1.0f);
        } else {
            Bf16WeightView wv{w_bf16, V, H};
            CUDA_CHECK(affq4::launch_lm_head_exact_stoch_logits(
                q4, wv, d_x, d_params, T, ws, d_logits, fdst, d_cnt, 1.0f, stream, true, -INFINITY));
            const uint32_t row_ctas = (V + 63u) / 64u;
            const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
            k_standalone_affq4_fallback_bf16<<<fb_grid, 128, 0, stream>>>(
                w_bf16, d_x, ws.fallback_flags, d_logits, T, V, H, 1.0f);
        }
        CUDA_CHECK(cudaGetLastError());
#endif
    }

    void launch_uniform_graph_safe(
        const float* d_x, uint32_t T, float temperature, float top_p, float min_p, uint32_t top_k,
        float* d_logits, uint32_t* d_out_flags, cudaStream_t stream)
    {
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(
                        &st, d_x, T, temperature, top_p, min_p, top_k, d_logits, stream, d_out_flags, true),
                    "qwen4_lm_head_affq4_launch_uniform failed in graph");
#else
        /* Assumes d_params was already staged before capture! */
        uint32_t* fdst = d_out_flags ? d_out_flags : d_flags;
        if (is_fp8) {
            Fp8RowWeightView wv{w_fp8, w_sc, V, H, 1.0f};
            CUDA_CHECK(affq4::launch_lm_head_exact_stoch_logits(
                q4, wv, d_x, d_params, T, ws, d_logits, fdst, d_cnt, 1.0f, stream, true, -INFINITY));
            const uint32_t row_ctas = (V + 63u) / 64u;
            const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
            k_standalone_affq4_fallback_fp8<<<fb_grid, 128, 0, stream>>>(
                w_fp8, w_sc, d_x, ws.fallback_flags, d_logits, T, V, H, 1.0f);
        } else {
            Bf16WeightView wv{w_bf16, V, H};
            CUDA_CHECK(affq4::launch_lm_head_exact_stoch_logits(
                q4, wv, d_x, d_params, T, ws, d_logits, fdst, d_cnt, 1.0f, stream, true, -INFINITY));
            const uint32_t row_ctas = (V + 63u) / 64u;
            const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
            k_standalone_affq4_fallback_bf16<<<fb_grid, 128, 0, stream>>>(
                w_bf16, d_x, ws.fallback_flags, d_logits, T, V, H, 1.0f);
        }
        CUDA_CHECK(cudaGetLastError());
#endif
    }

    const uint32_t* cand_count_dev_ptr() const {
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        return st.d_cand_count;
#else
        return d_cnt;
#endif
    }

    void destroy() {
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
        qwen4_lm_head_affq4_free(&st);
#else
        if (d_cnt)         CUDA_CHECK(cudaFree(d_cnt));
        if (d_flags)       CUDA_CHECK(cudaFree(d_flags));
        if (d_params)      CUDA_CHECK(cudaFree(d_params));
        if (d_ws_buf)      CUDA_CHECK(cudaFree(d_ws_buf));
        if (q4.d_max_w_l2) CUDA_CHECK(cudaFree(q4.d_max_w_l2));
        if (q4.row_err_l2) CUDA_CHECK(cudaFree(q4.row_err_l2));
        if (q4.meta)       CUDA_CHECK(cudaFree(q4.meta));
        if (q4.codes)      CUDA_CHECK(cudaFree(q4.codes));
        d_cnt = nullptr; d_flags = nullptr; d_params = nullptr; d_ws_buf = nullptr;
        q4 = {}; ws = {};
#endif
    }
};

static void run_affq4_topp_gate_unit_tests(
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    const Qwen4LmHeadAffQ4* st
#endif
) {
    std::printf("\n=== Stage 3C-A: AffQ4-b64 top_p-Only Gate Unit Tests ===\n");
    const float nan_f = std::numeric_limits<float>::quiet_NaN();
    const float inf_f = std::numeric_limits<float>::infinity();

#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    /* Backward-compatible 12-arg & 13-arg default top_p=1.0f calls MUST still return false for min_p=0, top_k=0! */
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true),
                "default top_p=1.0 must disable top_p-only path");
    /* Canonical top_p-only Chat/OpenAI decode: T=0.7, top_p=0.95, min_p=0, top_k=0 -> TRUE! */
    TEST_ASSERT( qwen4_lm_head_affq4_can_use(st, 1u,  0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "T=0.7 top_p=0.95 min_p=0 top_k=0 must be enabled");
    TEST_ASSERT( qwen4_lm_head_affq4_can_use(st, st->max_T, 1.0f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.90f),
                "T=max_T temp=1.0 top_p=0.90 must be enabled");
    /* Boundary & invalid top_p rejections */
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 1.0f),
                "top_p=1.0 min_p=0 top_k=0 must be rejected");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.0f),
                "top_p=0.0 must be rejected");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, -0.1f),
                "negative top_p must be rejected");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 1.05f),
                "top_p>1.0 must be rejected");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, nan_f),
                "NaN top_p must be rejected");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, inf_f),
                "Inf top_p must be rejected");
    /* Fidelity bypass gates MUST still reject even when top_p=0.95 */
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.0f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "greedy temp=0 must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, true,  false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "need_logprobs must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, true,  0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "echo must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.2f, 1.0f, false, false, 0u, true, 0.95f),
                "presence_penalty must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.1f, false, false, 0u, true, 0.95f),
                "repetition_penalty must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, true,  false, 0u, true, 0.95f),
                "logit_bias must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, true,  0u, true, 0.95f),
                "grammar_mask must bypass AffQ4");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, st->max_T + 1u, 0.7f, 0.0f, 0u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "T>max_T must bypass AffQ4");
    /* Existing min_p & top_k<=64 paths remain intact */
    TEST_ASSERT( qwen4_lm_head_affq4_can_use(st, 4u, 0.7f, 0.05f, 0u,  false, false, 0.0f, 1.0f, false, false, 0u, true, 1.0f),
                "min_p>0 must remain enabled");
    TEST_ASSERT( qwen4_lm_head_affq4_can_use(st, 4u, 0.7f, 0.0f,  20u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "top_k=20 must remain enabled");
    TEST_ASSERT(!qwen4_lm_head_affq4_can_use(st, 4u, 0.7f, 0.0f,  65u, false, false, 0.0f, 1.0f, false, false, 0u, true, 0.95f),
                "top_k>64 must remain disabled");
    std::printf("  [PASS] qwen4_lm_head_affq4_can_use(..., top_p) gate: all 19 contract checks passed\n");
#else
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false),
                "default top_p=1.0 must disable");
    TEST_ASSERT( affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false, 0.95f),
                "T=0.7 top_p=0.95 must enable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false, 1.0f),
                "top_p=1.0 must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false, 0.0f),
                "top_p=0.0 must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false, nan_f),
                "NaN top_p must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, false, inf_f),
                "Inf top_p must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.0f, 0.0f, 0u, false, false, false, false, 0.95f),
                "greedy temp=0 must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, true,  false, false, false, 0.95f),
                "logprobs must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, true,  false, false, 0.95f),
                "echo must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, true,  false, 0.95f),
                "bias/mask must disable");
    TEST_ASSERT(!affq4::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 0u, false, false, false, true,  0.95f),
                "penalties must disable");
    std::printf("  [PASS] affq4::can_use_exact_stoch_or_topk_screen(..., top_p) gate: all 11 checks passed\n");
#endif
}

struct TopPConfig {
    float temp;
    float top_p;
};

static void run_affq4_topp_certification(
    const char* name,
    uint32_t V,
    uint32_t H,
    bool is_fp8,
    const std::vector<uint32_t>& T_list,
    bool test_all_configs,
    bool test_cuda_graph)
{
    const uint32_t max_T = *std::max_element(T_list.begin(), T_list.end());
    std::printf("\n=== Stage 3C-A: AffQ4-b64 Exact 0-KL top_p-Only Certification [%s V=%u H=%u] ===\n",
                name, V, H);

    uint8_t*       d_w_fp8  = nullptr;
    float*         d_sc_f32 = nullptr;
    __nv_bfloat16* d_w_bf16 = nullptr;
    const float w_std = 0.025f;

    if (is_fp8) {
        CUDA_CHECK(cudaMalloc(&d_w_fp8,  (size_t)V * H));
        CUDA_CHECK(cudaMalloc(&d_sc_f32, (size_t)V * sizeof(float)));
        k_fill_fp8_row_weights<<<V, 256>>>(d_w_fp8, d_sc_f32, V, H, w_std, 0x3C0Au ^ V);
    } else {
        CUDA_CHECK(cudaMalloc(&d_w_bf16, (size_t)V * H * sizeof(__nv_bfloat16)));
        k_fill_bf16_weights<<<384, 256>>>(d_w_bf16, V, H, w_std, 0x3C0Bu ^ V);
    }

    float* d_x = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, (size_t)max_T * H * sizeof(float)));
    k_fill_activations_f32<<<64, 256>>>(d_x, max_T, H, 1.0f, 0x3C11u ^ H);
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Plant realistic LLM logit distributions on rows 0..max_T-1:
     *   - t % 4 == 0: Sharp peaked distribution (top-1 ~= 22.0, 4 runner-ups 19.5..16.5)
     *   - t % 4 == 1: Medium entropy distribution (top-1 ~= 20.5, 12 runner-ups 19.8..15.0)
     *   - t % 4 == 2: Multi-modal / near-tie distribution (3 close peaks ~20.0 + 16 runner-ups)
     *   - t % 4 == 3: Heavier-tail realistic distribution (top-1 ~= 18.5, 24 runner-ups 18.1..12.5) */
    const float inv_h = 1.0f / (float)H;
    auto plant = [&](uint32_t row, uint32_t tok, float target_logit, float noise, uint32_t seed) {
        if (row >= V) return;
        const float coeff = target_logit * inv_h;
        if (is_fp8) {
            k_plant_row_fp8_row_f32<<<1, 256>>>(d_w_fp8, d_sc_f32, d_x, H, row, tok, coeff, noise, seed);
        } else {
            k_plant_row_bf16_f32<<<1, 256>>>(d_w_bf16, d_x, H, row, tok, coeff, noise, seed);
        }
    };

    for (uint32_t t = 0u; t < max_T; ++t) {
        const uint32_t base_r = (V > 8192u) ? ((V - 4096u + t * 101u) % V) : ((t * 97u + 13u) % V);
        if ((t & 3u) == 0u) {
            plant(base_r, t, 22.0f, 0.004f, 10000u + t);
            for (uint32_t j = 1u; j <= 4u; ++j)
                plant((base_r + j * 19u) % V, t, 20.0f - 0.9f * (float)j, 0.004f, 11000u + t * 32u + j);
        } else if ((t & 3u) == 1u) {
            plant(base_r, t, 20.5f, 0.004f, 12000u + t);
            for (uint32_t j = 1u; j <= 12u; ++j)
                plant((base_r + j * 23u) % V, t, 19.9f - 0.42f * (float)j, 0.004f, 13000u + t * 32u + j);
        } else if ((t & 3u) == 2u) {
            plant(base_r, t, 20.2f, 0.003f, 14000u + t);
            plant((base_r + 11u) % V, t, 20.15f, 0.003f, 14100u + t);
            plant((base_r + 29u) % V, t, 20.05f, 0.003f, 14200u + t);
            for (uint32_t j = 1u; j <= 16u; ++j)
                plant((base_r + 41u + j * 17u) % V, t, 19.3f - 0.38f * (float)j, 0.004f, 15000u + t * 32u + j);
        } else {
            plant(base_r, t, 18.8f, 0.004f, 16000u + t);
            for (uint32_t j = 1u; j <= 24u; ++j)
                plant((base_r + j * 31u) % V, t, 18.4f - 0.25f * (float)j, 0.004f, 17000u + t * 64u + j);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    AffQ4Runner runner;
    if (is_fp8) runner.init_fp8(d_w_fp8, d_sc_f32, V, H, max_T, stream);
    else        runner.init_bf16(d_w_bf16, V, H, max_T, stream);

#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    if (is_fp8) run_affq4_topp_gate_unit_tests(&runner.st);
#else
    if (is_fp8) run_affq4_topp_gate_unit_tests();
#endif

    float*    d_ref_logits = nullptr;
    float*    d_out_logits = nullptr;
    uint32_t* d_out_flags  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_ref_logits, (size_t)max_T * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_logits, (size_t)max_T * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out_flags,  max_T * sizeof(uint32_t)));

    /* Compute exact reference logits once for all max_T rows */
    const dim3 ref_grid((V + 3u) / 4u, max_T);
    if (is_fp8) {
        k_ref_fp8_row_f32<<<ref_grid, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_ref_logits, max_T, V, H, 1.0f);
    } else {
        k_ref_bf16_f32<<<ref_grid, 128, 0, stream>>>(d_w_bf16, d_x, d_ref_logits, max_T, V, H, 1.0f);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref((size_t)max_T * V);
    std::vector<float> h_out((size_t)max_T * V);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_logits, (size_t)max_T * V * sizeof(float), cudaMemcpyDeviceToHost));

    const std::vector<TopPConfig> all_cfgs = {
        {0.7f, 0.95f}, {0.6f, 0.95f}, {0.8f, 0.95f},
        {1.0f, 0.95f}, {0.7f, 0.90f}, {1.0f, 0.90f},
        {0.7f, 0.80f}, {0.5f, 0.95f}, {1.2f, 0.95f}
    };
    const std::vector<TopPConfig> quick_cfgs = {
        {0.7f, 0.95f}, {1.0f, 0.95f}, {1.2f, 0.95f}
    };
    const std::vector<TopPConfig>& cfgs = test_all_configs ? all_cfgs : quick_cfgs;

    std::printf("  %-14s | %4s | %9s | %11s | %8s | %8s | %8s\n",
                "(temp, top_p)", "T", "max_KL", "max_p_err", "AvgSurv", "FB_rows", "Graph");

    for (const TopPConfig& cfg : cfgs) {
        for (uint32_t T : T_list) {
            /* Test all T sizes for canonical (0.7, 0.95) and (1.0, 0.95); for other configs test full max_T + T=1 */
            const bool full_sweep = (std::fabs(cfg.temp - 0.7f) < 1e-3f && std::fabs(cfg.top_p - 0.95f) < 1e-3f) ||
                                    (std::fabs(cfg.temp - 1.0f) < 1e-3f && std::fabs(cfg.top_p - 0.95f) < 1e-3f);
            if (!full_sweep && T != 1u && T != max_T) continue;

            CUDA_CHECK(cudaMemsetAsync(d_out_logits, 0, (size_t)T * V * sizeof(float), stream));
            CUDA_CHECK(cudaMemsetAsync(d_out_flags,  0, T * sizeof(uint32_t), stream));
            runner.launch_uniform(d_x, T, cfg.temp, cfg.top_p, 0.0f, 0u, d_out_logits, d_out_flags, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<uint32_t> h_flg(T), h_cnt(T);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out_logits, (size_t)T * V * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_flg.data(), d_out_flags,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt.data(), runner.cand_count_dev_ptr(), T * sizeof(uint32_t), cudaMemcpyDeviceToHost));

            double max_kl = 0.0, max_pe = 0.0;
            uint64_t sum_surv = 0ull;
            uint32_t cert_rows = 0u, fb_rows = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                uint32_t fin_cnt = 0u;
                verify_topp_row_exact(
                    h_ref.data() + (size_t)t * V,
                    h_out.data() + (size_t)t * V,
                    V, cfg.temp, cfg.top_p, name, t, h_flg[t], max_kl, max_pe, fin_cnt);
                if (h_flg[t] == 0u) {
                    sum_surv += (uint64_t)h_cnt[t];
                    ++cert_rows;
                } else {
                    ++fb_rows;
                }
            }

            /* Realistic LLM distributions: expect 100% certification at T<=0.7, >=90% at T=0.8 (and 0-KL always!). */
            if (cfg.temp <= 0.7f && cfg.top_p <= 0.95f) {
                TEST_ASSERT(cert_rows == T,
                            "[%s T=%u temp=%.2f top_p=%.2f] expected 100%% certified on realistic peaked logits, got %u/%u (fb=%u)",
                            name, T, cfg.temp, cfg.top_p, cert_rows, T, fb_rows);
            } else if (cfg.temp <= 0.8f && cfg.top_p <= 0.95f) {
                TEST_ASSERT(cert_rows * 10u >= T * 9u,
                            "[%s T=%u temp=%.2f top_p=%.2f] expected >=90%% certified on realistic logits, got %u/%u (fb=%u)",
                            name, T, cfg.temp, cfg.top_p, cert_rows, T, fb_rows);
            }

            const char* graph_str = "skip";
            if (test_cuda_graph && std::fabs(cfg.temp - 0.7f) < 1e-3f && std::fabs(cfg.top_p - 0.95f) < 1e-3f) {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
                runner.launch_uniform_graph_safe(d_x, T, cfg.temp, cfg.top_p, 0.0f, 0u, d_out_logits, d_out_flags, stream);
                CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

                CUDA_CHECK(cudaMemsetAsync(d_out_logits, 0, (size_t)T * V * sizeof(float), stream));
                CUDA_CHECK(cudaMemsetAsync(d_out_flags,  0xFF, T * sizeof(uint32_t), stream));
                CUDA_CHECK(cudaGraphLaunch(exec, stream));
                CUDA_CHECK(cudaStreamSynchronize(stream));

                std::vector<float>    g_out((size_t)T * V);
                std::vector<uint32_t> g_flg(T);
                CUDA_CHECK(cudaMemcpy(g_out.data(), d_out_logits, (size_t)T * V * sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(g_flg.data(), d_out_flags,  T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                TEST_ASSERT(std::memcmp(g_out.data(), h_out.data(), (size_t)T * V * sizeof(float)) == 0,
                            "[%s T=%u] Graph top_p logits mismatch vs eager", name, T);
                TEST_ASSERT(std::memcmp(g_flg.data(), h_flg.data(), T * sizeof(uint32_t)) == 0,
                            "[%s T=%u] Graph top_p flags mismatch vs eager", name, T);
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(graph));
                graph_str = "exact";
            }

            const double avg_surv = (cert_rows > 0u) ? ((double)sum_surv / (double)cert_rows) : 0.0;
            char cfg_buf[32];
            std::snprintf(cfg_buf, sizeof(cfg_buf), "(%.1f, %.2f)", cfg.temp, cfg.top_p);
            std::printf("  %-14s | %4u | %.7f | %.9f | %8.1f | %3u/%-4u | %8s\n",
                        cfg_buf, T, max_kl, max_pe, avg_surv, fb_rows, T, graph_str);
        }
    }

    /* Exact top_k > 0 && min_p == 0 certification (exercises k_q4_topk_seed_ctas in both normal & --sanitizer modes!) */
    {
        const uint32_t Ttk = std::min<uint32_t>(max_T, 4u);
        const uint32_t tk  = 20u;
        CUDA_CHECK(cudaMemsetAsync(d_out_logits, 0, (size_t)Ttk * V * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_flags,  0, Ttk * sizeof(uint32_t), stream));
        runner.launch_uniform(d_x, Ttk, 0.8f, 0.95f, 0.0f, tk, d_out_logits, d_out_flags, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> tk_flg(Ttk);
        CUDA_CHECK(cudaMemcpy(h_out.data(),  d_out_logits, (size_t)Ttk * V * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(tk_flg.data(), d_out_flags,  Ttk * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0u; t < Ttk; ++t) {
            const float* rr = h_ref.data() + (size_t)t * V;
            const float* oo = h_out.data() + (size_t)t * V;
            std::vector<std::pair<float, int32_t>> ref_top(V);
            for (uint32_t v = 0u; v < V; ++v) {
                ref_top[v] = {rr[v], -(int32_t)v};
                if (std::isfinite(oo[v])) {
                    TEST_ASSERT(oo[v] == rr[v], "[%s TopK row=%u v=%u] logit mismatch: %.8f vs %.8f",
                                name, t, v, oo[v], rr[v]);
                } else {
                    TEST_ASSERT(std::isinf(oo[v]) && oo[v] < 0.0f && tk_flg[t] == 0u,
                                "[%s TopK row=%u v=%u] unexpected non-finite %.6g (flag=0x%x)",
                                name, t, v, oo[v], tk_flg[t]);
                }
            }
            std::nth_element(ref_top.begin(), ref_top.begin() + tk, ref_top.end(),
                             [](const auto& a, const auto& b) { return a > b; });
            for (uint32_t k = 0u; k < tk; ++k) {
                const uint32_t vid = (uint32_t)(-ref_top[k].second);
                TEST_ASSERT(std::isfinite(oo[vid]) && oo[vid] == rr[vid],
                            "[%s TopK row=%u] missing exact top-%u token %u (out=%.6g ref=%.6g flag=0x%x)",
                            name, t, tk, vid, oo[vid], rr[vid], tk_flg[t]);
            }
        }
        std::printf("  [PASS] Exact top_k=%u (min_p=0, k_q4_topk_seed_ctas) T=%u: all top-%u logits bit-exact\n",
                    tk, Ttk, tk);
    }

    /* Heterogeneous mixed-batch test: top_p-only + min_p>0 + top_k=20 in ONE call (both full & --sanitizer modes)! */
#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    if (max_T >= 4u) {
        const uint32_t Tm = 4u;
        Qwen4AffQ4RowParams h_mp[4]{};
        h_mp[0].temperature = 0.7f; h_mp[0].top_p = 0.95f; h_mp[0].min_p = 0.0f;  h_mp[0].top_k = 0u;  /* top_p-only */
        h_mp[1].temperature = 0.7f; h_mp[1].top_p = 1.00f; h_mp[1].min_p = 0.05f; h_mp[1].top_k = 0u;  /* min_p */
        h_mp[2].temperature = 0.8f; h_mp[2].top_p = 0.95f; h_mp[2].min_p = 0.0f;  h_mp[2].top_k = 20u; /* top_k */
        h_mp[3].temperature = 1.0f; h_mp[3].top_p = 0.90f; h_mp[3].min_p = 0.0f;  h_mp[3].top_k = 0u;  /* top_p-only */

        Qwen4AffQ4RowParams* d_mp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_mp, Tm * sizeof(Qwen4AffQ4RowParams)));
        CUDA_CHECK(cudaMemcpyAsync(d_mp, h_mp, Tm * sizeof(Qwen4AffQ4RowParams), cudaMemcpyHostToDevice, stream));
        TEST_ASSERT(qwen4_lm_head_affq4_reset_stats(&runner.st, stream), "reset_stats failed");
        TEST_ASSERT(qwen4_lm_head_affq4_launch(&runner.st, d_x, d_mp, Tm, d_out_logits, stream, d_out_flags, true),
                    "mixed-batch affq4_launch failed");
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> m_flg(Tm);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out_logits, (size_t)Tm * V * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(m_flg.data(), d_out_flags,  Tm * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        double mk = 0.0, mp_err = 0.0;
        uint32_t fc = 0u;
        verify_topp_row_exact(h_ref.data() + 0u * V, h_out.data() + 0u * V, V, 0.7f, 0.95f, "MixedRow0", 0u, m_flg[0], mk, mp_err, fc);
        verify_topp_row_exact(h_ref.data() + 3u * V, h_out.data() + 3u * V, V, 1.0f, 0.90f, "MixedRow3", 3u, m_flg[3], mk, mp_err, fc);

        Qwen4LmHeadAffQ4Stats stats{};
        TEST_ASSERT(qwen4_lm_head_affq4_read_stats(&runner.st, &stats, stream), "read_stats failed");
        TEST_ASSERT(stats.total_rows == Tm, "expected total_rows=%u got %llu", Tm, (unsigned long long)stats.total_rows);
        CUDA_CHECK(cudaFree(d_mp));
        std::printf("  [PASS] Mixed-batch heterogeneous launch (top_p + min_p + top_k): max_KL=%.7f stats(rows=%llu surv=%llu fb=%llu)\n",
                    mk, (unsigned long long)stats.total_rows, (unsigned long long)stats.total_survivors, (unsigned long long)stats.fallback_rows);
    }
#endif

    /* Adversarial flat / heavy-tail / boundary-cert fallback certification:
     * Row 0: pure flat random noise (triggers kFlagOverflow / kFlagSamplerOverflow)
     * Rows 1..3: moderate peaks (12.5, 13.8, 15.0) calibrated so n_cand <= 1024 while pruned_mass_ub
     *            violates the top_p certificate -> explicitly triggers kFlagTopPCertFail (0x10)!
     * On-device exact fallback MUST overwrite all flagged rows and yield max_KL = 0.0000000! */
    {
        const uint32_t Ta = std::min<uint32_t>(max_T, 4u);
        if (is_fp8) {
            k_fill_fp8_row_weights<<<V, 256, 0, stream>>>(d_w_fp8, d_sc_f32, V, H, w_std, 0xDEAD1u ^ V);
        } else {
            k_fill_bf16_weights<<<384, 256, 0, stream>>>(d_w_bf16, V, H, w_std, 0xDEAD2u ^ V);
        }
        /* Plant boundary-margin peaks on rows 1..Ta-1: z0=18.0 (tau ~= 9.6 => n_cand << 1024, no 0x8),
         * z1=z0-gap (w1/w0 ~= 0.045..0.052 => cut0=0 with acc=1.0 just above 0.95*Z_S), plus 64 pruned
         * sub-threshold rows at z=7.5 (UB < tau) so z_pruned_ub pushes 0.95*(Z_S + z_pruned_ub) > 1.0
         * -> deterministically triggers kFlagTopPCertFail (0x10)! */
        const float gap_vals[3] = {2.065f, 2.09f, 2.13f};
        for (uint32_t t = 1u; t < Ta; ++t) {
            const uint32_t r0 = (256u + t * 137u) % V;
            const uint32_t r1 = (r0 + 71u) % V;
            plant(r0, t, 18.0f,                 0.0f, 88000u + t);
            plant(r1, t, 18.0f - gap_vals[t-1], 0.0f, 88100u + t);
            for (uint32_t j = 0u; j < 256u; ++j) {
                plant((r0 + 193u + j * 29u) % V, t, 8.0f, 0.002f, 89000u + t * 512u + j);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Rebuild AffQ4 table for adversarial weights */
        runner.destroy();
        if (is_fp8) runner.init_fp8(d_w_fp8, d_sc_f32, V, H, max_T, stream);
        else        runner.init_bf16(d_w_bf16, V, H, max_T, stream);

        const dim3 adv_grid((V + 3u) / 4u, Ta);
        if (is_fp8) {
            k_ref_fp8_row_f32<<<adv_grid, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_ref_logits, Ta, V, H, 1.0f);
        } else {
            k_ref_bf16_f32<<<adv_grid, 128, 0, stream>>>(d_w_bf16, d_x, d_ref_logits, Ta, V, H, 1.0f);
        }
        CUDA_CHECK(cudaMemsetAsync(d_out_logits, 0, (size_t)Ta * V * sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(d_out_flags,  0, Ta * sizeof(uint32_t), stream));
        runner.launch_uniform(d_x, Ta, 0.7f, 0.95f, 0.0f, 0u, d_out_logits, d_out_flags, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> a_flg(Ta);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref_logits, (size_t)Ta * V * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out_logits, (size_t)Ta * V * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(a_flg.data(), d_out_flags,  Ta * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        double adv_kl = 0.0, adv_pe = 0.0;
        uint32_t fb_triggered = 0u;
        uint32_t flag_or = 0u;
        for (uint32_t t = 0u; t < Ta; ++t) {
            uint32_t fin_cnt = 0u;
            verify_topp_row_exact(
                h_ref.data() + (size_t)t * V,
                h_out.data() + (size_t)t * V,
                V, 0.7f, 0.95f, "Adversarial", t, a_flg[t], adv_kl, adv_pe, fin_cnt);
            if (a_flg[t] != 0u) {
                ++fb_triggered;
                flag_or |= a_flg[t];
                TEST_ASSERT(fin_cnt == V, "fallback row %u must overwrite all %u logits, got %u", t, V, fin_cnt);
            }
        }
        TEST_ASSERT(fb_triggered >= 1u,
                    "[%s] adversarial flat/heavy-tail rows MUST trigger fallback!", name);
        if (Ta >= 4u) {
            TEST_ASSERT((flag_or & 0x10u) != 0u,
                        "[%s] expected kFlagTopPCertFail (0x10) on moderate-peak adversarial rows, got flags_or=0x%x",
                        name, flag_or);
        }
        std::printf("  [PASS] Adversarial flat + kFlagTopPCertFail fallback: triggered=%u/%u flags_or=0x%x | post-fallback max_KL=%.7f\n",
                    fb_triggered, Ta, flag_or, adv_kl);
    }

    runner.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_out_flags));
    CUDA_CHECK(cudaFree(d_out_logits));
    CUDA_CHECK(cudaFree(d_ref_logits));
    CUDA_CHECK(cudaFree(d_x));
    if (d_w_fp8)  CUDA_CHECK(cudaFree(d_w_fp8));
    if (d_sc_f32) CUDA_CHECK(cudaFree(d_sc_f32));
    if (d_w_bf16) CUDA_CHECK(cudaFree(d_w_bf16));
}

static void run_affq4_topp_benchmark(uint32_t V = 248320u, uint32_t H = 2048u) {
    const uint32_t max_T = 32u;
    const std::vector<uint32_t> T_list = {1u, 4u, 8u, 16u, 24u, 32u};
    const float temp  = 0.7f;
    const float top_p = 0.95f;

    uint8_t* d_w_fp8  = nullptr;
    float*   d_sc_f32 = nullptr;
    float*   d_x      = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w_fp8,  (size_t)V * H));
    CUDA_CHECK(cudaMalloc(&d_sc_f32, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x,      (size_t)max_T * H * sizeof(float)));
    k_fill_fp8_row_weights<<<V, 256>>>(d_w_fp8, d_sc_f32, V, H, 0.025f, 0xB3C1u);
    k_fill_activations_f32<<<64, 256>>>(d_x, max_T, H, 1.0f, 0xB3C2u);

    /* Plant realistic Qwen4 LLM distributions (~15..45 certified top_p survivors) */
    const float inv_h = 1.0f / (float)H;
    for (uint32_t t = 0u; t < max_T; ++t) {
        const uint32_t r0 = (12000u + t * 1997u) % V;
        k_plant_row_fp8_row_f32<<<1, 256>>>(d_w_fp8, d_sc_f32, d_x, H, r0, t, 21.0f * inv_h, 0.004f, 50000u + t);
        for (uint32_t j = 1u; j <= 16u; ++j) {
            k_plant_row_fp8_row_f32<<<1, 256>>>(
                d_w_fp8, d_sc_f32, d_x, H, (r0 + j * 37u) % V, t, (20.2f - 0.40f * (float)j) * inv_h,
                0.004f, 51000u + t * 32u + j);
        }
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    AffQ4Runner runner;
    runner.init_fp8(d_w_fp8, d_sc_f32, V, H, max_T, stream);

    float*    d_logits = nullptr;
    uint32_t* d_flags  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)max_T * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flags,  max_T * sizeof(uint32_t)));

    const uint32_t flush_n = 8u * 1024u * 1024u;
    uint32_t* d_flush = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, (size_t)flush_n * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 1, (size_t)flush_n * sizeof(uint32_t)));

    std::printf("\n=== Stage 3C-A: GB10 L2-Cold top_p-Only AffQ4-b64 vs FP8_ROW LM-Head (V=%u, H=%u, T=%.1f, top_p=%.2f) ===\n",
                V, H, temp, top_p);
    std::printf("  %3s | %11s | %11s | %11s | %8s | %8s | %7s\n",
                "T", "AffQ4 Eager", "AffQ4 Graph", "FP8 1-Pass", "Speedup", "AvgSurv", "FB%");

    for (uint32_t T : T_list) {
        /* Prime params (needed for standalone graph mode) + verify zero fallback */
        runner.launch_uniform(d_x, T, temp, top_p, 0.0f, 0u, d_logits, d_flags, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> h_cnt(T), h_flg(T);
        CUDA_CHECK(cudaMemcpy(h_cnt.data(), runner.cand_count_dev_ptr(), T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_flg.data(), d_flags, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        double avg_surv = 0.0;
        uint32_t fb_cnt = 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            avg_surv += (double)h_cnt[t];
            if (h_flg[t] != 0u) ++fb_cnt;
        }
        avg_surv /= (double)T;

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        runner.launch_uniform_graph_safe(d_x, T, temp, top_p, 0.0f, 0u, d_logits, d_flags, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        for (int w = 0; w < 3; ++w) {
            runner.launch_uniform_graph_safe(d_x, T, temp, top_p, 0.0f, 0u, d_logits, d_flags, stream);
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        constexpr int ITERS = 15;
        auto measure_us = [&](auto&& fn) -> double {
            std::vector<float> times;
            times.reserve(ITERS);
            for (int it = 0; it < ITERS; ++it) {
                k_l2_flush<<<192, 256, 0, stream>>>(d_flush, flush_n);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                fn();
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms * 1000.0f);
            }
            std::sort(times.begin(), times.end());
            return (double)times[ITERS / 2];
        };

        const double eager_us = measure_us([&]() {
            runner.launch_uniform_graph_safe(d_x, T, temp, top_p, 0.0f, 0u, d_logits, d_flags, stream);
        });
        const double graph_us = measure_us([&]() {
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
        });
        const double fp8_us = measure_us([&]() {
            if      (T == 1u)  k_bench_fp8_row_1pass_f32<1> <<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
            else if (T == 4u)  k_bench_fp8_row_1pass_f32<4> <<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
            else if (T == 8u)  k_bench_fp8_row_1pass_f32<8> <<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
            else if (T == 16u) k_bench_fp8_row_1pass_f32<16><<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
            else if (T == 24u) k_bench_fp8_row_1pass_f32<24><<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
            else               k_bench_fp8_row_1pass_f32<32><<<192, 128, 0, stream>>>(d_w_fp8, d_sc_f32, d_x, d_logits, V, H);
        });

        const double speedup = fp8_us / graph_us;
        std::printf("  %3u | %8.1f us | %8.1f us | %8.1f us | %7.2fx | %8.1f | %6.1f%%\n",
                    T, eager_us, graph_us, fp8_us, speedup, avg_surv, 100.0 * (double)fb_cnt / (double)T);

        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));
    }

    runner.destroy();
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_flush));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_sc_f32));
    CUDA_CHECK(cudaFree(d_w_fp8));
}

int main(int argc, char** argv) {
    bool sanitizer_mode    = false;
    bool parity_only       = false;
    bool bench_only        = false;
#ifndef TEST_QWEN4_AFFQ4_WRAPPER
    bool affq4_only        = false;
#endif
    bool affq4_parity_only = false;
    bool affq4_bench_only  = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0)               sanitizer_mode    = true;
        else if (std::strcmp(argv[i], "--parity-only") == 0)        parity_only       = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0)         bench_only        = true;
#ifndef TEST_QWEN4_AFFQ4_WRAPPER
        else if (std::strcmp(argv[i], "--affq4-only") == 0)         affq4_only        = true;
#endif
        else if (std::strcmp(argv[i], "--affq4-parity-only") == 0)  affq4_parity_only = true;
        else if (std::strcmp(argv[i], "--affq4-bench-only") == 0)   affq4_bench_only  = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double)prop.l2CacheSize / (1024.0 * 1024.0));

#ifdef TEST_QWEN4_AFFQ4_WRAPPER
    if (sanitizer_mode) {
        std::printf("\n=== Qwen4 AffQ4-b64 Wrapper Compute-Sanitizer Mode (< 150 MiB UMA) ===\n");
        run_affq4_topp_certification("San-Qwen4-FP8",  16384u, 2048u, true,  {1u, 4u, 8u}, false, true);
        run_affq4_topp_certification("San-Qwen4-BF16", 16384u, 2048u, false, {1u, 4u},     false, true);
        std::printf("\nALL QWEN4 AFFQ4 WRAPPER SANITIZER TESTS PASSED.\n");
        return 0;
    }
    if (!bench_only && !affq4_bench_only) {
        run_affq4_topp_certification("Qwen4-FP8-Row", 248320u, 2048u, true,  {1u, 4u, 8u, 16u, 24u, 32u}, true,  true);
        run_affq4_topp_certification("Qwen4-BF16",     65536u, 2048u, false, {1u, 4u, 8u, 16u, 24u, 32u}, true,  true);
    }
    if (!parity_only && !affq4_parity_only) {
        run_affq4_topp_benchmark(248320u, 2048u);
    }
    std::printf("\nALL QWEN4 AFFQ4 WRAPPER TESTS COMPLETED SUCCESSFULLY.\n");
    return 0;
#else
    if (sanitizer_mode) {
        std::printf("\n=== Compute-Sanitizer Synthetic Mode (< 150 MiB UMA) ===\n");
        run_shape_parity<__nv_bfloat16>({"San-BF16",  16384u, 2048u, 0, 1.0f, 30.0f}, {1u, 4u, 8u}, 1024u, true);
        run_shape_parity<__half>       ({"San-BF16h", 16384u, 2048u, 0, 0.196116f, 0.0f}, {1u, 4u}, 1024u, true);
        run_shape_parity<__nv_bfloat16>({"San-MXFP8", 16384u, 2048u, 1, 1.0f, 0.0f},  {1u, 4u, 8u}, 1024u, true);
        run_shape_parity<__nv_bfloat16>({"San-FP8R",  16384u, 2048u, 2, 1.0f, 0.0f},  {1u, 4u, 8u}, 1024u, true);
        run_edge_case_tests();
        run_affq4_topp_certification("San-AffQ4-FP8",  16384u, 2048u, true,  {1u, 4u, 8u}, false, true);
        run_affq4_topp_certification("San-AffQ4-BF16", 16384u, 2048u, false, {1u, 4u},     false, true);
        std::printf("\nALL SANITIZER TESTS PASSED.\n");
        return 0;
    }

    if (affq4_only || affq4_parity_only || affq4_bench_only) {
        if (!affq4_bench_only) {
            run_affq4_topp_certification("Qwen4-FP8-Row", 248320u, 2048u, true,  {1u, 4u, 8u, 16u, 24u, 32u}, true, true);
            run_affq4_topp_certification("Qwen4-BF16",     65536u, 2048u, false, {1u, 4u, 8u, 16u, 24u, 32u}, true, true);
        }
        if (!affq4_parity_only) {
            run_affq4_topp_benchmark(248320u, 2048u);
        }
        std::printf("\nALL AFFQ4 TESTS COMPLETED SUCCESSFULLY.\n");
        return 0;
    }

    if (!bench_only) {
        std::printf("\n=== Full Real-Shape Exact Parity & CUDA Graph Suite ===\n");
        /* M5: V=262144, H=3072 (MXFP8 Group-32 & BF16) */
        run_shape_parity<__nv_bfloat16>({"M5-MXFP8-G32", 262144u, 3072u, 1, 1.0f, 0.0f},  {1u, 4u, 8u, 16u}, 2048u, true);
        run_shape_parity<__nv_bfloat16>({"M5-BF16",      262144u, 3072u, 0, 1.0f, 0.0f},  {1u, 4u, 8u, 16u}, 2048u, true);
        /* Qwen4: V=248320, H=2048 (FP8 row-scale & BF16) */
        run_shape_parity<__nv_bfloat16>({"Qwen4-FP8-Row", 248320u, 2048u, 2, 1.0f, 0.0f}, {1u, 4u, 8u, 16u}, 2048u, true);
        run_shape_parity<__half>       ({"Qwen4-BF16",    248320u, 2048u, 0, 0.196116f, 0.0f}, {1u, 4u, 8u, 16u}, 2048u, true);
        /* Inkling-2: V=256000, H=2048 (BF16 + softcapping=30.0) */
        run_shape_parity<__nv_bfloat16>({"Inkling2-BF16", 256000u, 2048u, 0, 1.0f, 30.0f}, {1u, 4u, 8u, 16u}, 2048u, true);

        run_edge_case_tests();

        run_affq4_topp_certification("Qwen4-FP8-Row", 248320u, 2048u, true,  {1u, 4u, 8u, 16u, 24u, 32u}, true, true);
        run_affq4_topp_certification("Qwen4-BF16",     65536u, 2048u, false, {1u, 4u, 8u, 16u, 24u, 32u}, true, true);
    }

    if (!parity_only) {
        std::printf("\n=== GB10 L2-Cold Performance Benchmark (Steady-State Median of 15) ===\n");
        run_shape_benchmark({"M5-MXFP8-G32",  262144u, 3072u, 1, 1.0f, 0.0f});
        run_shape_benchmark({"M5-BF16",       262144u, 3072u, 0, 1.0f, 0.0f});
        run_shape_benchmark({"Qwen4-FP8-Row", 248320u, 2048u, 2, 1.0f, 0.0f});
        run_shape_benchmark({"Qwen4-BF16",    248320u, 2048u, 0, 1.0f, 0.0f});
        run_shape_benchmark({"Inkling2-BF16", 256000u, 2048u, 0, 1.0f, 30.0f});
        run_affq4_topp_benchmark(248320u, 2048u);
    }

    std::printf("\nALL TESTS COMPLETED SUCCESSFULLY.\n");
    return 0;
#endif
}
