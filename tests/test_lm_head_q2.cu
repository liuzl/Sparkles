/*
 * Standalone synthetic GPU parity, CUDA-Graph, sanitizer, and GB10 benchmark suite
 * for Shared Exact 2-Stage Greedy Target lm_head (src/core/lm_head_q2.cuh).
 *
 * Build:
 *   nvcc -O3 -std=c++17 -arch=sm_121a --use_fast_math -Isrc -rdc=false \
 *        tests/test_lm_head_q2.cu -o /tmp/test_lm_head_q2
 *
 * Modes:
 *   (default)     : Full parity (M5, Qwen4, Inkling-2) + CUDA Graph + overflow/ambiguity + GB10 bench
 *   --sanitizer   : Fast < 150 MiB parity + CUDA Graph + edge-cases for 4-tool compute-sanitizer
 *   --parity-only : Full real-shape parity + CUDA Graph + overflow/ambiguity (no benchmark)
 *   --bench-only  : GB10 L2-cold benchmark table across M5, Qwen4, Inkling-2 (T=1,4,8,16)
 */

#include "core/lm_head_q2.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>

using namespace sparkles::sm121;
using namespace sparkles::sm121::lm_head_q2;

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

__global__ void k_l2_flush(uint32_t* __restrict__ buf, uint32_t n) {
    uint32_t acc = 0u;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        acc += buf[i];
    }
    if (acc == 0xdeadbeefu) buf[0] = acc;
}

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

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool parity_only    = false;
    bool bench_only     = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0)   sanitizer_mode = true;
        else if (std::strcmp(argv[i], "--parity-only") == 0) parity_only = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0)  bench_only = true;
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, L2 %.1f MiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                (double)prop.l2CacheSize / (1024.0 * 1024.0));

    if (sanitizer_mode) {
        std::printf("\n=== Compute-Sanitizer Synthetic Mode (< 150 MiB UMA) ===\n");
        run_shape_parity<__nv_bfloat16>({"San-BF16",  16384u, 2048u, 0, 1.0f, 30.0f}, {1u, 4u, 8u}, 1024u, true);
        run_shape_parity<__half>       ({"San-BF16h", 16384u, 2048u, 0, 0.196116f, 0.0f}, {1u, 4u}, 1024u, true);
        run_shape_parity<__nv_bfloat16>({"San-MXFP8", 16384u, 2048u, 1, 1.0f, 0.0f},  {1u, 4u, 8u}, 1024u, true);
        run_shape_parity<__nv_bfloat16>({"San-FP8R",  16384u, 2048u, 2, 1.0f, 0.0f},  {1u, 4u, 8u}, 1024u, true);
        run_edge_case_tests();
        std::printf("\nALL SANITIZER TESTS PASSED.\n");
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
    }

    if (!parity_only) {
        std::printf("\n=== GB10 L2-Cold Performance Benchmark (Steady-State Median of 15) ===\n");
        run_shape_benchmark({"M5-MXFP8-G32",  262144u, 3072u, 1, 1.0f, 0.0f});
        run_shape_benchmark({"M5-BF16",       262144u, 3072u, 0, 1.0f, 0.0f});
        run_shape_benchmark({"Qwen4-FP8-Row", 248320u, 2048u, 2, 1.0f, 0.0f});
        run_shape_benchmark({"Qwen4-BF16",    248320u, 2048u, 0, 1.0f, 0.0f});
        run_shape_benchmark({"Inkling2-BF16", 256000u, 2048u, 0, 1.0f, 30.0f});
    }

    std::printf("\nALL TESTS COMPLETED SUCCESSFULLY.\n");
    return 0;
}
