/*
 * Standalone GPU Parity, Sanitizer & GB10 Benchmark Suite for
 * `src/core/sm121_nvfp4_prefill.cuh` (SM121 Native 2-Term NVFP4 OMMA.SF.16864
 * Early-TMA Dense Prefill GEMM + Quant-Once Grouped MoE Prefill).
 *
 * Build (zero warnings, zero -lcuda):
 *   nvcc -O3 -std=c++17 -gencode arch=compute_121a,code=sm_121a --use_fast_math -Isrc -rdc=false \
 *        tests/test_sm121_nvfp4_prefill.cu -o /tmp/test_sm121_nvfp4_prefill
 *
 * Usage:
 *   /tmp/test_sm121_nvfp4_prefill              # full parity + GB10 benchmark
 *   /tmp/test_sm121_nvfp4_prefill --sanitizer  # compact <256 MiB full-coverage sweep for 4-tool compute-sanitizer
 *   /tmp/test_sm121_nvfp4_prefill --parity     # numerical parity only
 *   /tmp/test_sm121_nvfp4_prefill --bench      # GB10 benchmarks only
 */

#include "core/sm121_nvfp4_prefill.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace sparkles::sm121;
using namespace sparkles::sm121::nvfp4_prefill;

#define CUDA_CHECK(...)                                                                            \
    do {                                                                                           \
        cudaError_t _e = (__VA_ARGS__);                                                            \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_e));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

/* Deterministic fast hash PRNG on device for synthetic data generation (<1 ms). */
__device__ __forceinline__ float hash_to_unit_f32(uint64_t idx, uint64_t seed) {
    uint64_t x = idx * 0x9E3779B97F4A7C15ull ^ seed;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    x = x ^ (x >> 31);
    /* Approximate zero-mean bounded normal via sum of 4 uniforms in [-0.5, 0.5] */
    const float u0 = (static_cast<float>(x & 0xFFFFu) / 65535.0f) - 0.5f;
    const float u1 = (static_cast<float>((x >> 16) & 0xFFFFu) / 65535.0f) - 0.5f;
    const float u2 = (static_cast<float>((x >> 32) & 0xFFFFu) / 65535.0f) - 0.5f;
    const float u3 = (static_cast<float>((x >> 48) & 0xFFFFu) / 65535.0f) - 0.5f;
    return (u0 + u1 + u2 + u3); /* std ~ 0.577, range [-2, 2] */
}

__global__ void k_fill_bf16_random(__nv_bfloat16* dst, size_t n, float scale, uint64_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(hash_to_unit_f32(i, seed) * scale);
    }
}

__global__ void k_fill_f32_positive(float* dst, uint32_t n, float lo, float hi, uint64_t seed) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint64_t x = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ull ^ seed;
        x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        const float u = static_cast<float>((x >> 40) & 0xFFFFFFu) / 16777215.0f;
        dst[i] = lo + (hi - lo) * u;
    }
}

/* Fill valid packed E2M1 NVFP4 weights [total_rows, K/2] and block-16 UE4M3 scales
 * in either LinearRowMajor or Swizzled128x4 layout (exact Q4GB10 / Inkling-2 format!). */
template <WeightScaleLayout ScaleLayout>
__global__ void k_fill_nvfp4_weights(
    uint8_t* w_data,
    uint8_t* w_scale,
    uint32_t E,
    uint32_t N,
    uint32_t K,
    uint64_t seed)
{
    const uint32_t n_blk16 = K >> 4;
    const size_t   total_blocks = static_cast<size_t>(E) * N * n_blk16;
    const size_t   idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_blocks) return;

    const uint32_t j   = static_cast<uint32_t>(idx % n_blk16);
    const size_t   rem = idx / n_blk16;
    const uint32_t r   = static_cast<uint32_t>(rem % N);
    const uint32_t e   = static_cast<uint32_t>(rem / N);

    /* Generate 16 synthetic FP32 weights, quantize to exact E2M1 + UE4M3 block scale. */
    float vals[16];
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const float v = hash_to_unit_f32(idx * 16ull + static_cast<uint64_t>(i), seed);
        vals[i] = v;
        bmax = fmaxf(bmax, fabsf(v));
    }
    /* UE4M3 scale in reasonable positive range [0.0625, 4.0] */
    uint8_t sf = detail::f32_to_ue4m3_fast(fmaxf(bmax * (1.0f / 6.0f), 0.0625f));
    if (sf == 0u) sf = 1u;
    const float inv_s = fast_rcp_f32(e4m3_to_f32(sf));

    uint2 q;
    q.x = detail::f32x8_to_e2m1x8(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s,
                                  vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s);
    q.y = detail::f32x8_to_e2m1x8(vals[8] * inv_s, vals[9] * inv_s, vals[10] * inv_s, vals[11] * inv_s,
                                  vals[12] * inv_s, vals[13] * inv_s, vals[14] * inv_s, vals[15] * inv_s);

    const size_t data_off = (static_cast<size_t>(e) * N + r) * (K >> 1) + static_cast<size_t>(j) * 8u;
    *reinterpret_cast<uint2*>(w_data + data_off) = q;

    if constexpr (ScaleLayout == WeightScaleLayout::LinearRowMajor) {
        const size_t sc_off = (static_cast<size_t>(e) * N + r) * n_blk16 + j;
        w_scale[sc_off] = sf;
    } else {
        const size_t exp_sc_stride = static_cast<size_t>(N) * n_blk16;
        const uint64_t sc_off = static_cast<uint64_t>(e) * exp_sc_stride +
                                swizzled_128x4_scale_offset(r, j, n_blk16);
        w_scale[sc_off] = sf;
    }
}

/* Generate balanced synthetic top-k routing indices (unique per token) and normalized weights. */
__global__ void k_fill_topk_routing(
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t M,
    uint32_t top_k,
    uint32_t E,
    uint64_t seed)
{
    const uint32_t tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= M) return;

    uint64_t st = static_cast<uint64_t>(tok) * 0x9E3779B97F4A7C15ull ^ seed;
    const uint32_t base = static_cast<uint32_t>((st >> 16) % E);
    const uint32_t step = static_cast<uint32_t>((((st >> 32) % (E - 1u)) | 1u) % E);
    const uint32_t stride = (step == 0u) ? 1u : step;

    float sum = 0.0f;
    for (uint32_t k = 0u; k < top_k; ++k) {
        uint32_t e = (base + k * stride) % E;
        /* Guarantee uniqueness within the token */
        bool dup = true;
        while (dup) {
            dup = false;
            for (uint32_t p = 0u; p < k; ++p) {
                if (topk_ids[tok * top_k + p] == static_cast<int32_t>(e)) {
                    e = (e + 1u) % E;
                    dup = true;
                    break;
                }
            }
        }
        topk_ids[tok * top_k + k] = static_cast<int32_t>(e);
        st = (st ^ (st >> 27)) * 0x94D049BB133111EBull;
        const float w = 0.25f + static_cast<float>((st >> 40) & 0xFFFFu) / 65535.0f;
        topk_weights[tok * top_k + k] = w;
        sum += w;
    }
    const float inv = 1.0f / sum;
    for (uint32_t k = 0u; k < top_k; ++k) {
        topk_weights[tok * top_k + k] *= inv;
    }
}

/* ============================================================================
 * Exact FP32 Dequantized Reference Kernels (GPU-accelerated for fast M=8192 parity!)
 * ============================================================================ */

template <WeightScaleLayout ScaleLayout>
__device__ __forceinline__ float ref_dequant_dot_bf16_nvfp4(
    const __nv_bfloat16* x_row,
    const uint8_t* w_row,
    const uint8_t* w_scale_exp,
    uint32_t r,
    uint32_t K)
{
    const uint32_t n_blk16 = K >> 4;
    float acc = 0.0f;
    for (uint32_t j = 0u; j < n_blk16; ++j) {
        const uint8_t sf_b = (ScaleLayout == WeightScaleLayout::LinearRowMajor)
                                 ? w_scale_exp[static_cast<size_t>(r) * n_blk16 + j]
                                 : w_scale_exp[swizzled_128x4_scale_offset(r, j, n_blk16)];
        const float sf = e4m3_to_f32(sf_b);
        const uint8_t* wp = w_row + static_cast<size_t>(j) * 8u;
        const __nv_bfloat16* xp = x_row + static_cast<size_t>(j) * 16u;
        float blk = 0.0f;
        #pragma unroll
        for (uint32_t b = 0u; b < 8u; ++b) {
            const float2 wf = fp4x2_to_f32x2(wp[b]);
            blk = fmaf(wf.x, __bfloat162float(xp[2u * b + 0u]), blk);
            blk = fmaf(wf.y, __bfloat162float(xp[2u * b + 1u]), blk);
        }
        acc = fmaf(blk, sf, acc);
    }
    return acc;
}

template <WeightScaleLayout ScaleLayout>
__global__ void k_ref_dense_f32(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    const float* __restrict__ row_scale,
    const __nv_bfloat16* __restrict__ residual,
    float* __restrict__ Y_ref,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t sample_M)
{
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s   = blockIdx.y;
    if (col >= N || s >= sample_M) return;
    /* Sample uniformly across [0, M) so even M=8192 checks start/middle/end tokens fast! */
    const uint32_t tok = (sample_M == M) ? s : static_cast<uint32_t>((static_cast<uint64_t>(s) * M) / sample_M);

    const float dot = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(
        X + static_cast<size_t>(tok) * K,
        W_data + static_cast<size_t>(col) * (K >> 1),
        W_scale, col, K);
    const float rs = (row_scale != nullptr) ? row_scale[col] : 1.0f;
    float v = dot * (alpha_scale * rs);
    if (residual != nullptr) {
        v += __bfloat162float(residual[static_cast<size_t>(tok) * N + col]);
    }
    Y_ref[static_cast<size_t>(s) * N + col] = v;
}

/* Exact FP32 MoE reference on sampled tokens (exact dequantized weights + exact FP32 activation + down). */
template <MoeGateUpLayout WLayout, WeightScaleLayout ScaleLayout, typename ActivationFn>
__global__ void k_ref_moe_f32(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    MoeNvfp4WeightsView w,
    const __nv_bfloat16* __restrict__ init_Y,
    float* __restrict__ Y_ref,
    uint32_t M,
    uint32_t top_k,
    uint32_t sample_M,
    ActivationFn act_fn)
{
    const uint32_t s = blockIdx.x;
    if (s >= sample_M) return;
    const uint32_t tok = (sample_M == M) ? s : static_cast<uint32_t>((static_cast<uint64_t>(s) * M) / sample_M);
    const uint32_t tid = threadIdx.x;

    extern __shared__ float s_mid[]; /* [I] FP32 */
    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * w.H;
    const size_t gate_rows = (WLayout == MoeGateUpLayout::Split) ? w.I : (2u * w.I);
    const size_t gate_sc_st = gate_rows * (w.H >> 4);
    const size_t up_sc_st   = static_cast<size_t>(w.I) * (w.H >> 4);
    const size_t dn_sc_st   = static_cast<size_t>(w.H) * (w.I >> 4);

    /* Initialize output row */
    for (uint32_t h = tid; h < w.H; h += blockDim.x) {
        Y_ref[static_cast<size_t>(s) * w.H + h] =
            (init_Y != nullptr) ? __bfloat162float(init_Y[static_cast<size_t>(tok) * w.H + h]) : 0.0f;
    }
    __syncthreads();

    for (uint32_t k = 0u; k < top_k; ++k) {
        const uint32_t e  = static_cast<uint32_t>(topk_ids[static_cast<size_t>(tok) * top_k + k]);
        const float    rw = topk_weights[static_cast<size_t>(tok) * top_k + k];
        const float    gsc = (w.w_gate_sc != nullptr) ? w.w_gate_sc[e] : 1.0f;
        const float    usc = (WLayout == MoeGateUpLayout::Split)
                                 ? ((w.w_up_sc != nullptr) ? w.w_up_sc[e] : 1.0f)
                                 : gsc;
        const float    dsc = (w.w_down_sc != nullptr) ? w.w_down_sc[e] : 1.0f;

        /* 1. Gate + Up + Activation -> s_mid[I] */
        for (uint32_t i = tid; i < w.I; i += blockDim.x) {
            float gv = 0.0f, uv = 0.0f;
            if constexpr (WLayout == MoeGateUpLayout::Split) {
                const uint8_t* wg = w.w_gate + (static_cast<size_t>(e) * w.I + i) * (w.H >> 1);
                const uint8_t* wu = w.w_up   + (static_cast<size_t>(e) * w.I + i) * (w.H >> 1);
                gv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wg, w.w_gate_scale + e * gate_sc_st, i, w.H) * gsc;
                uv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wu, w.w_up_scale   + e * up_sc_st,   i, w.H) * usc;
            } else if constexpr (WLayout == MoeGateUpLayout::FusedConcat) {
                const uint8_t* wb = w.w_gate + static_cast<size_t>(e) * (2u * w.I) * (w.H >> 1);
                const uint8_t* sb = w.w_gate_scale + static_cast<size_t>(e) * gate_sc_st;
                gv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wb + static_cast<size_t>(i) * (w.H >> 1), sb, i, w.H) * gsc;
                uv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wb + static_cast<size_t>(w.I + i) * (w.H >> 1), sb, w.I + i, w.H) * usc;
            } else {
                const uint8_t* wb = w.w_gate + static_cast<size_t>(e) * (2u * w.I) * (w.H >> 1);
                const uint8_t* sb = w.w_gate_scale + static_cast<size_t>(e) * gate_sc_st;
                gv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wb + static_cast<size_t>(2u * i) * (w.H >> 1), sb, 2u * i, w.H) * gsc;
                uv = ref_dequant_dot_bf16_nvfp4<ScaleLayout>(x_row, wb + static_cast<size_t>(2u * i + 1u) * (w.H >> 1), sb, 2u * i + 1u, w.H) * usc;
            }
            s_mid[i] = act_fn(gv, uv);
        }
        __syncthreads();

        /* 2. Down + Weighted Accumulate into Y_ref */
        const uint8_t* wd_e = w.w_down + static_cast<size_t>(e) * w.H * (w.I >> 1);
        const uint8_t* sd_e = w.w_down_scale + static_cast<size_t>(e) * dn_sc_st;
        const uint32_t n_blk16_i = w.I >> 4;
        for (uint32_t h = tid; h < w.H; h += blockDim.x) {
            const uint8_t* wr = wd_e + static_cast<size_t>(h) * (w.I >> 1);
            float acc = 0.0f;
            for (uint32_t j = 0u; j < n_blk16_i; ++j) {
                const uint8_t sf_b = (ScaleLayout == WeightScaleLayout::LinearRowMajor)
                                         ? sd_e[static_cast<size_t>(h) * n_blk16_i + j]
                                         : sd_e[swizzled_128x4_scale_offset(h, j, n_blk16_i)];
                const float sf = e4m3_to_f32(sf_b);
                const uint8_t* wp = wr + static_cast<size_t>(j) * 8u;
                float blk = 0.0f;
                #pragma unroll
                for (uint32_t b = 0u; b < 8u; ++b) {
                    const float2 wf = fp4x2_to_f32x2(wp[b]);
                    blk = fmaf(wf.x, s_mid[j * 16u + 2u * b + 0u], blk);
                    blk = fmaf(wf.y, s_mid[j * 16u + 2u * b + 1u], blk);
                }
                acc = fmaf(blk, sf, acc);
            }
            Y_ref[static_cast<size_t>(s) * w.H + h] += acc * (dsc * rw);
        }
        __syncthreads();
    }
}

/* Dequantize direct-NVFP4 (1-term or 2-term) output back to FP32 for parity verification. */
__global__ void k_dequant_direct_nvfp4_to_f32(
    const uint8_t* q_hi,
    const uint8_t* q_lo,
    const uint8_t* sf_rm,
    const uint4* sf_2t_T,
    float out_scale2,
    float* dst_f32,
    uint32_t M,
    uint32_t N,
    uint32_t sample_M)
{
    const uint32_t s = blockIdx.y;
    const uint32_t j = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n_blk16 = N >> 4;
    if (s >= sample_M || j >= n_blk16) return;
    const uint32_t tok = (sample_M == M) ? s : static_cast<uint32_t>((static_cast<uint64_t>(s) * M) / sample_M);

    uint8_t sfh_b = 0u, sfl_b = 0u;
    if (sf_2t_T != nullptr) {
        const uint32_t k128 = j >> 3;
        const uint32_t sub  = j & 7u;
        const uint4 sf4 = sf_2t_T[static_cast<size_t>(k128) * M + tok];
        const uint32_t hw = (sub < 4u) ? sf4.x : sf4.y;
        const uint32_t lw = (sub < 4u) ? sf4.z : sf4.w;
        sfh_b = static_cast<uint8_t>((hw >> ((sub & 3u) * 8u)) & 0xFFu);
        sfl_b = static_cast<uint8_t>((lw >> ((sub & 3u) * 8u)) & 0xFFu);
    } else if (sf_rm != nullptr) {
        sfh_b = sf_rm[static_cast<size_t>(tok) * n_blk16 + j];
    }

    const float sh = e4m3_to_f32(sfh_b) * out_scale2;
    const float sl = e4m3_to_f32(sfl_b) * out_scale2;
    const uint8_t* ph = q_hi + static_cast<size_t>(tok) * (N >> 1) + static_cast<size_t>(j) * 8u;
    const uint8_t* pl = (q_lo != nullptr) ? (q_lo + static_cast<size_t>(tok) * (N >> 1) + static_cast<size_t>(j) * 8u) : nullptr;
    float* out = dst_f32 + static_cast<size_t>(s) * N + static_cast<size_t>(j) * 16u;
    for (uint32_t b = 0u; b < 8u; ++b) {
        const float2 fh = fp4x2_to_f32x2(ph[b]);
        float v0 = fh.x * sh;
        float v1 = fh.y * sh;
        if (pl != nullptr) {
            const float2 fl = fp4x2_to_f32x2(pl[b]);
            v0 += fl.x * sl;
            v1 += fl.y * sl;
        }
        out[2u * b + 0u] = v0;
        out[2u * b + 1u] = v1;
    }
}

__global__ void k_extract_bf16_samples(
    const __nv_bfloat16* src, float* dst, uint32_t M, uint32_t N, uint32_t sample_M)
{
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t s   = blockIdx.y;
    if (col >= N || s >= sample_M) return;
    const uint32_t tok = (sample_M == M) ? s : static_cast<uint32_t>((static_cast<uint64_t>(s) * M) / sample_M);
    dst[static_cast<size_t>(s) * N + col] = __bfloat162float(src[static_cast<size_t>(tok) * N + col]);
}

struct ParityStats {
    double cos_sim   = 0.0;
    double max_abs   = 0.0;
    double mean_abs  = 0.0;
    double ref_rms   = 0.0;
    uint64_t nan_inf = 0u;
};

ParityStats compute_parity(const float* d_got, const float* d_ref, size_t n) {
    std::vector<float> h_got(n), h_ref(n);
    CUDA_CHECK(cudaMemcpy(h_got.data(), d_got, n * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, n * sizeof(float), cudaMemcpyDeviceToHost));

    double dot = 0.0, ng = 0.0, nr = 0.0, sum_abs = 0.0, max_abs = 0.0;
    uint64_t bad = 0u;
    for (size_t i = 0; i < n; ++i) {
        const float g = h_got[i];
        const float r = h_ref[i];
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++bad;
            continue;
        }
        dot += static_cast<double>(g) * static_cast<double>(r);
        ng  += static_cast<double>(g) * static_cast<double>(g);
        nr  += static_cast<double>(r) * static_cast<double>(r);
        const double d = std::fabs(static_cast<double>(g) - static_cast<double>(r));
        sum_abs += d;
        if (d > max_abs) max_abs = d;
    }
    ParityStats st;
    st.cos_sim  = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
    st.max_abs  = max_abs;
    st.mean_abs = sum_abs / static_cast<double>(n);
    st.ref_rms  = std::sqrt(nr / static_cast<double>(n));
    st.nan_inf  = bad;
    return st;
}

void assert_parity(const char* name, const ParityStats& st, double min_cos = 0.9998) {
    std::printf("  [PARITY] %-46s cos=%.6f  max_abs=%.5f  mean_abs=%.5f  ref_rms=%.4f  nan_inf=%llu  %s\n",
                name, st.cos_sim, st.max_abs, st.mean_abs, st.ref_rms,
                static_cast<unsigned long long>(st.nan_inf),
                (st.nan_inf == 0u && st.cos_sim >= min_cos) ? "PASS" : "FAIL");
    if (st.nan_inf != 0u || st.cos_sim < min_cos) {
        std::fprintf(stderr, "FAILED parity check: %s (cos=%.6f < %.6f, nan_inf=%llu)\n",
                     name, st.cos_sim, min_cos, static_cast<unsigned long long>(st.nan_inf));
        std::exit(2);
    }
}

/* ============================================================================
 * Dense Parity Test Helper
 * ============================================================================ */

template <WeightScaleLayout ScaleLayout>
void run_dense_parity_case(
    const char* label,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t force_bn,
    bool use_row_scale,
    bool test_residual,
    bool test_direct_nvfp4,
    bool test_quant_once_reuse,
    cudaStream_t stream)
{
    const uint32_t sample_M = std::min<uint32_t>(M, 64u);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr, *d_res = nullptr;
    uint8_t *d_W = nullptr, *d_W_sf = nullptr, *d_act_buf = nullptr;
    uint2 *d_W_sf_T = nullptr;
    float *d_row_scale = nullptr, *d_ref = nullptr, *d_got = nullptr;
    uint32_t *d_bn_done = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(N) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_W_sf, static_cast<size_t>(N) * (K >> 4)));
    CUDA_CHECK(cudaMalloc(&d_W_sf_T, static_cast<size_t>(K >> 7) * N * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_act_buf, dense_act_2term_bytes(M, K, true)));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(sample_M) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got, static_cast<size_t>(sample_M) * N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bn_done, ((M + 127u) / 128u) * sizeof(uint32_t)));
    if (use_row_scale) {
        CUDA_CHECK(cudaMalloc(&d_row_scale, N * sizeof(float)));
        k_fill_f32_positive<<<(N + 255u) / 256u, 256u, 0, stream>>>(d_row_scale, N, 0.5f, 1.5f, 0x101ull);
    }
    if (test_residual) {
        CUDA_CHECK(cudaMalloc(&d_res, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
        k_fill_bf16_random<<<(static_cast<size_t>(M) * N + 255u) / 256u, 256u, 0, stream>>>(
            d_res, static_cast<size_t>(M) * N, 0.5f, 0x202ull);
    }

    const float x_amp = 1.0f;
    const float alpha_scale = 1.0f / std::sqrt(static_cast<float>(K));
    k_fill_bf16_random<<<(static_cast<size_t>(M) * K + 255u) / 256u, 256u, 0, stream>>>(
        d_X, static_cast<size_t>(M) * K, x_amp, 0xA11CEull + M);
    const size_t w_blks = static_cast<size_t>(N) * (K >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(w_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_W, d_W_sf, 1u, N, K, 0xBEEFull + N + K);

    QuantizedAct2TermView act = make_act_2term_view(d_act_buf, M, K, true);
    DenseNvfp4WeightView weight{};
    weight.w_data      = d_W;
    weight.w_scale     = d_W_sf;
    weight.row_scale   = d_row_scale;
    weight.alpha_scale = alpha_scale;
    weight.N           = N;
    weight.K           = K;

    DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = d_W_sf_T;
    cfg.d_bn_done       = d_bn_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = !test_quant_once_reuse;

    if (test_residual) {
        EpilogueResidualAddBf16 ep{d_Y, d_res};
        CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(d_X, act, weight, ep, cfg, stream));
    } else if (test_quant_once_reuse) {
        /* Quantize ONCE, consume TWICE (simulating Q/K/V sharing), L2-discard only on 2nd consumer! */
        CUDA_CHECK(quantize_bf16_to_nvfp4_2term(d_X, act, stream));
        cfg.discard_x_l2 = false;
        CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
        cfg.discard_x_l2 = true;
        CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
    } else {
        CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(d_X, act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
    }

    const dim3 rgrid((N + 255u) / 256u, sample_M);
    k_ref_dense_f32<ScaleLayout><<<rgrid, 256u, 0, stream>>>(
        d_X, d_W, d_W_sf, d_row_scale, test_residual ? d_res : nullptr,
        d_ref, M, N, K, alpha_scale, sample_M);
    k_extract_bf16_samples<<<rgrid, 256u, 0, stream>>>(d_Y, d_got, M, N, sample_M);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert_parity(label, compute_parity(d_got, d_ref, static_cast<size_t>(sample_M) * N), 0.9998);

    if (test_direct_nvfp4) {
        uint8_t *d_oq_hi = nullptr, *d_oq_lo = nullptr, *d_osf_rm = nullptr;
        uint4 *d_osf_2t_T = nullptr;
        CUDA_CHECK(cudaMalloc(&d_oq_hi, static_cast<size_t>(M) * (N >> 1)));
        CUDA_CHECK(cudaMalloc(&d_oq_lo, static_cast<size_t>(M) * (N >> 1)));
        CUDA_CHECK(cudaMalloc(&d_osf_rm, static_cast<size_t>(M) * (N >> 4)));
        CUDA_CHECK(cudaMalloc(&d_osf_2t_T, static_cast<size_t>(N >> 7) * M * sizeof(uint4)));

        EpilogueStoreDirectNvfp4 ep_nv{};
        ep_nv.out_q_hi    = d_oq_hi;
        ep_nv.out_q_lo    = d_oq_lo;
        ep_nv.out_sf_rm   = d_osf_rm;
        ep_nv.out_sf_2t_T = d_osf_2t_T;
        ep_nv.out_scale2  = 0.125f;

        cfg.discard_x_l2 = true;
        CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(d_X, act, weight, ep_nv, cfg, stream));
        const dim3 dq_grid(((N >> 4) + 255u) / 256u, sample_M);
        k_dequant_direct_nvfp4_to_f32<<<dq_grid, 256u, 0, stream>>>(
            d_oq_hi, d_oq_lo, d_osf_rm, d_osf_2t_T, ep_nv.out_scale2, d_got, M, N, sample_M);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        char dlabel[128];
        std::snprintf(dlabel, sizeof(dlabel), "%s [DirectNvfp4 2-term]", label);
        assert_parity(dlabel, compute_parity(d_got, d_ref, static_cast<size_t>(sample_M) * N), 0.9998);

        CUDA_CHECK(cudaFree(d_oq_hi));
        CUDA_CHECK(cudaFree(d_oq_lo));
        CUDA_CHECK(cudaFree(d_osf_rm));
        CUDA_CHECK(cudaFree(d_osf_2t_T));
    }

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    if (d_res) CUDA_CHECK(cudaFree(d_res));
    if (d_row_scale) CUDA_CHECK(cudaFree(d_row_scale));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_W_sf));
    CUDA_CHECK(cudaFree(d_W_sf_T));
    CUDA_CHECK(cudaFree(d_act_buf));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_bn_done));
}

/* ============================================================================
 * Grouped MoE Parity Test Helper
 * ============================================================================ */

template <MoeGateUpLayout WLayout, WeightScaleLayout ScaleLayout, typename ActivationFn>
void run_moe_parity_case(
    const char* label,
    uint32_t M, uint32_t E, uint32_t top_k, uint32_t H, uint32_t I,
    uint32_t force_bm,
    bool accumulate_out,
    cudaStream_t stream,
    ActivationFn act_fn = ActivationFn{})
{
    const uint32_t sample_M = std::min<uint32_t>(M, 32u);
    const size_t gate_rows = (WLayout == MoeGateUpLayout::Split) ? I : (2u * I);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr, *d_init_Y = nullptr;
    int32_t *d_topk_ids = nullptr;
    float *d_topk_w = nullptr;
    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_scratch = nullptr;
    float *d_gsc = nullptr, *d_usc = nullptr, *d_dsc = nullptr;
    float *d_ref = nullptr, *d_got = nullptr;

    const size_t scratch_bytes = moe_prefill_scratch_bytes(M, top_k, E, H, I);

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(M) * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w, static_cast<size_t>(M) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg, static_cast<size_t>(E) * gate_rows * (H >> 1)));
    CUDA_CHECK(cudaMalloc(&d_wgs, static_cast<size_t>(E) * gate_rows * (H >> 4)));
    CUDA_CHECK(cudaMalloc(&d_gsc, E * sizeof(float)));
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        CUDA_CHECK(cudaMalloc(&d_wu, static_cast<size_t>(E) * I * (H >> 1)));
        CUDA_CHECK(cudaMalloc(&d_wus, static_cast<size_t>(E) * I * (H >> 4)));
        CUDA_CHECK(cudaMalloc(&d_usc, E * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&d_wd, static_cast<size_t>(E) * H * (I >> 1)));
    CUDA_CHECK(cudaMalloc(&d_wds, static_cast<size_t>(E) * H * (I >> 4)));
    CUDA_CHECK(cudaMalloc(&d_dsc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(sample_M) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got, static_cast<size_t>(sample_M) * H * sizeof(float)));

    k_fill_bf16_random<<<(static_cast<size_t>(M) * H + 255u) / 256u, 256u, 0, stream>>>(
        d_X, static_cast<size_t>(M) * H, 1.0f, 0xCAFEull + M);
    if (accumulate_out) {
        CUDA_CHECK(cudaMalloc(&d_init_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
        k_fill_bf16_random<<<(static_cast<size_t>(M) * H + 255u) / 256u, 256u, 0, stream>>>(
            d_init_Y, static_cast<size_t>(M) * H, 0.5f, 0xFACEull);
        CUDA_CHECK(cudaMemcpyAsync(d_Y, d_init_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, stream));
    }

    k_fill_topk_routing<<<(M + 255u) / 256u, 256u, 0, stream>>>(d_topk_ids, d_topk_w, M, top_k, E, 0x12345ull);

    const float sc_h = 1.0f / std::sqrt(static_cast<float>(H));
    const float sc_i = 1.0f / std::sqrt(static_cast<float>(I));
    const size_t g_blks = static_cast<size_t>(E) * gate_rows * (H >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(g_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_wg, d_wgs, E, static_cast<uint32_t>(gate_rows), H, 0x1111ull);
    k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_gsc, E, 0.7f * sc_h, 1.3f * sc_h, 0x2222ull);
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        const size_t u_blks = static_cast<size_t>(E) * I * (H >> 4);
        k_fill_nvfp4_weights<ScaleLayout><<<(u_blks + 255u) / 256u, 256u, 0, stream>>>(
            d_wu, d_wus, E, I, H, 0x3333ull);
        k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_usc, E, 0.7f * sc_h, 1.3f * sc_h, 0x4444ull);
    }
    const size_t d_blks = static_cast<size_t>(E) * H * (I >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(d_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_wd, d_wds, E, H, I, 0x5555ull);
    k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_dsc, E, 0.7f * sc_i, 1.3f * sc_i, 0x6666ull);

    MoeNvfp4WeightsView w{};
    w.w_gate       = d_wg;
    w.w_gate_scale = d_wgs;
    w.w_gate_sc    = d_gsc;
    w.w_up         = d_wu;
    w.w_up_scale   = d_wus;
    w.w_up_sc      = d_usc;
    w.w_down       = d_wd;
    w.w_down_scale = d_wds;
    w.w_down_sc    = d_dsc;
    w.E            = E;
    w.H            = H;
    w.I            = I;

    MoePrefillScratch scratch{d_scratch, scratch_bytes};
    MoeLaunchConfig cfg{};
    cfg.force_bm       = force_bm;
    cfg.mid_scale2     = 0.125f;
    cfg.enable_pdl     = true;
    cfg.discard_l2     = true;
    cfg.accumulate_out = accumulate_out;

    CUDA_CHECK(launch_nvfp4_moe_prefill_2term<WLayout, ScaleLayout>(
        d_X, d_topk_ids, d_topk_w, w, d_Y, scratch, M, top_k, cfg, stream, act_fn));

    k_ref_moe_f32<WLayout, ScaleLayout><<<sample_M, 256u, I * sizeof(float), stream>>>(
        d_X, d_topk_ids, d_topk_w, w, d_init_Y, d_ref, M, top_k, sample_M, act_fn);
    k_extract_bf16_samples<<<dim3((H + 255u) / 256u, sample_M), 256u, 0, stream>>>(d_Y, d_got, M, H, sample_M);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    assert_parity(label, compute_parity(d_got, d_ref, static_cast<size_t>(sample_M) * H), 0.9998);

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    if (d_init_Y) CUDA_CHECK(cudaFree(d_init_Y));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_wgs));
    CUDA_CHECK(cudaFree(d_gsc));
    if (d_wu) CUDA_CHECK(cudaFree(d_wu));
    if (d_wus) CUDA_CHECK(cudaFree(d_wus));
    if (d_usc) CUDA_CHECK(cudaFree(d_usc));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_dsc));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_got));
}

/* Verify `quantize_and_scatter_moe_tokens_2term` independently. */
void run_quant_scatter_parity(uint32_t M, uint32_t top_k, uint32_t K, cudaStream_t stream) {
    const uint32_t P = M * top_k;
    __nv_bfloat16* d_X = nullptr;
    int32_t* d_sorted = nullptr;
    uint8_t *d_qh = nullptr, *d_ql = nullptr;
    uint4* d_sf = nullptr;
    float *d_s2 = nullptr, *d_got = nullptr, *d_ref = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sorted, P * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_qh, static_cast<size_t>(P) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_ql, static_cast<size_t>(P) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_sf, static_cast<size_t>(P) * (K >> 7) * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_s2, P * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_got, static_cast<size_t>(P) * K * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(P) * K * sizeof(float)));

    k_fill_bf16_random<<<(static_cast<size_t>(M) * K + 255u) / 256u, 256u, 0, stream>>>(
        d_X, static_cast<size_t>(M) * K, 1.5f, 0x7777ull);

    std::vector<int32_t> h_sorted(P);
    for (uint32_t p = 0u; p < P; ++p) h_sorted[p] = static_cast<int32_t>((p * 37u) % M);
    CUDA_CHECK(cudaMemcpyAsync(d_sorted, h_sorted.data(), P * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    CUDA_CHECK(quantize_and_scatter_moe_tokens_2term(d_X, d_sorted, d_qh, d_ql, d_sf, d_s2, P, K, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* Verify on host for exactness */
    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * K);
    std::vector<uint8_t> h_qh(static_cast<size_t>(P) * (K >> 1)), h_ql(static_cast<size_t>(P) * (K >> 1));
    std::vector<uint4> h_sf(static_cast<size_t>(P) * (K >> 7));
    std::vector<float> h_s2(P), h_got_v(static_cast<size_t>(P) * K), h_ref_v(static_cast<size_t>(P) * K);
    CUDA_CHECK(cudaMemcpy(h_X.data(), d_X, h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qh.data(), d_qh, h_qh.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ql.data(), d_ql, h_ql.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sf.data(), d_sf, h_sf.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2.data(), d_s2, h_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto e2m1_lut = [](uint8_t nib) -> float {
        static constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        const float v = lut[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    auto e4m3_cpu = [](uint8_t b) -> float {
        const uint32_t exp = (b >> 3) & 0xFu;
        const uint32_t man = b & 0x7u;
        if (exp == 0u) return std::ldexp(static_cast<float>(man), -9);
        return std::ldexp(1.0f + static_cast<float>(man) * 0.125f, static_cast<int>(exp) - 7);
    };

    const uint32_t n_k128 = K >> 7;
    for (uint32_t p = 0u; p < P; ++p) {
        const uint32_t tok = static_cast<uint32_t>(h_sorted[p]);
        const float s2 = h_s2[p];
        for (uint32_t c = 0u; c < K; ++c) {
            h_ref_v[static_cast<size_t>(p) * K + c] = __bfloat162float(h_X[static_cast<size_t>(tok) * K + c]);
            const uint32_t j    = c >> 4;
            const uint32_t k128 = j >> 3;
            const uint32_t sub  = j & 7u;
            const uint4 sf4 = h_sf[static_cast<size_t>(p) * n_k128 + k128];
            const uint32_t hw = (sub < 4u) ? sf4.x : sf4.y;
            const uint32_t lw = (sub < 4u) ? sf4.z : sf4.w;
            const float sh = e4m3_cpu(static_cast<uint8_t>((hw >> ((sub & 3u) * 8u)) & 0xFFu)) * s2;
            const float sl = e4m3_cpu(static_cast<uint8_t>((lw >> ((sub & 3u) * 8u)) & 0xFFu)) * s2;
            const uint8_t bh = h_qh[static_cast<size_t>(p) * (K >> 1) + (c >> 1)];
            const uint8_t bl = h_ql[static_cast<size_t>(p) * (K >> 1) + (c >> 1)];
            const uint8_t nh = (c & 1u) ? (bh >> 4) : (bh & 0xFu);
            const uint8_t nl = (c & 1u) ? (bl >> 4) : (bl & 0xFu);
            h_got_v[static_cast<size_t>(p) * K + c] = e2m1_lut(nh) * sh + e2m1_lut(nl) * sl;
        }
    }
    CUDA_CHECK(cudaMemcpy(d_got, h_got_v.data(), h_got_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ref, h_ref_v.data(), h_ref_v.size() * sizeof(float), cudaMemcpyHostToDevice));
    assert_parity("quantize_and_scatter_moe_tokens_2term", compute_parity(d_got, d_ref, h_ref_v.size()), 0.9998);

    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_sorted));
    CUDA_CHECK(cudaFree(d_qh));
    CUDA_CHECK(cudaFree(d_ql));
    CUDA_CHECK(cudaFree(d_sf));
    CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_got));
    CUDA_CHECK(cudaFree(d_ref));
}

/* ============================================================================
 * GB10 Performance Benchmarks
 * ============================================================================ */

template <WeightScaleLayout ScaleLayout>
void bench_dense_shape(
    const char* name,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t force_bn,
    bool use_row_scale,
    bool pretranspose_wsf,
    bool quant_once_reuse,
    cudaStream_t stream)
{
    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    uint8_t *d_W = nullptr, *d_W_sf = nullptr, *d_act_buf = nullptr;
    uint2 *d_W_sf_T = nullptr;
    float *d_row_scale = nullptr;
    uint32_t *d_bn_done = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(N) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_W_sf, static_cast<size_t>(N) * (K >> 4)));
    CUDA_CHECK(cudaMalloc(&d_W_sf_T, static_cast<size_t>(K >> 7) * N * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_act_buf, dense_act_2term_bytes(M, K, false)));
    CUDA_CHECK(cudaMalloc(&d_bn_done, ((M + 127u) / 128u) * sizeof(uint32_t)));
    if (use_row_scale) {
        CUDA_CHECK(cudaMalloc(&d_row_scale, N * sizeof(float)));
        k_fill_f32_positive<<<(N + 255u) / 256u, 256u, 0, stream>>>(d_row_scale, N, 0.5f, 1.5f, 0x101ull);
    }

    k_fill_bf16_random<<<(static_cast<size_t>(M) * K + 255u) / 256u, 256u, 0, stream>>>(
        d_X, static_cast<size_t>(M) * K, 1.0f, 0xB001ull + M);
    const size_t w_blks = static_cast<size_t>(N) * (K >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(w_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_W, d_W_sf, 1u, N, K, 0xB002ull + N);
    if (pretranspose_wsf) {
        CUDA_CHECK(transpose_nvfp4_wsf<ScaleLayout>(d_W_sf, d_W_sf_T, N, K, stream));
    }

    QuantizedAct2TermView act = make_act_2term_view(d_act_buf, M, K, false);
    DenseNvfp4WeightView weight{};
    weight.w_data              = d_W;
    weight.w_scale             = d_W_sf;
    weight.pretransposed_wsf_T = pretranspose_wsf ? d_W_sf_T : nullptr;
    weight.row_scale           = d_row_scale;
    weight.alpha_scale         = 1.0f / std::sqrt(static_cast<float>(K));
    weight.N                   = N;
    weight.K                   = K;

    DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = d_W_sf_T;
    cfg.d_bn_done       = d_bn_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = !quant_once_reuse;
    cfg.discard_x_l2    = !quant_once_reuse;

    if (quant_once_reuse) {
        CUDA_CHECK(quantize_bf16_to_nvfp4_2term(d_X, act, stream));
    }

    const int warmup = 5;
    const int iters  = 25;
    for (int i = 0; i < warmup; ++i) {
        if (quant_once_reuse) {
            CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
        } else {
            CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(d_X, act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        if (quant_once_reuse) {
            CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
        } else {
            CUDA_CHECK(launch_nvfp4_dense_prefill_2term<ScaleLayout>(d_X, act, weight, EpilogueStoreBf16{d_Y}, cfg, stream));
        }
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    const double ms = static_cast<double>(ms_total) / iters;
    const double logical_flops = 2.0 * M * N * K;
    const double logical_tflops = logical_flops / (ms * 1e9);
    const double hw_fp4_tflops  = 2.0 * logical_tflops; /* 2-term residual OMMA.SF.16864 */

    std::printf("  [DENSE] %-40s M=%4u N=%4u K=%4u  %6.3f ms  |  %6.1f eff TF/s  (%6.1f HW FP4 TF/s)\n",
                name, M, N, K, ms, logical_tflops, hw_fp4_tflops);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    if (d_row_scale) CUDA_CHECK(cudaFree(d_row_scale));
    CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_W_sf));
    CUDA_CHECK(cudaFree(d_W_sf_T));
    CUDA_CHECK(cudaFree(d_act_buf));
    CUDA_CHECK(cudaFree(d_bn_done));
}

template <MoeGateUpLayout WLayout, WeightScaleLayout ScaleLayout, typename ActivationFn>
void bench_moe_shape(
    const char* name,
    uint32_t M, uint32_t E, uint32_t top_k, uint32_t H, uint32_t I,
    uint32_t force_bm,
    cudaStream_t stream,
    ActivationFn act_fn = ActivationFn{})
{
    const size_t gate_rows     = (WLayout == MoeGateUpLayout::Split) ? I : (2u * I);
    const size_t scratch_bytes = moe_prefill_scratch_bytes(M, top_k, E, H, I);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t *d_topk_ids = nullptr;
    float *d_topk_w = nullptr;
    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_scratch = nullptr;
    float *d_gsc = nullptr, *d_usc = nullptr, *d_dsc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_topk_ids, static_cast<size_t>(M) * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_w, static_cast<size_t>(M) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg, static_cast<size_t>(E) * gate_rows * (H >> 1)));
    CUDA_CHECK(cudaMalloc(&d_wgs, static_cast<size_t>(E) * gate_rows * (H >> 4)));
    CUDA_CHECK(cudaMalloc(&d_gsc, E * sizeof(float)));
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        CUDA_CHECK(cudaMalloc(&d_wu, static_cast<size_t>(E) * I * (H >> 1)));
        CUDA_CHECK(cudaMalloc(&d_wus, static_cast<size_t>(E) * I * (H >> 4)));
        CUDA_CHECK(cudaMalloc(&d_usc, E * sizeof(float)));
    }
    CUDA_CHECK(cudaMalloc(&d_wd, static_cast<size_t>(E) * H * (I >> 1)));
    CUDA_CHECK(cudaMalloc(&d_wds, static_cast<size_t>(E) * H * (I >> 4)));
    CUDA_CHECK(cudaMalloc(&d_dsc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

    k_fill_bf16_random<<<(static_cast<size_t>(M) * H + 255u) / 256u, 256u, 0, stream>>>(
        d_X, static_cast<size_t>(M) * H, 1.0f, 0xD001ull + M);
    k_fill_topk_routing<<<(M + 255u) / 256u, 256u, 0, stream>>>(d_topk_ids, d_topk_w, M, top_k, E, 0xD002ull);
    const size_t g_blks = static_cast<size_t>(E) * gate_rows * (H >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(g_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_wg, d_wgs, E, static_cast<uint32_t>(gate_rows), H, 0xD003ull);
    k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_gsc, E, 0.02f, 0.03f, 0xD004ull);
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        const size_t u_blks = static_cast<size_t>(E) * I * (H >> 4);
        k_fill_nvfp4_weights<ScaleLayout><<<(u_blks + 255u) / 256u, 256u, 0, stream>>>(
            d_wu, d_wus, E, I, H, 0xD005ull);
        k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_usc, E, 0.02f, 0.03f, 0xD006ull);
    }
    const size_t d_blks = static_cast<size_t>(E) * H * (I >> 4);
    k_fill_nvfp4_weights<ScaleLayout><<<(d_blks + 255u) / 256u, 256u, 0, stream>>>(
        d_wd, d_wds, E, H, I, 0xD007ull);
    k_fill_f32_positive<<<(E + 255u) / 256u, 256u, 0, stream>>>(d_dsc, E, 0.02f, 0.04f, 0xD008ull);

    MoeNvfp4WeightsView w{};
    w.w_gate       = d_wg;
    w.w_gate_scale = d_wgs;
    w.w_gate_sc    = d_gsc;
    w.w_up         = d_wu;
    w.w_up_scale   = d_wus;
    w.w_up_sc      = d_usc;
    w.w_down       = d_wd;
    w.w_down_scale = d_wds;
    w.w_down_sc    = d_dsc;
    w.E            = E;
    w.H            = H;
    w.I            = I;

    MoePrefillScratch scratch{d_scratch, scratch_bytes};
    MoeLaunchConfig cfg{};
    cfg.force_bm   = force_bm;
    cfg.mid_scale2 = 0.125f;
    cfg.enable_pdl = true;
    cfg.discard_l2 = true;

    const int warmup = 4;
    const int iters  = 20;
    for (int i = 0; i < warmup; ++i) {
        CUDA_CHECK(launch_nvfp4_moe_prefill_2term<WLayout, ScaleLayout>(
            d_X, d_topk_ids, d_topk_w, w, d_Y, scratch, M, top_k, cfg, stream, act_fn));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) {
        CUDA_CHECK(launch_nvfp4_moe_prefill_2term<WLayout, ScaleLayout>(
            d_X, d_topk_ids, d_topk_w, w, d_Y, scratch, M, top_k, cfg, stream, act_fn));
    }
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms_total = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_total, ev0, ev1));
    const double ms = static_cast<double>(ms_total) / iters;
    /* SwiGLU MoE: Gate [I, H] + Up [I, H] + Down [H, I] = 6 * M * top_k * H * I logical FLOPs */
    const double logical_flops  = 6.0 * M * top_k * H * I;
    const double logical_tflops = logical_flops / (ms * 1e9);
    const double hw_fp4_tflops  = 2.0 * logical_tflops;

    std::printf("  [MOE]   %-34s M=%4u E=%3u H=%4u I=%4u  %6.3f ms  |  %6.1f eff TF/s  (%6.1f HW FP4 TF/s)\n",
                name, M, E, H, I, ms, logical_tflops, hw_fp4_tflops);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_topk_ids));
    CUDA_CHECK(cudaFree(d_topk_w));
    CUDA_CHECK(cudaFree(d_wg));
    CUDA_CHECK(cudaFree(d_wgs));
    CUDA_CHECK(cudaFree(d_gsc));
    if (d_wu) CUDA_CHECK(cudaFree(d_wu));
    if (d_wus) CUDA_CHECK(cudaFree(d_wus));
    if (d_usc) CUDA_CHECK(cudaFree(d_usc));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_dsc));
    CUDA_CHECK(cudaFree(d_scratch));
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool run_parity     = true;
    bool run_bench      = true;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) {
            sanitizer_mode = true;
            run_bench      = false;
        } else if (std::strcmp(argv[i], "--parity") == 0) {
            run_parity = true;
            run_bench  = false;
        } else if (std::strcmp(argv[i], "--bench") == 0) {
            run_parity = false;
            run_bench  = true;
        }
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs, %.1f GiB)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (sanitizer_mode) {
        std::printf("\n=== Compact Full-Coverage Sanitizer Sweep (<256 MiB UMA) ===\n");
        run_quant_scatter_parity(19u, 8u, 512u, stream);
        run_dense_parity_case<WeightScaleLayout::LinearRowMajor>(
            "San Dense Linear BN=128 M=137", 137u, 256u, 512u, 128u, true, false, true, true, stream);
        run_dense_parity_case<WeightScaleLayout::Swizzled128x4>(
            "San Dense Swiz128x4 BN=256 ResAdd M=137", 137u, 512u, 512u, 256u, false, true, false, false, stream);
        run_moe_parity_case<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "San MoE Split+Swiz BM=64 M=73 E=16", 73u, 16u, 4u, 512u, 256u, 64u, false, stream, SwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "San MoE Split+Swiz BM=128 Acc M=137 E=8", 137u, 8u, 4u, 512u, 256u, 128u, true, stream, SwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "San MoE Interl+Lin BM=128 Softcap M=137 E=8", 137u, 8u, 4u, 512u, 256u, 128u, false, stream, SoftcappedSwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::FusedConcat, WeightScaleLayout::LinearRowMajor>(
            "San MoE Concat+Lin BM=64 M=73 E=16", 73u, 16u, 4u, 512u, 256u, 64u, false, stream, SwiGluActivation{});
        CUDA_CHECK(cudaStreamDestroy(stream));
        std::printf("\nALL SANITIZER SWEEP TESTS PASSED!\n");
        return 0;
    }

    if (run_parity) {
        std::printf("\n=== 1. Quant-Once & Quant-and-Scatter Parity ===\n");
        run_quant_scatter_parity(64u, 8u, 2048u, stream);

        std::printf("\n=== 2. Dense 2-Term NVFP4 Early-TMA GEMM Parity ===\n");
        run_dense_parity_case<WeightScaleLayout::LinearRowMajor>(
            "Dense Linear M=128 N=2048 K=2048 BN=128", 128u, 2048u, 2048u, 128u, true, false, true, true, stream);
        run_dense_parity_case<WeightScaleLayout::Swizzled128x4>(
            "Dense Q4GB10 M=197 N=2048 K=2048 BN=128", 197u, 2048u, 2048u, 128u, false, false, false, false, stream);
        run_dense_parity_case<WeightScaleLayout::Swizzled128x4>(
            "Dense Q4GB10 M=512 N=4096 K=2048 BN=256 Res", 512u, 4096u, 2048u, 256u, false, true, false, false, stream);
        run_dense_parity_case<WeightScaleLayout::LinearRowMajor>(
            "Dense Ink2   M=2048 N=2048 K=2048 RowSc", 2048u, 2048u, 2048u, 128u, true, false, true, false, stream);
        run_dense_parity_case<WeightScaleLayout::Swizzled128x4>(
            "Dense Q4GB10 M=4096 N=2048 K=2048 BN=128", 4096u, 2048u, 2048u, 128u, false, false, false, false, stream);
        run_dense_parity_case<WeightScaleLayout::LinearRowMajor>(
            "Dense Linear M=8192 N=2048 K=2048 BN=256", 8192u, 2048u, 2048u, 256u, false, false, false, false, stream);

        std::printf("\n=== 3. Grouped NVFP4 MoE Prefill Parity (Qwen4 & Inkling-2) ===\n");
        run_moe_parity_case<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 MoE E=256 H=2048 I=512 M=197 (BM=64)", 197u, 256u, 8u, 2048u, 512u, 64u, false, stream, SwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 MoE E=256 H=2048 I=512 M=2048 (BM=64)", 2048u, 256u, 8u, 2048u, 512u, 64u, false, stream, SwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 MoE E=256 H=2048 I=512 M=4096 (BM=128)", 4096u, 256u, 8u, 2048u, 512u, 128u, true, stream, SwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "Ink2  MoE E=128 H=2048 I=1024 M=2048 (BM=128)", 2048u, 128u, 8u, 2048u, 1024u, 128u, false, stream, SoftcappedSwiGluActivation{});
        run_moe_parity_case<MoeGateUpLayout::FusedConcat, WeightScaleLayout::LinearRowMajor>(
            "Ink2  MoE E=128 H=2048 I=1536 M=512 (BM=64)", 512u, 128u, 8u, 2048u, 1536u, 64u, false, stream, SwiGluActivation{});
    }

    if (run_bench) {
        std::printf("\n=== 4. GB10 Dense 2-Term NVFP4 Early-TMA Prefill Benchmarks ===\n");
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (e2e+wsf_T, BN=128)",      2048u, 2048u, 2048u, 128u, false, false, false, stream);
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (e2e pre-T, BN=128)",      2048u, 4096u, 2048u, 128u, false, true,  false, stream);
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (e2e pre-T, BN=128)",      4096u, 4096u, 2048u, 128u, false, true,  false, stream);
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (quant-once, BN=128)",     4096u, 4096u, 2048u, 128u, false, true,  true,  stream);
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (e2e pre-T, BN=256)",      4096u, 6144u, 2048u, 256u, false, true,  false, stream);
        bench_dense_shape<WeightScaleLayout::Swizzled128x4>("Qwen4 Q4GB10 (e2e pre-T, BN=128)",      8192u, 4096u, 2048u, 128u, false, true,  false, stream);
        bench_dense_shape<WeightScaleLayout::LinearRowMajor>("Ink2 Linear+RowSc (e2e, BN=128)",      2048u, 6144u, 2304u, 128u, true,  true,  false, stream);
        bench_dense_shape<WeightScaleLayout::LinearRowMajor>("Ink2 Linear+RowSc (e2e, BN=128)",      4096u, 6144u, 2304u, 128u, true,  true,  false, stream);
        bench_dense_shape<WeightScaleLayout::LinearRowMajor>("Ink2 Linear+RowSc (quant-once, BN=128)",4096u, 6144u, 2304u, 128u, true,  true,  true,  stream);
        bench_dense_shape<WeightScaleLayout::LinearRowMajor>("Generic Large (quant-once, BN=128)",   4096u, 4096u, 4096u, 128u, false, true,  true,  stream);

        std::printf("\n=== 5. GB10 Grouped NVFP4 MoE Prefill Benchmarks (Qwen4 & Inkling-2) ===\n");
        bench_moe_shape<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 Split+Swiz (BM=64)",  2048u, 256u, 8u, 2048u, 512u, 64u,  stream, SwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 Split+Swiz (BM=128)", 4096u, 256u, 8u, 2048u, 512u, 128u, stream, SwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::Split, WeightScaleLayout::Swizzled128x4>(
            "Qwen4 Split+Swiz (BM=128)", 8192u, 256u, 8u, 2048u, 512u, 128u, stream, SwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "Ink2 Interl+Lin (BM=128)",  2048u, 128u, 8u, 2048u, 1024u, 128u, stream, SoftcappedSwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "Ink2 Interl+Lin (BM=128)",  4096u, 128u, 8u, 2048u, 1024u, 128u, stream, SoftcappedSwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "Ink2 Interl+Lin (BM=128)",  2048u, 128u, 8u, 2048u, 1536u, 128u, stream, SoftcappedSwiGluActivation{});
        bench_moe_shape<MoeGateUpLayout::FusedInterleaved, WeightScaleLayout::LinearRowMajor>(
            "Ink2 Interl+Lin (BM=128)",  4096u, 128u, 8u, 2048u, 1536u, 128u, stream, SoftcappedSwiGluActivation{});
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nDONE — ALL CHECKS PASSED!\n");
    return 0;
}
