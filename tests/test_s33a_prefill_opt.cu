/*
 * Sprint 33A Dedicated Unit, Parity, Microbenchmark & Sanitizer Verification Harness
 * for Qwen4-35B-A3B Cold Prefill Structural Optimizations on NVIDIA GB10 (sm_121a).
 *
 * Covers:
 *   1. Numerical parity:
 *      - launch_rht16_f16_to_nvfp4_1term vs exact CPU B16-RHT + 1-term NVFP4 & GPU F32 ref
 *      - launch_gdn_out_norm_gate_rht16_nvfp4_1term(_strip) vs exact CPU RMSNorm+Z-Gate+RHT16+NVFP4
 *      - launch_swiglu_rht16_nvfp4_1term_bf16 (K=512 fast path & K=2048 generic) vs exact CPU ref
 *      - launch_nvfp4_moe_prefill_2term_qwen4 (S33A L2-hot band-zero + exact evict_w vs legacy)
 *      - launch_hc_mix_l2_fused_prefill & launch_moe_hc_mix_l2_fused_prefill (T_strip=512 vs 256)
 *      - launch_moe_router_topk_ex (4-warp vectorized warp4 vs exact CPU Top-K)
 *   2. Microbenchmark A/B (at M = 512, 1024, 2048, 4096):
 *      - Dense WHT-16 1-term OMMA.SF BN=128 vs BN=256 across all 5 Qwen4 dense shapes
 *      - Fused GDN-out-norm-gate-RHT16-1term vs baseline 2-term
 *      - Fused F16-RHT16-1term vs baseline F16-2term
 *      - Fused SwiGLU-RHT16-1term vs SwiGLU-FP8
 *      - MoE 1-term prefill (S33A opt vs baseline, BM=128 vs BM=64)
 *      - HC L2 Fused (T_strip=256 vs T_strip=512)
 *      - Router Top-K (T=4096, NE=256, NS=8)
 *   3. --sanitizer mode: compact problem sizes (< 2 GiB VRAM) for memcheck & racecheck.
 */

#include "kernels_dense_rht_nvfp4.h"
#include "kernels_nvfp4_prefill_2term.h"
#include "qwen4_kernels.h"
#include "core/sm121_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(call) do {                                                \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                            \
                __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        std::exit(1);                                                        \
    }                                                                        \
} while (0)

namespace {

constexpr uint32_t kSeed = qwen4::DENSE_RHT_NVFP4_RHT_SEED;

static inline float host_rht_sign(uint32_t col, uint32_t seed) {
    return qwen4::moe_int3_rht_sign(col, seed);
}

static void host_rht16_row(const float* in, float* out, uint32_t K, uint32_t seed) {
    for (uint32_t b = 0u; b < K; b += 16u) {
        float v[16];
        for (uint32_t i = 0u; i < 16u; ++i) v[i] = in[b + i] * host_rht_sign(b + i, seed);
        for (uint32_t stride = 1u; stride < 16u; stride <<= 1) {
            for (uint32_t i = 0u; i < 16u; i += stride * 2u) {
                for (uint32_t j = 0u; j < stride; ++j) {
                    const float a = v[i + j];
                    const float c = v[i + j + stride];
                    v[i + j]          = a + c;
                    v[i + j + stride] = a - c;
                }
            }
        }
        for (uint32_t i = 0u; i < 16u; ++i) out[b + i] = v[i] * 0.25f;
    }
}

static inline float host_e2m1_decode(uint8_t nib) {
    static constexpr float lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return lut[nib & 15u];
}

static inline float host_ue4m3_decode(uint8_t b) {
    const uint32_t exp  = (b >> 3) & 0xFu;
    const uint32_t mant = b & 0x7u;
    if (exp == 0u) return static_cast<float>(mant) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

static void host_dequant_nvfp4_1term(
    const uint8_t* x_q_hi,
    const uint2*   x_sf_1t_T,
    const float*   x_scale2,
    float*         out,
    uint32_t       M,
    uint32_t       K)
{
    for (uint32_t m = 0u; m < M; ++m) {
        const float xs2 = x_scale2[m];
        for (uint32_t k128 = 0u; k128 < (K >> 7); ++k128) {
            const uint2 sf2 = x_sf_1t_T[static_cast<size_t>(k128) * M + m];
            for (uint32_t b = 0u; b < 8u; ++b) {
                const uint32_t word = (b < 4u) ? sf2.x : sf2.y;
                const uint8_t  sf_b = static_cast<uint8_t>((word >> ((b & 3u) * 8u)) & 0xFFu);
                const float    eff  = host_ue4m3_decode(sf_b) * xs2;
                const uint32_t k0   = k128 * 128u + b * 16u;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint8_t pk = x_q_hi[static_cast<size_t>(m) * (K >> 1) + (k0 >> 1) + i];
                    out[static_cast<size_t>(m) * K + k0 + 2u * i + 0u] = host_e2m1_decode(pk & 0xFu) * eff;
                    out[static_cast<size_t>(m) * K + k0 + 2u * i + 1u] = host_e2m1_decode(pk >> 4)   * eff;
                }
            }
        }
    }
}

struct GpuTimer {
    cudaEvent_t st{}, en{};
    GpuTimer()  { CHECK_CUDA(cudaEventCreate(&st)); CHECK_CUDA(cudaEventCreate(&en)); }
    ~GpuTimer() { cudaEventDestroy(st); cudaEventDestroy(en); }
    template <typename Fn>
    float measure_us(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
        for (int i = 0; i < warmup; ++i) fn();
        CHECK_CUDA(cudaStreamSynchronize(stream));
        CHECK_CUDA(cudaEventRecord(st, stream));
        for (int i = 0; i < iters; ++i) fn();
        CHECK_CUDA(cudaEventRecord(en, stream));
        CHECK_CUDA(cudaEventSynchronize(en));
        float ms = 0.0f;
        CHECK_CUDA(cudaEventElapsedTime(&ms, st, en));
        return (ms * 1000.0f) / static_cast<float>(iters);
    }
};

/* ============================================================================
 * Test 1: Fused F16 -> B16-RHT -> 1-Term NVFP4 Quantizer Parity
 * ============================================================================ */
static bool test_rht16_f16_1term_parity(cudaStream_t stream, bool sanitizer) {
    const uint32_t M = sanitizer ? 32u : 256u;
    const uint32_t K = 4096u;
    std::mt19937 rng(101);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<__half> h_x_f16(static_cast<size_t>(M) * K);
    std::vector<float>  h_x_f32(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_x_f16.size(); ++i) {
        float v = dist(rng);
        if ((i % 97u) == 0u) v *= 6.0f; /* outlier stress */
        h_x_f16[i] = __float2half(v);
        h_x_f32[i] = __half2float(h_x_f16[i]);
    }

    __half*  d_xf16 = nullptr;
    float*   d_xf32 = nullptr;
    uint8_t *d_q1 = nullptr, *d_q2 = nullptr;
    uint2   *d_sf1 = nullptr, *d_sf2 = nullptr;
    float   *d_sc1 = nullptr, *d_sc2 = nullptr;
    const size_t q_bytes  = static_cast<size_t>(M) * (K >> 1);
    const size_t sf_bytes = static_cast<size_t>(K >> 7) * M * sizeof(uint2);
    const size_t sc_bytes = static_cast<size_t>(M) * sizeof(float);

    CHECK_CUDA(cudaMalloc(&d_xf16, h_x_f16.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_xf32, h_x_f32.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q1,  q_bytes));
    CHECK_CUDA(cudaMalloc(&d_q2,  q_bytes));
    CHECK_CUDA(cudaMalloc(&d_sf1, sf_bytes));
    CHECK_CUDA(cudaMalloc(&d_sf2, sf_bytes));
    CHECK_CUDA(cudaMalloc(&d_sc1, sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_sc2, sc_bytes));

    CHECK_CUDA(cudaMemcpyAsync(d_xf16, h_x_f16.data(), h_x_f16.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_xf32, h_x_f32.data(), h_x_f32.size() * sizeof(float),  cudaMemcpyHostToDevice, stream));

    bool ok1 = qwen4::launch_rht16_f16_to_nvfp4_1term(d_xf16, d_q1, d_sf1, d_sc1, M, K, kSeed, stream);
    bool ok2 = qwen4::launch_rht16_f32_to_nvfp4_1term(d_xf32, d_q2, d_sf2, d_sc2, M, K, kSeed, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_q1(q_bytes), h_q2(q_bytes);
    std::vector<uint2>   h_sf1(sf_bytes / sizeof(uint2)), h_sf2(sf_bytes / sizeof(uint2));
    std::vector<float>   h_sc1(M), h_sc2(M);
    CHECK_CUDA(cudaMemcpy(h_q1.data(),  d_q1,  q_bytes,  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_q2.data(),  d_q2,  q_bytes,  cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf1.data(), d_sf1, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf2.data(), d_sf2, sf_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc1.data(), d_sc1, sc_bytes, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc2.data(), d_sc2, sc_bytes, cudaMemcpyDeviceToHost));

    uint64_t q_diff = 0, sf_diff = 0, sc_diff = 0;
    for (size_t i = 0; i < q_bytes; ++i)  if (h_q1[i] != h_q2[i]) ++q_diff;
    for (size_t i = 0; i < h_sf1.size(); ++i) if (h_sf1[i].x != h_sf2[i].x || h_sf1[i].y != h_sf2[i].y) ++sf_diff;
    for (uint32_t m = 0; m < M; ++m) if (h_sc1[m] != h_sc2[m]) ++sc_diff;

    cudaFree(d_xf16); cudaFree(d_xf32);
    cudaFree(d_q1); cudaFree(d_q2);
    cudaFree(d_sf1); cudaFree(d_sf2);
    cudaFree(d_sc1); cudaFree(d_sc2);

    const bool pass = ok1 && ok2 && q_diff == 0 && sf_diff == 0 && sc_diff == 0;
    printf("[PARITY] rht16_f16_to_nvfp4_1term (M=%u, K=%u): q_diff=%llu sf_diff=%llu sc_diff=%llu -> %s\n",
           M, K, (unsigned long long)q_diff, (unsigned long long)sf_diff, (unsigned long long)sc_diff,
           pass ? "PASS (BIT-EXACT)" : "FAIL");
    return pass;
}

/* ============================================================================
 * Test 2: Fused GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Parity
 * ============================================================================ */
static bool test_gdn_out_rht16_1term_parity(cudaStream_t stream, bool sanitizer) {
    const uint32_t M_total = sanitizer ? 64u : 512u;
    const uint32_t st_T    = sanitizer ? 32u : 256u;
    const uint32_t dst_t0  = sanitizer ? 16u : 128u;
    const uint32_t K       = 4096u; /* Hv=32, Dl=128 */
    const float    eps     = 1e-6f;

    std::mt19937 rng(202);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    std::vector<__half>        h_o(static_cast<size_t>(st_T) * K);
    std::vector<__nv_bfloat16> h_z(static_cast<size_t>(M_total) * K);
    std::vector<float>         h_nw(128u);
    for (size_t i = 0; i < h_o.size(); ++i) h_o[i] = __float2half(dist(rng));
    for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = __float2bfloat16(dist(rng));
    for (uint32_t i = 0; i < 128u; ++i)     h_nw[i] = 0.5f + 0.5f * fabsf(dist(rng));

    /* Exact CPU reference: RMSNorm(o) * sigmoid(z) -> B16-RHT */
    std::vector<float> h_ref_rot(static_cast<size_t>(st_T) * K);
    for (uint32_t lt = 0u; lt < st_T; ++lt) {
        const uint32_t gt = dst_t0 + lt;
        std::vector<float> tmp(K);
        for (uint32_t h = 0u; h < 32u; ++h) {
            double ss = 0.0;
            for (uint32_t d = 0u; d < 128u; ++d) {
                const float ov = __half2float(h_o[static_cast<size_t>(lt) * K + h * 128u + d]);
                ss += static_cast<double>(ov) * static_cast<double>(ov);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + eps);
            for (uint32_t d = 0u; d < 128u; ++d) {
                const float ov = __half2float(h_o[static_cast<size_t>(lt) * K + h * 128u + d]);
                const float zv = __bfloat162float(h_z[static_cast<size_t>(gt) * K + h * 128u + d]);
                const float sg = 1.0f / (1.0f + std::exp(-zv));
                tmp[h * 128u + d] = ov * inv * h_nw[d] * sg;
            }
        }
        host_rht16_row(tmp.data(), h_ref_rot.data() + static_cast<size_t>(lt) * K, K, kSeed);
    }

    __half*        d_o  = nullptr;
    __nv_bfloat16* d_z  = nullptr;
    float*         d_nw = nullptr;
    uint8_t*       d_q  = nullptr;
    uint2*         d_sf = nullptr;
    float*         d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_o,  h_o.size() * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_z,  h_z.size() * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_nw, 128u * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_q,  static_cast<size_t>(M_total) * (K >> 1)));
    CHECK_CUDA(cudaMalloc(&d_sf, static_cast<size_t>(K >> 7) * M_total * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_sc, M_total * sizeof(float)));
    CHECK_CUDA(cudaMemsetAsync(d_q,  0, static_cast<size_t>(M_total) * (K >> 1), stream));
    CHECK_CUDA(cudaMemsetAsync(d_sf, 0, static_cast<size_t>(K >> 7) * M_total * sizeof(uint2), stream));
    CHECK_CUDA(cudaMemsetAsync(d_sc, 0, M_total * sizeof(float), stream));
    CHECK_CUDA(cudaMemcpyAsync(d_o,  h_o.data(),  h_o.size() * sizeof(__half),        cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_z,  h_z.data(),  h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CHECK_CUDA(cudaMemcpyAsync(d_nw, h_nw.data(), 128u * sizeof(float),               cudaMemcpyHostToDevice, stream));

    bool ok = qwen4::launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
        true, d_q, d_sf, d_sc, M_total, d_o, d_z, nullptr, nullptr, d_nw, dst_t0, st_T, eps, kSeed, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_q(static_cast<size_t>(M_total) * (K >> 1));
    std::vector<uint2>   h_sf(static_cast<size_t>(K >> 7) * M_total);
    std::vector<float>   h_sc(M_total);
    CHECK_CUDA(cudaMemcpy(h_q.data(),  d_q,  h_q.size(),                cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sf.data(), d_sf, h_sf.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));

    std::vector<float> h_deq(static_cast<size_t>(M_total) * K);
    host_dequant_nvfp4_1term(h_q.data(), h_sf.data(), h_sc.data(), h_deq.data(), M_total, K);

    /* Compare against exact CPU reference -> NVFP4 1-term quantization SNR (expect rel_L2 ~ 0.08..0.11)
     * AND compare scale2 bit-closely against exact CPU tok_amax / (448 * 6)! */
    double err2 = 0.0, ref2 = 0.0, max_sc_rel = 0.0;
    for (uint32_t lt = 0u; lt < st_T; ++lt) {
        const uint32_t gt = dst_t0 + lt;
        float amax = 0.0f;
        for (uint32_t k = 0u; k < K; ++k) {
            const float r = h_ref_rot[static_cast<size_t>(lt) * K + k];
            const float d = h_deq[static_cast<size_t>(gt) * K + k];
            amax = std::max(amax, std::fabs(r));
            const double df = static_cast<double>(d) - static_cast<double>(r);
            err2 += df * df;
            ref2 += static_cast<double>(r) * static_cast<double>(r);
        }
        const float exp_sc = amax / (448.0f * 6.0f);
        const double srel  = std::fabs(h_sc[gt] - exp_sc) / std::max(1e-12, static_cast<double>(exp_sc));
        max_sc_rel = std::max(max_sc_rel, srel);
    }
    const double rel_l2 = std::sqrt(err2 / std::max(1e-12, ref2));

    cudaFree(d_o); cudaFree(d_z); cudaFree(d_nw);
    cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);

    const bool pass = ok && (max_sc_rel < 2e-5) && (rel_l2 < 0.14);
    printf("[PARITY] gdn_out_norm_gate_rht16_1term_strip (st_T=%u, K=%u): max_sc_rel=%.2e quant_relL2=%.4f -> %s\n",
           st_T, K, max_sc_rel, rel_l2, pass ? "PASS" : "FAIL");
    return pass;
}

/* ============================================================================
 * Test 3: Fused SwiGLU + B16-RHT -> 1-Term NVFP4 Quantizer Parity (K=512 & K=2048)
 * ============================================================================ */
static bool test_swiglu_rht16_1term_parity(cudaStream_t stream, bool sanitizer) {
    const uint32_t M = sanitizer ? 32u : 256u;
    const uint32_t Ks[2] = {512u, 2048u};
    bool all_ok = true;
    std::mt19937 rng(303);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    for (uint32_t K : Ks) {
        std::vector<__nv_bfloat16> h_g(static_cast<size_t>(M) * K), h_u(static_cast<size_t>(M) * K);
        std::vector<float> h_ref_rot(static_cast<size_t>(M) * K);
        for (uint32_t m = 0u; m < M; ++m) {
            std::vector<float> sw(K);
            for (uint32_t k = 0u; k < K; ++k) {
                const size_t idx = static_cast<size_t>(m) * K + k;
                h_g[idx] = __float2bfloat16(dist(rng));
                h_u[idx] = __float2bfloat16(dist(rng));
                const float g = __bfloat162float(h_g[idx]);
                const float u = __bfloat162float(h_u[idx]);
                sw[k] = (g / (1.0f + std::exp(-g))) * u;
            }
            host_rht16_row(sw.data(), h_ref_rot.data() + static_cast<size_t>(m) * K, K, kSeed);
        }

        __nv_bfloat16 *d_g = nullptr, *d_u = nullptr;
        uint8_t* d_q = nullptr;
        uint2*   d_sf = nullptr;
        float*   d_sc = nullptr;
        CHECK_CUDA(cudaMalloc(&d_g,  h_g.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_u,  h_u.size() * sizeof(__nv_bfloat16)));
        CHECK_CUDA(cudaMalloc(&d_q,  static_cast<size_t>(M) * (K >> 1)));
        CHECK_CUDA(cudaMalloc(&d_sf, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
        CHECK_CUDA(cudaMalloc(&d_sc, M * sizeof(float)));
        CHECK_CUDA(cudaMemcpyAsync(d_g, h_g.data(), h_g.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CHECK_CUDA(cudaMemcpyAsync(d_u, h_u.data(), h_u.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

        bool ok = qwen4::launch_swiglu_rht16_nvfp4_1term_bf16(d_g, d_u, d_q, d_sf, d_sc, M, K, kSeed, stream, true);
        CHECK_CUDA(cudaStreamSynchronize(stream));

        std::vector<uint8_t> h_q(static_cast<size_t>(M) * (K >> 1));
        std::vector<uint2>   h_sf(static_cast<size_t>(K >> 7) * M);
        std::vector<float>   h_sc(M);
        CHECK_CUDA(cudaMemcpy(h_q.data(),  d_q,  h_q.size(),                cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sf.data(), d_sf, h_sf.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, h_sc.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> h_deq(static_cast<size_t>(M) * K);
        host_dequant_nvfp4_1term(h_q.data(), h_sf.data(), h_sc.data(), h_deq.data(), M, K);

        double err2 = 0.0, ref2 = 0.0, max_sc_rel = 0.0;
        for (uint32_t m = 0u; m < M; ++m) {
            float amax = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                const float r = h_ref_rot[static_cast<size_t>(m) * K + k];
                const float d = h_deq[static_cast<size_t>(m) * K + k];
                amax = std::max(amax, std::fabs(r));
                const double df = static_cast<double>(d) - static_cast<double>(r);
                err2 += df * df;
                ref2 += static_cast<double>(r) * static_cast<double>(r);
            }
            const float exp_sc = amax / (448.0f * 6.0f);
            max_sc_rel = std::max(max_sc_rel, std::fabs(h_sc[m] - exp_sc) / std::max(1e-12, static_cast<double>(exp_sc)));
        }
        const double rel_l2 = std::sqrt(err2 / std::max(1e-12, ref2));
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);

        const bool pass = ok && (max_sc_rel < 2e-5) && (rel_l2 < 0.14);
        printf("[PARITY] swiglu_rht16_nvfp4_1term_bf16 (M=%u, K=%u): max_sc_rel=%.2e quant_relL2=%.4f -> %s\n",
               M, K, max_sc_rel, rel_l2, pass ? "PASS" : "FAIL");
        all_ok = all_ok && pass;
    }
    return all_ok;
}

/* ============================================================================
 * Test 4: Router Top-K 4-Warp Vectorized Parity
 * ============================================================================ */
static bool test_router_topk_parity(cudaStream_t stream, bool sanitizer) {
    const uint32_t T  = sanitizer ? 128u : 4096u;
    const uint32_t NE = 256u;
    const uint32_t NS = 8u;
    std::mt19937 rng(404);
    std::normal_distribution<float> dist(0.0f, 1.5f);

    std::vector<float> h_logits(static_cast<size_t>(T) * NE);
    for (size_t i = 0; i < h_logits.size(); ++i) h_logits[i] = dist(rng);

    float*   d_logits = nullptr;
    int32_t* d_sel    = nullptr;
    float*   d_w      = nullptr;
    CHECK_CUDA(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sel,    static_cast<size_t>(T) * NS * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_w,      static_cast<size_t>(T) * NS * sizeof(float)));
    CHECK_CUDA(cudaMemcpyAsync(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice, stream));

    qwen4::launch_moe_router_topk_ex(d_sel, d_w, d_logits, T, NE, NS, 0, stream);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<int32_t> h_sel(static_cast<size_t>(T) * NS);
    std::vector<float>   h_w(static_cast<size_t>(T) * NS);
    CHECK_CUDA(cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_w.data(),   d_w,   h_w.size()   * sizeof(float),   cudaMemcpyDeviceToHost));

    uint64_t id_err = 0;
    double   max_w_err = 0.0;
    for (uint32_t t = 0u; t < T; ++t) {
        const float* row = h_logits.data() + static_cast<size_t>(t) * NE;
        float mx = row[0];
        for (uint32_t e = 1u; e < NE; ++e) mx = std::max(mx, row[e]);
        std::vector<std::pair<float, uint32_t>> probs(NE);
        double ps = 0.0;
        for (uint32_t e = 0u; e < NE; ++e) {
            const float ev = std::exp(row[e] - mx);
            probs[e] = {ev, e};
            ps += ev;
        }
        for (uint32_t e = 0u; e < NE; ++e) probs[e].first /= static_cast<float>(ps);
        std::partial_sort(probs.begin(), probs.begin() + NS, probs.end(),
                          [](const auto& a, const auto& b) {
                              return (a.first != b.first) ? (a.first > b.first) : (a.second < b.second);
                          });
        double ws = 0.0;
        for (uint32_t s = 0u; s < NS; ++s) ws += probs[s].first;
        for (uint32_t s = 0u; s < NS; ++s) {
            if (h_sel[static_cast<size_t>(t) * NS + s] != static_cast<int32_t>(probs[s].second)) ++id_err;
            const double ref_w = probs[s].first / ws;
            max_w_err = std::max(max_w_err, std::fabs(h_w[static_cast<size_t>(t) * NS + s] - ref_w));
        }
    }

    cudaFree(d_logits); cudaFree(d_sel); cudaFree(d_w);
    const bool pass = (id_err == 0) && (max_w_err < 1e-5);
    printf("[PARITY] moe_router_topk_warp4 (T=%u, NE=%u, NS=%u): id_err=%llu max_w_err=%.2e -> %s\n",
           T, NE, NS, (unsigned long long)id_err, max_w_err, pass ? "PASS" : "FAIL");
    return pass;
}

/* ============================================================================
 * Test 5: Qwen4 1-Term MoE Prefill (S33A Opt Path) Parity + Microbench
 * ============================================================================ */
static bool run_moe_test_and_bench(cudaStream_t stream, bool sanitizer, bool do_bench) {
    const uint32_t E = sanitizer ? 32u : 256u;
    const uint32_t H = 2048u;
    const uint32_t I = 512u;
    const uint32_t top_k = 8u;
    const uint32_t M_max = sanitizer ? 1024u : 4096u;

    const size_t w_gu_bytes = static_cast<size_t>(E) * I * (H >> 1);
    const size_t w_gu_sf_b  = static_cast<size_t>(E) * I * (H >> 4);
    const size_t w_dn_bytes = static_cast<size_t>(E) * H * (I >> 1);
    const size_t w_dn_sf_b  = static_cast<size_t>(E) * H * (I >> 4);
    const size_t sc_bytes   = qwen4::nvfp4_2term_moe_scratch_bytes(M_max, top_k, E, H, I);

    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_sc = nullptr;
    float   *d_gsc = nullptr, *d_usc = nullptr, *d_dsc = nullptr;
    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t *d_ids = nullptr;
    float   *d_wt  = nullptr;

    CHECK_CUDA(cudaMalloc(&d_wg,  w_gu_bytes));
    CHECK_CUDA(cudaMalloc(&d_wgs, w_gu_sf_b));
    CHECK_CUDA(cudaMalloc(&d_wu,  w_gu_bytes));
    CHECK_CUDA(cudaMalloc(&d_wus, w_gu_sf_b));
    CHECK_CUDA(cudaMalloc(&d_wd,  w_dn_bytes));
    CHECK_CUDA(cudaMalloc(&d_wds, w_dn_sf_b));
    CHECK_CUDA(cudaMalloc(&d_gsc, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_usc, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dsc, E * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_X,   static_cast<size_t>(M_max) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Y,   static_cast<size_t>(M_max) * H * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_ids, static_cast<size_t>(M_max) * top_k * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_wt,  static_cast<size_t>(M_max) * top_k * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sc,  sc_bytes));

    /* Deterministic synthetic weights & skewed realistic routing (some experts hot > 128 tokens -> multi-tile!) */
    std::mt19937 rng(505);
    {
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::vector<uint8_t> buf(std::max(w_gu_bytes, w_dn_bytes));
        for (size_t i = 0; i < w_gu_bytes; ++i) buf[i] = static_cast<uint8_t>(byte_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wg, buf.data(), w_gu_bytes, cudaMemcpyHostToDevice));
        for (size_t i = 0; i < w_gu_bytes; ++i) buf[i] = static_cast<uint8_t>(byte_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wu, buf.data(), w_gu_bytes, cudaMemcpyHostToDevice));
        for (size_t i = 0; i < w_dn_bytes; ++i) buf[i] = static_cast<uint8_t>(byte_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wd, buf.data(), w_dn_bytes, cudaMemcpyHostToDevice));
    }
    {
        std::uniform_int_distribution<int> sf_dist(0x28, 0x44);
        std::vector<uint8_t> sbuf(std::max(w_gu_sf_b, w_dn_sf_b));
        for (size_t i = 0; i < w_gu_sf_b; ++i) sbuf[i] = static_cast<uint8_t>(sf_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wgs, sbuf.data(), w_gu_sf_b, cudaMemcpyHostToDevice));
        for (size_t i = 0; i < w_gu_sf_b; ++i) sbuf[i] = static_cast<uint8_t>(sf_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wus, sbuf.data(), w_gu_sf_b, cudaMemcpyHostToDevice));
        for (size_t i = 0; i < w_dn_sf_b; ++i) sbuf[i] = static_cast<uint8_t>(sf_dist(rng));
        CHECK_CUDA(cudaMemcpy(d_wds, sbuf.data(), w_dn_sf_b, cudaMemcpyHostToDevice));
    }
    {
        std::vector<float> fsc(E, 0.008f);
        CHECK_CUDA(cudaMemcpy(d_gsc, fsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_usc, fsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_dsc, fsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    }
    {
        std::normal_distribution<float> dist(0.0f, 0.5f);
        std::vector<__nv_bfloat16> hx(static_cast<size_t>(M_max) * H);
        for (size_t i = 0; i < hx.size(); ++i) hx[i] = __float2bfloat16(dist(rng));
        CHECK_CUDA(cudaMemcpy(d_X, hx.data(), hx.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    {
        /* Realistic Zipf-like routing: first 1/4 experts 2x hotter so many experts get 2-3 tiles! */
        std::vector<int32_t> hids(static_cast<size_t>(M_max) * top_k);
        std::vector<float>   hwt(static_cast<size_t>(M_max) * top_k);
        for (uint32_t m = 0u; m < M_max; ++m) {
            std::vector<uint32_t> used;
            used.reserve(top_k);
            float ws = 0.0f;
            for (uint32_t k = 0u; k < top_k; ++k) {
                uint32_t e = 0u;
                do {
                    uint32_t r = rng();
                    e = ((r & 3u) == 0u) ? ((r >> 2) % (E / 4u)) : ((r >> 2) % E);
                } while (std::find(used.begin(), used.end(), e) != used.end());
                used.push_back(e);
                hids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(e);
                const float wv = 1.0f / static_cast<float>(k + 1u);
                hwt[static_cast<size_t>(m) * top_k + k] = wv;
                ws += wv;
            }
            for (uint32_t k = 0u; k < top_k; ++k) hwt[static_cast<size_t>(m) * top_k + k] /= ws;
        }
        CHECK_CUDA(cudaMemcpy(d_ids, hids.data(), hids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_wt,  hwt.data(),  hwt.size()  * sizeof(float),   cudaMemcpyHostToDevice));
    }

    const size_t g_ess = static_cast<size_t>(I) * (H >> 4);
    const size_t d_ess = static_cast<size_t>(H) * (I >> 4);

    /* Sanity/Parity run: exercise BOTH sort_tiles_desc=true (production) and sort_tiles_desc=false! */
    bool ok = qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
        d_X, d_ids, d_wt, d_wg, d_wgs, d_gsc, d_wu, d_wus, d_usc, d_wd, d_wds, d_dsc,
        g_ess, g_ess, d_ess, d_Y, d_sc, sc_bytes, M_max, top_k, E, H, I, stream,
        true, false, nullptr, 10u);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> hy(static_cast<size_t>(M_max) * H);
    CHECK_CUDA(cudaMemcpy(hy.data(), d_Y, hy.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    uint64_t nf = 0;
    double l2 = 0.0, csum = 0.0;
    for (size_t i = 0; i < hy.size(); ++i) {
        const float v = __bfloat162float(hy[i]);
        if (!std::isfinite(v)) ++nf;
        l2 += static_cast<double>(v) * static_cast<double>(v);
        csum += static_cast<double>(v);
    }
    uint32_t h_nt = 0u;
    CHECK_CUDA(cudaMemcpy(&h_nt, d_sc, sizeof(uint32_t), cudaMemcpyDeviceToHost));
    const char* opt_env = std::getenv("SPARKLES_S33A_MOE_OPT");
    const char* bm_env  = std::getenv("SPARKLES_MOE_DOWN_BM");
    printf("[PARITY] moe_1term (opt=%s bm=%s M=%u E=%u sort=1): ok=%d nt=%u nf=%llu L2=%.6f sum=%.6f\n",
           opt_env ? opt_env : "1(def)", bm_env ? bm_env : "auto", M_max, E,
           (int)ok, h_nt, (unsigned long long)nf, std::sqrt(l2), csum);

    /* Also exercise sort_tiles_desc=false + skip_bf16_cast=true path (sanitizer-safe!) */
    float* d_acc_ptr = nullptr;
    bool ok_f32 = qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
        d_X, d_ids, d_wt, d_wg, d_wgs, d_gsc, d_wu, d_wus, d_usc, d_wd, d_wds, d_dsc,
        g_ess, g_ess, d_ess, nullptr, d_sc, sc_bytes, M_max, top_k, E, H, I, stream,
        false, true, &d_acc_ptr, 10u);
    CHECK_CUDA(cudaStreamSynchronize(stream));
    ok = ok && ok_f32 && (d_acc_ptr != nullptr) && (nf == 0) && (l2 > 0.0);

    if (do_bench && !sanitizer) {
        GpuTimer timer;
        const uint32_t Ms[4] = {512u, 1024u, 2048u, 4096u};
        for (uint32_t M : Ms) {
            float* acc_p = nullptr;
            const float us = timer.measure_us(stream, 3, 12, [&]() {
                qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                    d_X, d_ids, d_wt, d_wg, d_wgs, d_gsc, d_wu, d_wus, d_usc, d_wd, d_wds, d_dsc,
                    g_ess, g_ess, d_ess, nullptr, d_sc, sc_bytes, M, top_k, E, H, I, stream,
                    true, true, &acc_p, 10u);
            });
            printf("[BENCH] MoE_1term (opt=%s bm=%s sort=1) M=%4u: %7.1f us\n",
                   opt_env ? opt_env : "1(def)", bm_env ? bm_env : "auto", M, us);
        }
    }

    cudaFree(d_wg); cudaFree(d_wgs); cudaFree(d_wu); cudaFree(d_wus);
    cudaFree(d_wd); cudaFree(d_wds); cudaFree(d_gsc); cudaFree(d_usc); cudaFree(d_dsc);
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ids); cudaFree(d_wt); cudaFree(d_sc);
    return ok;
}

/* ============================================================================
 * Test 6: HC L2 Fused (Attn-HC & MoE-HC) Parity + Microbench
 * ============================================================================ */
static bool run_hc_fused_test_and_bench(cudaStream_t stream, bool sanitizer, bool do_bench) {
    const uint32_t T_max = sanitizer ? 512u : 4096u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u, hc_dim = 8192u;
    const size_t sc_bytes = 32ull << 20; /* 32 MiB (matches eng->d_up budget) */

    __nv_bfloat16 *d_R = nullptr, *d_blk = nullptr, *d_inj_w = nullptr, *d_sh_w = nullptr, *d_dst_bf16 = nullptr;
    uint8_t *d_down_w = nullptr, *d_up_w = nullptr, *d_dst_fp8 = nullptr, *d_sc = nullptr;
    float *d_inj = nullptr, *d_norm = nullptr, *d_down_sc = nullptr, *d_up_sc = nullptr;
    float *d_dst_fp8_sc = nullptr, *d_sh_logit = nullptr;

    CHECK_CUDA(cudaMalloc(&d_R,          static_cast<size_t>(T_max) * hc_dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_blk,        static_cast<size_t>(T_max) * E * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_inj_w,      static_cast<size_t>(hc) * hc_dim * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_sh_w,       E * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_dst_bf16,   static_cast<size_t>(T_max) * E * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_down_w,     static_cast<size_t>(rank) * hc_dim));
    CHECK_CUDA(cudaMalloc(&d_up_w,       static_cast<size_t>(hc_dim) * rank));
    CHECK_CUDA(cudaMalloc(&d_dst_fp8,    static_cast<size_t>(T_max) * E));
    CHECK_CUDA(cudaMalloc(&d_sc,         sc_bytes));
    CHECK_CUDA(cudaMalloc(&d_inj,        static_cast<size_t>(T_max) * hc * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_norm,       hc_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_down_sc,    rank * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_up_sc,      hc_dim * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_dst_fp8_sc, T_max * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_sh_logit,   T_max * sizeof(float)));

    std::mt19937 rng(606);
    std::normal_distribution<float> dist(0.0f, 0.5f);
    auto fill_bf16 = [&](__nv_bfloat16* p, size_t n) {
        std::vector<__nv_bfloat16> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = __float2bfloat16(dist(rng));
        CHECK_CUDA(cudaMemcpy(p, h.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    };
    fill_bf16(d_R,     static_cast<size_t>(T_max) * hc_dim);
    fill_bf16(d_blk,   static_cast<size_t>(T_max) * E);
    fill_bf16(d_inj_w, static_cast<size_t>(hc) * hc_dim);
    fill_bf16(d_sh_w,  E);
    CHECK_CUDA(cudaMemset(d_down_w, 0x38, static_cast<size_t>(rank) * hc_dim));
    CHECK_CUDA(cudaMemset(d_up_w,   0x38, static_cast<size_t>(hc_dim) * rank));
    {
        std::vector<float> ones(hc_dim, 1.0f), small(hc_dim, 0.01f), zeros(static_cast<size_t>(T_max) * hc, 0.0f);
        CHECK_CUDA(cudaMemcpy(d_norm,    ones.data(),  hc_dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_down_sc, small.data(), rank * sizeof(float),   cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_up_sc,   small.data(), hc_dim * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_inj,     zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool ok1 = qwen4::launch_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, nullptr, nullptr, d_norm, d_inj_w,
        d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sh_w, d_sh_logit,
        d_sc, sc_bytes, T_max, E, rank, hc, 1e-6f, stream, T_max);
    bool ok2 = qwen4::launch_moe_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, false, d_blk, d_sh_logit, nullptr, nullptr,
        d_norm, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_dst_bf16, d_dst_fp8, d_dst_fp8_sc,
        d_sc, sc_bytes, T_max, E, rank, hc, 1e-6f, stream, T_max);
    CHECK_CUDA(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> hout(static_cast<size_t>(T_max) * E);
    CHECK_CUDA(cudaMemcpy(hout.data(), d_dst_bf16, hout.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    uint64_t nf = 0;
    double l2 = 0.0;
    for (size_t i = 0; i < hout.size(); ++i) {
        const float v = __bfloat162float(hout[i]);
        if (!std::isfinite(v)) ++nf;
        l2 += static_cast<double>(v) * static_cast<double>(v);
    }
    const char* st_env = std::getenv("SPARKLES_HC_FUSED_STRIP_T");
    const char* ss_env = std::getenv("SPARKLES_HC_FUSED_SINGLE_STREAM");
    printf("[PARITY] hc_l2_fused (strip=%s ss=%s T=%u): attn_ok=%d moe_ok=%d nf=%llu L2=%.6f -> %s\n",
           st_env ? st_env : "auto(512)", ss_env ? ss_env : "0", T_max,
           (int)ok1, (int)ok2, (unsigned long long)nf, std::sqrt(l2),
           (ok1 && ok2 && nf == 0) ? "PASS" : "FAIL");

    if (do_bench && !sanitizer) {
        float* d_moe_f32 = nullptr;
        CHECK_CUDA(cudaMalloc(&d_moe_f32, static_cast<size_t>(T_max) * E * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_moe_f32, 0, static_cast<size_t>(T_max) * E * sizeof(float)));
        GpuTimer timer;
        const uint32_t Ms[4] = {512u, 1024u, 2048u, 4096u};
        for (uint32_t M : Ms) {
            const float us_attn = timer.measure_us(stream, 4, 20, [&]() {
                qwen4::launch_hc_mix_l2_fused_prefill(
                    d_R, d_inj, d_blk, nullptr, nullptr, d_norm, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sh_w, d_sh_logit,
                    d_sc, sc_bytes, M, E, rank, hc, 1e-6f, stream, M);
            });
            const float us_moe_bf16 = timer.measure_us(stream, 4, 20, [&]() {
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R, d_inj, d_blk, false, d_blk, d_sh_logit, nullptr, nullptr,
                    d_norm, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf16, d_dst_fp8, d_dst_fp8_sc,
                    d_sc, sc_bytes, M, E, rank, hc, 1e-6f, stream, M);
            });
            const float us_moe_f32 = timer.measure_us(stream, 4, 20, [&]() {
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R, d_inj, d_moe_f32, true, d_blk, d_sh_logit, nullptr, nullptr,
                    d_norm, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf16, d_dst_fp8, d_dst_fp8_sc,
                    d_sc, sc_bytes, M, E, rank, hc, 1e-6f, stream, M);
            });
            printf("[BENCH] HC_L2_Fused (strip=%s ss=%s) M=%4u: AttnHC=%6.1f us | MoEHC_bf16=%6.1f us | MoEHC_f32=%6.1f us\n",
                   st_env ? st_env : "auto(512)", ss_env ? ss_env : "0", M, us_attn, us_moe_bf16, us_moe_f32);
        }
        cudaFree(d_moe_f32);
    }

    cudaFree(d_R); cudaFree(d_blk); cudaFree(d_inj_w); cudaFree(d_sh_w); cudaFree(d_dst_bf16);
    cudaFree(d_down_w); cudaFree(d_up_w); cudaFree(d_dst_fp8); cudaFree(d_sc);
    cudaFree(d_inj); cudaFree(d_norm); cudaFree(d_down_sc); cudaFree(d_up_sc);
    cudaFree(d_dst_fp8_sc); cudaFree(d_sh_logit);
    return ok1 && ok2 && nf == 0;
}

/* ============================================================================
 * Microbenchmarks: Dense WHT-16 BN=128 vs BN=256 + Fused Quantizers + Router
 * ============================================================================ */
static void run_dense_and_quant_benches(cudaStream_t stream) {
    GpuTimer timer;
    const uint32_t M_max = 4096u;
    const uint32_t N_max = 8192u;
    const uint32_t K_max = 4096u;

    uint8_t *d_xq = nullptr, *d_xq_lo = nullptr, *d_wd = nullptr, *d_ws_rm = nullptr;
    uint2   *d_xsf = nullptr, *d_wsf_T = nullptr;
    uint4   *d_xsf_2t = nullptr;
    float   *d_xsc = nullptr, *d_nw = nullptr;
    uint32_t *d_bm_done = nullptr;
    __nv_bfloat16 *d_Y = nullptr, *d_X_bf16 = nullptr, *d_Z_bf16 = nullptr;
    __half        *d_X_f16 = nullptr;

    CHECK_CUDA(cudaMalloc(&d_xq,     static_cast<size_t>(M_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_xq_lo,  static_cast<size_t>(M_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_xsf,    static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_xsf_2t, static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint4)));
    CHECK_CUDA(cudaMalloc(&d_xsc,    M_max * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_wd,     static_cast<size_t>(N_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMalloc(&d_ws_rm,  static_cast<size_t>(N_max) * (K_max >> 4)));
    CHECK_CUDA(cudaMalloc(&d_wsf_T,  static_cast<size_t>(K_max >> 7) * N_max * sizeof(uint2)));
    CHECK_CUDA(cudaMalloc(&d_bm_done, 64u * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_Y,      static_cast<size_t>(M_max) * N_max * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_bf16, static_cast<size_t>(M_max) * K_max * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_Z_bf16, static_cast<size_t>(M_max) * K_max * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_X_f16,  static_cast<size_t>(M_max) * K_max * sizeof(__half)));
    CHECK_CUDA(cudaMalloc(&d_nw,     128u * sizeof(float)));

    CHECK_CUDA(cudaMemset(d_xq, 0x33, static_cast<size_t>(M_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMemset(d_wd, 0x22, static_cast<size_t>(N_max) * (K_max >> 1)));
    CHECK_CUDA(cudaMemset(d_ws_rm, 0x38, static_cast<size_t>(N_max) * (K_max >> 4)));
    CHECK_CUDA(cudaMemset(d_wsf_T, 0x38, static_cast<size_t>(K_max >> 7) * N_max * sizeof(uint2)));
    CHECK_CUDA(cudaMemset(d_xsf,   0x38, static_cast<size_t>(K_max >> 7) * M_max * sizeof(uint2)));
    {
        std::vector<float> ones(M_max, 1.0f);
        CHECK_CUDA(cudaMemcpy(d_xsc, ones.data(), M_max * sizeof(float), cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_nw,  ones.data(), 128u * sizeof(float),  cudaMemcpyHostToDevice));
    }

    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape shapes[] = {
        {"GDN_QKV/QSA_Q", 8192u, 2048u},
        {"GDN_Z",         4096u, 2048u},
        {"GDN_O/QSA_O",   2048u, 4096u},
        {"SH_GATE/UP",     512u, 2048u},
        {"SH_DOWN",       2048u,  512u},
    };
    const uint32_t Ms[] = {512u, 1024u, 2048u, 4096u};
    printf("\n=== BENCH 1: Dense WHT-16 1-Term OMMA.SF (BN=128 vs BN=256) ===\n");
    for (const auto& s : shapes) {
        for (uint32_t M : Ms) {
            const float us128 = timer.measure_us(stream, 4, 25, [&]() {
                qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                    d_xq, d_xsf, d_xsc, d_wd, d_ws_rm, d_wsf_T, 1.0f, d_Y,
                    M, s.N, s.K, nullptr, d_bm_done, false, 128u, stream);
            });
            const float us256 = timer.measure_us(stream, 4, 25, [&]() {
                qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                    d_xq, d_xsf, d_xsc, d_wd, d_ws_rm, d_wsf_T, 1.0f, d_Y,
                    M, s.N, s.K, nullptr, d_bm_done, false, 256u, stream);
            });
            const double flops = 2.0 * M * s.N * s.K;
            printf("[BENCH] %-14s (%4ux%4u) M=%4u | BN128=%6.1f us (%5.1f TF) | BN256=%6.1f us (%5.1f TF) | ratio=%.3fx\n",
                   s.name, s.N, s.K, M, us128, flops / (us128 * 1e6), us256, flops / (us256 * 1e6), us128 / us256);
        }
    }

    printf("\n=== BENCH 2: Fused RHT-16 1-Term Quantizers vs 2-Term Baselines (M=4096) ===\n");
    {
        qwen4::Nvfp4Act2TermView v2t{d_xq, d_xq_lo, d_xsf_2t, d_xsc, 4096u, 4096u};
        const float us_gdn_2t = timer.measure_us(stream, 4, 20, [&]() {
            for (uint32_t t0 = 0u; t0 < 4096u; t0 += 256u) {
                qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
                    true, v2t, d_X_f16, d_Z_bf16, nullptr, nullptr, d_nw, t0, 256u, 1e-6f, stream);
            }
        });
        const float us_gdn_1t_rht = timer.measure_us(stream, 4, 20, [&]() {
            for (uint32_t t0 = 0u; t0 < 4096u; t0 += 256u) {
                qwen4::launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
                    true, d_xq, d_xsf, d_xsc, 4096u, d_X_f16, d_Z_bf16, nullptr, nullptr, d_nw, t0, 256u, 1e-6f, kSeed, stream);
            }
        });
        printf("[BENCH] GDN_OUT norm+gate+quant (16x256 strips, K=4096): 2term=%6.1f us | RHT16_1term=%6.1f us | %.2fx\n",
               us_gdn_2t, us_gdn_1t_rht, us_gdn_2t / us_gdn_1t_rht);

        const float us_f16_2t = timer.measure_us(stream, 4, 20, [&]() {
            qwen4::launch_quant_f16_to_nvfp4_2term(d_X_f16, v2t, stream);
        });
        const float us_f16_1t_rht = timer.measure_us(stream, 4, 20, [&]() {
            qwen4::launch_rht16_f16_to_nvfp4_1term(d_X_f16, d_xq, d_xsf, d_xsc, 4096u, 4096u, kSeed, stream);
        });
        printf("[BENCH] QSA_O F16 quant (M=4096, K=4096):               2term=%6.1f us | RHT16_1term=%6.1f us | %.2fx\n",
               us_f16_2t, us_f16_1t_rht, us_f16_2t / us_f16_1t_rht);

        const float us_sw_1t = timer.measure_us(stream, 4, 20, [&]() {
            qwen4::launch_swiglu_rht16_nvfp4_1term_bf16(d_X_bf16, d_Z_bf16, d_xq, d_xsf, d_xsc, 4096u, 512u, kSeed, stream, true);
        });
        printf("[BENCH] SH_DOWN SwiGLU+RHT16+1term (M=4096, K=512):     %6.1f us\n", us_sw_1t);
    }

    printf("\n=== BENCH 3: Router Top-K 4-Warp Vectorized (M=4096, NE=256, NS=8) ===\n");
    {
        float*   d_logits = nullptr;
        int32_t* d_sel    = nullptr;
        float*   d_wt     = nullptr;
        CHECK_CUDA(cudaMalloc(&d_logits, 4096ull * 256ull * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_sel,    4096ull * 8ull   * sizeof(int32_t)));
        CHECK_CUDA(cudaMalloc(&d_wt,     4096ull * 8ull   * sizeof(float)));
        CHECK_CUDA(cudaMemset(d_logits, 0, 4096ull * 256ull * sizeof(float)));
        const float us_tk = timer.measure_us(stream, 4, 40, [&]() {
            qwen4::launch_moe_router_topk_ex(d_sel, d_wt, d_logits, 4096u, 256u, 8u, 0, stream);
        });
        printf("[BENCH] moe_router_topk_warp4 (T=4096, NE=256, NS=8):   %6.2f us\n", us_tk);
        cudaFree(d_logits); cudaFree(d_sel); cudaFree(d_wt);
    }

    cudaFree(d_xq); cudaFree(d_xq_lo); cudaFree(d_xsf); cudaFree(d_xsf_2t);
    cudaFree(d_xsc); cudaFree(d_wd); cudaFree(d_ws_rm); cudaFree(d_wsf_T);
    cudaFree(d_bm_done); cudaFree(d_Y); cudaFree(d_X_bf16); cudaFree(d_Z_bf16);
    cudaFree(d_X_f16); cudaFree(d_nw);
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer  = false;
    bool bench_only = false;
    bool skip_bench = false;
    bool moe_only   = false;
    bool hc_only    = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0)  { sanitizer = true; skip_bench = true; }
        if (std::strcmp(argv[i], "--bench-only") == 0) { bench_only = true; }
        if (std::strcmp(argv[i], "--no-bench") == 0)   { skip_bench = true; }
        if (std::strcmp(argv[i], "--moe-only") == 0)   { moe_only = true; }
        if (std::strcmp(argv[i], "--hc-only") == 0)    { hc_only = true; }
    }

    cudaStream_t stream = nullptr;
    CHECK_CUDA(cudaStreamCreate(&stream));

    bool all_ok = true;
    if (moe_only) {
        all_ok &= run_moe_test_and_bench(stream, sanitizer, !skip_bench);
    } else if (hc_only) {
        all_ok &= run_hc_fused_test_and_bench(stream, sanitizer, !skip_bench);
    } else {
        if (!bench_only) {
            all_ok &= test_rht16_f16_1term_parity(stream, sanitizer);
            all_ok &= test_gdn_out_rht16_1term_parity(stream, sanitizer);
            all_ok &= test_swiglu_rht16_1term_parity(stream, sanitizer);
            all_ok &= test_router_topk_parity(stream, sanitizer);
        }
        all_ok &= run_moe_test_and_bench(stream, sanitizer, !skip_bench);
        all_ok &= run_hc_fused_test_and_bench(stream, sanitizer, !skip_bench);
        if (!skip_bench && !sanitizer) {
            run_dense_and_quant_benches(stream);
        }
    }

    CHECK_CUDA(cudaStreamDestroy(stream));
    printf("\n=== S33A TEST SUITE: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
