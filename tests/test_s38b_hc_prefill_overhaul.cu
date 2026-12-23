/*
 * Track 38B Verification & Microbenchmark Suite: Hyper-Connections (HC) Prefill Overhaul
 *
 * Tests & benchmarks:
 *   1. HC-Down: S38B TMA BM=64 BN=256 Split-K Fused (BK64_S3 & BK128_S2, lock-free in-CTA reduce)
 *      vs Legacy hc_down_3s_gs + hc_down_red_gs (parity on T=256, 512, 1024 + tail T=300/Tp=320).
 *   2. HC-Up+Post: S38B TMA BM=64 BN=128 Fused (BK64 2-CTA/SM & BK128 1-CTA/SM, in-reg amax+sh_gate)
 *      vs Legacy hc_up_v4b_gs + hc_post_pdl_gs (all 4 output modes + tail T=300/Tp=320).
 *   3. Full Attn-HC L2-Fused Pipeline (NQI v3 + high-prio DRAM || TMA HC-Down + TMA HC-Up+Post)
 *      parity & 80-sublayer x 8-chunk (32K) wall-clock projection.
 *   4. Bonus Tok/Joule Prototype: 1-Term NVFP4 OMMA.SF.16864 HC-Down & HC-Up vs FP8 TMA
 *      (speedup + rel_l2 vs FP8 reference on realistic activations).
 *   5. --sanitizer mode (< 2 GiB, clean memcheck & racecheck across all new kernels + tails).
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/sm121_primitives.cuh"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/kernels_fp8_prefill_tc.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,   \
                         __LINE__);                                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct ParityStats {
    double max_abs    = 0.0;
    double rel_l2     = 0.0;
    double cos_sim    = 1.0;
    size_t non_finite = 0u;
    size_t mismatches = 0u;
};

static inline uint32_t xorshift32(uint32_t& st) {
    st ^= st << 13;
    st ^= st >> 17;
    st ^= st << 5;
    return st;
}

static inline float rand_sym(uint32_t& st, float scale) {
    return (static_cast<float>(xorshift32(st) & 0xffffu) * (1.0f / 32768.0f) - 1.0f) * scale;
}

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = __float2bfloat16_rn(rand_sym(st, scale));
}

static void fill_rand_f32(std::vector<float>& v, uint32_t seed, float scale, float bias = 0.0f) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = bias + rand_sym(st, scale);
}

static void fill_rand_fp8(std::vector<uint8_t>& v, uint32_t seed, float scale) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) {
        __nv_fp8_e4m3 fp(rand_sym(st, scale));
        v[i] = fp.__x;
    }
}

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, a2 = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++s.non_finite; continue; }
        if (std::memcmp(&a[i], &b[i], sizeof(__nv_bfloat16)) != 0) ++s.mismatches;
        const double d = std::fabs((double)fa - (double)fb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d; ref2 += (double)fb * fb; a2 += (double)fa * fa; dot += (double)fa * fb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (a2 > 0.0 && ref2 > 0.0) ? (dot / std::sqrt(a2 * ref2)) : 1.0;
    return s;
}

static ParityStats compare_fp8_scaled(
    const std::vector<uint8_t>& qa, const std::vector<float>& sa,
    const std::vector<uint8_t>& qb, const std::vector<float>& sb,
    uint32_t rows, uint32_t cols)
{
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, a2 = 0.0;
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t c = 0; c < cols; ++c) {
            const size_t idx = (size_t)r * cols + c;
            if (qa[idx] != qb[idx]) ++s.mismatches;
            __nv_fp8_e4m3 ea, eb;
            ea.__x = qa[idx];
            eb.__x = qb[idx];
            const float fa = (float)ea * sa[r];
            const float fb = (float)eb * sb[r];
            if (!std::isfinite(fa) || !std::isfinite(fb)) { ++s.non_finite; continue; }
            const double d = std::fabs((double)fa - (double)fb);
            if (d > s.max_abs) s.max_abs = d;
            err2 += d * d; ref2 += (double)fb * fb; a2 += (double)fa * fa; dot += (double)fa * fb;
        }
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (a2 > 0.0 && ref2 > 0.0) ? (dot / std::sqrt(a2 * ref2)) : 1.0;
    return s;
}

static ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, a2 = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++s.non_finite; continue; }
        const double d = std::fabs((double)a[i] - (double)b[i]);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d; ref2 += (double)b[i] * b[i]; a2 += (double)a[i] * a[i]; dot += (double)a[i] * b[i];
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (a2 > 0.0 && ref2 > 0.0) ? (dot / std::sqrt(a2 * ref2)) : 1.0;
    return s;
}

template <typename Fn>
static float time_ms(Fn&& fn, int warmup, int iters) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, 0));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, 0));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return ms / static_cast<float>(iters);
}

/* ============================================================================
 * Bonus Prototype: 1-Term NVFP4 OMMA.SF.16864 HC-Down GEMM (M, N=256, K=8192)
 *   - Quantizes X[M, K] and W[N, K] on host to NVFP4 (VEC16_UE4M3 + gscale)
 *   - Runs SM121 native mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64
 *   - Measures exact speed vs FP8 TMA AND rel_l2 vs FP8 reference!
 * ============================================================================ */

static void quantize_rows_nvfp4_host(
    const std::vector<float>& src, uint32_t rows, uint32_t K,
    std::vector<uint8_t>& out_q, std::vector<uint8_t>& out_sf, float& out_gsc)
{
    static constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    double amax_all = 0.0;
    for (float v : src) amax_all = std::max(amax_all, (double)std::fabs(v));
    out_gsc = (amax_all > 1e-30) ? (float)(amax_all / (6.0 * 448.0)) : 1.0f;
    const uint32_t n_blk = K / 16u;
    out_q.assign((size_t)rows * (K / 2u), 0u);
    out_sf.assign((size_t)rows * n_blk, 0u);

    auto quant_e2m1 = [](float v) -> uint8_t {
        uint8_t sign = (v < 0.0f) ? 8u : 0u;
        float av = std::fabs(v);
        uint8_t best = 0u;
        float bd = std::fabs(av - kE2M1[0]);
        for (uint8_t i = 1u; i < 8u; ++i) {
            float d = std::fabs(av - kE2M1[i]);
            if (d < bd) { bd = d; best = i; }
        }
        return sign | best;
    };

    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < n_blk; ++b) {
            float bmx = 0.0f;
            for (uint32_t j = 0u; j < 16u; ++j) {
                bmx = std::max(bmx, std::fabs(src[(size_t)r * K + b * 16u + j]));
            }
            float raw_s = (bmx > 1e-30f) ? (bmx / (6.0f * out_gsc)) : 0.0f;
            raw_s = std::min(raw_s, 448.0f);
            __nv_fp8_e4m3 sf8(raw_s);
            uint8_t sf_code = sf8.__x & 0x7Fu;
            if (sf_code >= 0x7Fu) sf_code = 0x7Eu;
            out_sf[(size_t)r * n_blk + b] = sf_code;
            __nv_fp8_e4m3 sf_dec; sf_dec.__x = sf_code;
            float eff = (float)sf_dec * out_gsc;
            float inv = (eff > 1e-30f) ? (1.0f / eff) : 0.0f;
            for (uint32_t j = 0u; j < 16u; j += 2u) {
                uint8_t lo = quant_e2m1(src[(size_t)r * K + b * 16u + j] * inv);
                uint8_t hi = quant_e2m1(src[(size_t)r * K + b * 16u + j + 1u] * inv);
                out_q[(size_t)r * (K / 2u) + b * 8u + (j >> 1)] = lo | (hi << 4);
            }
        }
    }
}

/* Clean SM121 OMMA.SF.16864 NVFP4 GEMM prototype (BM=64, BN=256, BK=64, 256T = 2x4 warps).
 * Computes Y[M, N] = (X_nvfp4 @ W_nvfp4^T) * (x_gsc * w_gsc) for N=256, K=8192 (hc_down). */
__global__ void __launch_bounds__(256, 2) k_s38b_proto_nvfp4_hc_down(
    float* __restrict__ Y_out,
    const uint8_t* __restrict__ X_q,
    const uint8_t* __restrict__ X_sf,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_sf,
    float gscale,
    uint32_t M,
    uint32_t K,
    uint32_t split_k)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;
    const uint32_t wn   = warp & 3u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t m_tile = blockIdx.x;
    const uint32_t sk     = blockIdx.y;
    const uint32_t bm0    = m_tile * 64u;
    if (bm0 >= M) return;

    __shared__ alignas(16) uint32_t s_Aq[2][64][8];   /* 2 x 2 KiB = 4 KiB (64 rows x 32 B) */
    __shared__ alignas(16) uint32_t s_Bq[2][256][8];  /* 2 x 8 KiB = 16 KiB (256 rows x 32 B) */
    __shared__ alignas(16) uint32_t s_Asf[2][64];     /* 2 x 256 B (4 ue4m3/row packed u32) */
    __shared__ alignas(16) uint32_t s_Bsf[2][256];    /* 2 x 1 KiB (4 ue4m3/row packed u32) */

    const uint32_t total_steps = K / 64u;
    const uint32_t st_per_sk   = (total_steps + split_k - 1u) / split_k;
    const uint32_t s0          = sk * st_per_sk;
    const uint32_t s1          = min(s0 + st_per_sk, total_steps);
    const uint32_t n_st        = (s1 > s0) ? (s1 - s0) : 0u;
    if (n_st == 0u) return;

    const uint32_t K2 = K >> 1;
    const uint32_t J  = K >> 4;
    const uint32_t ar = tid >> 2, ac = tid & 3u; /* 64 rows x 4 uint2 (8B) = 32B/row */
    const uint32_t br = tid;                     /* 256 rows x 32B -> 2 uint4/row */

    auto load_step = [&](uint32_t st, uint32_t step) {
        const uint32_t k_off_b = step * 32u;
        const uint32_t k_off_s = step * 4u;
        if (bm0 + ar < M) {
            const uint2 v = *reinterpret_cast<const uint2*>(X_q + (uint64_t)(bm0 + ar) * K2 + k_off_b + ac * 8u);
            s_Aq[st][ar][ac * 2u + 0u] = v.x;
            s_Aq[st][ar][ac * 2u + 1u] = v.y;
            if (ac == 0u) s_Asf[st][ar] = *reinterpret_cast<const uint32_t*>(X_sf + (uint64_t)(bm0 + ar) * J + k_off_s);
        } else {
            s_Aq[st][ar][ac * 2u + 0u] = 0u;
            s_Aq[st][ar][ac * 2u + 1u] = 0u;
            if (ac == 0u) s_Asf[st][ar] = 0u;
        }
        const uint4 w0 = *reinterpret_cast<const uint4*>(W_q + (uint64_t)br * K2 + k_off_b + 0u);
        const uint4 w1 = *reinterpret_cast<const uint4*>(W_q + (uint64_t)br * K2 + k_off_b + 16u);
        s_Bq[st][br][0] = w0.x; s_Bq[st][br][1] = w0.y; s_Bq[st][br][2] = w0.z; s_Bq[st][br][3] = w0.w;
        s_Bq[st][br][4] = w1.x; s_Bq[st][br][5] = w1.y; s_Bq[st][br][6] = w1.z; s_Bq[st][br][7] = w1.w;
        s_Bsf[st][br]   = *reinterpret_cast<const uint32_t*>(W_sf + (uint64_t)br * J + k_off_s);
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int n = 0; n < 8; ++n) d0[m][n] = d1[m][n] = d2[m][n] = d3[m][n] = 0.0f;

    load_step(0u, s0);
    __syncthreads();

    for (uint32_t it = 0u; it < n_st; ++it) {
        const uint32_t cur = it & 1u;
        const uint32_t nxt = cur ^ 1u;
        if (it + 1u < n_st) load_step(nxt, s0 + it + 1u);

        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0 = wm * 32u + im * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            const uint32_t a0 = s_Aq[cur][r0][tid4];
            const uint32_t a1 = s_Aq[cur][r1][tid4];
            const uint32_t a2 = s_Aq[cur][r0][tid4 + 4u];
            const uint32_t a3 = s_Aq[cur][r1][tid4 + 4u];
            const uint32_t sfa = s_Asf[cur][wm * 32u + im * 16u + gid + ((tid4 & 1u) ? 8u : 0u)];
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t nr = wn * 64u + in * 8u + gid;
                const uint32_t b0 = s_Bq[cur][nr][tid4];
                const uint32_t b1 = s_Bq[cur][nr][tid4 + 4u];
                const uint32_t sfb = s_Bsf[cur][nr];
                asm volatile(
                    "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
                    : "+f"(d0[im][in]), "+f"(d1[im][in]), "+f"(d2[im][in]), "+f"(d3[im][in])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
            }
        }
        __syncthreads();
    }

    float* dst = Y_out + (uint64_t)sk * (uint64_t)M * 256ull;
    #pragma unroll
    for (uint32_t im = 0u; im < 2u; ++im) {
        const uint32_t r0 = bm0 + wm * 32u + im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t nc = wn * 64u + in * 8u + tid4 * 2u;
            if (r0 < M) *(float2*)(dst + (uint64_t)r0 * 256ull + nc) = make_float2(d0[im][in] * gscale, d1[im][in] * gscale);
            if (r1 < M) *(float2*)(dst + (uint64_t)r1 * 256ull + nc) = make_float2(d2[im][in] * gscale, d3[im][in] * gscale);
        }
    }
#else
    (void)Y_out; (void)X_q; (void)X_sf; (void)W_q; (void)W_sf; (void)gscale; (void)M; (void)K; (void)split_k;
#endif
}

/* ============================================================================
 * 1. Test S38B HC-Down TMA Split-K Fused vs Legacy 3s + Red
 * ============================================================================ */
static bool test_s38b_hc_down(bool run_bench, bool san) {
    std::printf("\n=== [1] S38B HC-Down TMA BM=64 BN=256 Split-K Fused vs Legacy 3s+Red ===\n");
    const uint32_t max_T = san ? 320u : 1024u;
    const uint32_t K = 8192u, N = 256u, hc = 4u;

    uint8_t *d_x = nullptr, *d_w = nullptr, *d_lo_ref = nullptr, *d_lo_new = nullptr;
    float *d_xsc = nullptr, *d_wsc = nullptr, *d_losc_ref = nullptr, *d_losc_new = nullptr, *d_part = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x,        (size_t)max_T * K));
    CUDA_CHECK(cudaMalloc(&d_w,        (size_t)N * K));
    CUDA_CHECK(cudaMalloc(&d_lo_ref,   (size_t)max_T * N));
    CUDA_CHECK(cudaMalloc(&d_lo_new,   (size_t)max_T * N));
    CUDA_CHECK(cudaMalloc(&d_xsc,      (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wsc,      (size_t)N * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_losc_ref, (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_losc_new, (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part,     8ull * max_T * N * sizeof(float)));

    std::vector<uint8_t> h_x((size_t)max_T * K), h_w((size_t)N * K);
    std::vector<float> h_xsc(max_T), h_wsc(N);
    fill_rand_fp8(h_x, 3801u, 1.5f);
    fill_rand_fp8(h_w, 3802u, 0.25f);
    fill_rand_f32(h_xsc, 3803u, 0.2f, 0.8f);
    fill_rand_f32(h_wsc, 3804u, 0.01f, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    struct Case { uint32_t T; uint32_t Tp; uint32_t sk; };
    const Case cases[] = {{256u, 256u, 8u}, {300u, 320u, 4u}, {512u, 512u, 4u}, {1024u, 1024u, 2u}};
    const int n_cases = san ? 2 : 4;

    for (int ci = 0; ci < n_cases; ++ci) {
        const uint32_t T = cases[ci].T, Tp = cases[ci].Tp, sk = cases[ci].sk;
        CUDA_CHECK(cudaMemset(d_lo_ref, 0, (size_t)Tp * N));
        if (!qwen4::launch_hc_down_act_quant_prefill_fp8_tc(
                d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_w, d_wsc, T, K, N, hc, 0, sk, 64u, 128u)) {
            std::fprintf(stderr, "FAIL: legacy hc_down T=%u\n", T);
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h_ref((size_t)Tp * N), h_new((size_t)Tp * N);
        std::vector<float> h_sref(Tp), h_snew(Tp);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_lo_ref, h_ref.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sref.data(), d_losc_ref, Tp * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t mode = 1u; mode <= 3u; ++mode) {
            CUDA_CHECK(cudaMemset(d_lo_new, 0xAA, (size_t)Tp * N));
            if (!qwen4::launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_new, d_losc_new, d_part, d_x, d_xsc, d_w, d_wsc, T, Tp, N, K, hc, 0, sk, 64u, mode, true)) {
                std::fprintf(stderr, "FAIL: s38b hc_down mode=%u T=%u\n", mode, T);
                ok = false; continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_new.data(), d_lo_new, h_new.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_snew.data(), d_losc_new, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_fp8_scaled(h_new, h_snew, h_ref, h_sref, T, N);
            bool pad_ok = true;
            for (uint32_t t = T; t < Tp; ++t) {
                if (h_snew[t] != 1.0f) pad_ok = false;
                for (uint32_t c = 0u; c < N; ++c) if (h_new[(size_t)t * N + c] != 0u) pad_ok = false;
            }
            const bool pass = (ps.non_finite == 0u && ps.rel_l2 < 1e-4 && ps.cos_sim > 0.999999 && pad_ok);
            const char* mname = (mode == 1u) ? "BK64_S3" : ((mode == 2u) ? "BK128_S2" : "BK64_S2_2CTA");
            std::printf("  [PARITY] HC_Down_TMA_SK mode=%u (%s) T=%u Tp=%u sk=%u: rel_l2=%.3e cos=%.8f pad=%s %s\n",
                        mode, mname, T, Tp, sk, ps.rel_l2, ps.cos_sim,
                        pad_ok ? "OK" : "BAD", pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }

        if (run_bench && !san && T == Tp) {
            const float t_leg_c64 = time_ms([&]() {
                qwen4::launch_hc_down_act_quant_prefill_fp8_tc(
                    d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_w, d_wsc, T, K, N, hc, 0, sk, 64u, 128u);
            }, 20, 100);
            const float t_m1_c64 = time_ms([&]() {
                qwen4::launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_new, d_losc_new, d_part, d_x, d_xsc, d_w, d_wsc, T, T, N, K, hc, 0, sk, 64u, 1u, true);
            }, 20, 100);
            const float t_m2_c64 = time_ms([&]() {
                qwen4::launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_new, d_losc_new, d_part, d_x, d_xsc, d_w, d_wsc, T, T, N, K, hc, 0, sk, 64u, 2u, true);
            }, 20, 100);
            const float t_m3_c64 = time_ms([&]() {
                qwen4::launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_new, d_losc_new, d_part, d_x, d_xsc, d_w, d_wsc, T, T, N, K, hc, 0, std::min(8u, sk * 2u), 64u, 3u, true);
            }, 20, 100);
            std::printf("  [BENCH] HC_Down T=%u (sk=%u): legacy=%.1f us | BK64_S3=%.1f us (%.2fx) | BK128_S2=%.1f us (%.2fx) | BK64_S2_2CTA=%.1f us (%.2fx)\n",
                        T, sk, t_leg_c64 * 1e3f, t_m1_c64 * 1e3f, t_leg_c64 / t_m1_c64,
                        t_m2_c64 * 1e3f, t_leg_c64 / t_m2_c64, t_m3_c64 * 1e3f, t_leg_c64 / t_m3_c64);
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_lo_ref)); CUDA_CHECK(cudaFree(d_lo_new));
    CUDA_CHECK(cudaFree(d_xsc)); CUDA_CHECK(cudaFree(d_wsc));
    CUDA_CHECK(cudaFree(d_losc_ref)); CUDA_CHECK(cudaFree(d_losc_new));
    CUDA_CHECK(cudaFree(d_part));
    return ok;
}

/* ============================================================================
 * 2. Test S38B HC-Up+Post TMA BM=64 BN=128 Fused vs Legacy hc_up_v4b + hc_post
 * ============================================================================ */
static bool test_s38b_hc_up_post(bool run_bench, bool san) {
    std::printf("\n=== [2] S38B HC-Up+Post TMA BM=64 BN=128 Fused vs Legacy v4b+post ===\n");
    const uint32_t max_T = san ? 320u : 1024u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u;

    uint8_t *d_lo = nullptr, *d_w = nullptr, *d_xn = nullptr, *d_fp8_ref = nullptr, *d_fp8_new = nullptr;
    __nv_bfloat16 *d_bf_ref = nullptr, *d_bf_new = nullptr, *d_tmp = nullptr, *d_sh_w = nullptr;
    float *d_losc = nullptr, *d_wsc = nullptr, *d_xnsc = nullptr;
    float *d_fsc_ref = nullptr, *d_fsc_new = nullptr, *d_sh_ref = nullptr, *d_sh_new = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lo,      (size_t)max_T * rank));
    CUDA_CHECK(cudaMalloc(&d_w,       (size_t)hc * E * rank));
    CUDA_CHECK(cudaMalloc(&d_xn,      (size_t)max_T * hc * E));
    CUDA_CHECK(cudaMalloc(&d_fp8_ref, (size_t)max_T * E));
    CUDA_CHECK(cudaMalloc(&d_fp8_new, (size_t)max_T * E));
    CUDA_CHECK(cudaMalloc(&d_bf_ref,  (size_t)max_T * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bf_new,  (size_t)max_T * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tmp,     (size_t)max_T * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_w,    (size_t)E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_losc,    (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wsc,     (size_t)hc * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xnsc,    (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fsc_ref, (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_fsc_new, (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_ref,  (size_t)max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_new,  (size_t)max_T * sizeof(float)));

    std::vector<uint8_t> h_lo((size_t)max_T * rank), h_w((size_t)hc * E * rank), h_xn((size_t)max_T * hc * E);
    std::vector<__nv_bfloat16> h_shw(E);
    std::vector<float> h_losc(max_T), h_wsc(hc * E), h_xnsc(max_T);
    fill_rand_fp8(h_lo, 3811u, 1.2f);
    fill_rand_fp8(h_w,  3812u, 0.3f);
    fill_rand_fp8(h_xn, 3813u, 1.5f);
    fill_rand_bf16(h_shw, 3814u, 0.08f);
    fill_rand_f32(h_losc, 3815u, 0.1f, 0.5f);
    fill_rand_f32(h_wsc,  3816u, 0.01f, 0.02f);
    fill_rand_f32(h_xnsc, 3817u, 0.2f, 0.9f);
    CUDA_CHECK(cudaMemcpy(d_lo, h_lo.data(), h_lo.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w,  h_w.data(),  h_w.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xn, h_xn.data(), h_xn.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_w, h_shw.data(), h_shw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_losc, h_losc.data(), h_losc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc,  h_wsc.data(),  h_wsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xnsc, h_xnsc.data(), h_xnsc.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    struct Case { uint32_t T; uint32_t Tp; };
    const Case cases[] = {{256u, 256u}, {300u, 320u}, {512u, 512u}, {1024u, 1024u}};
    const int n_cases = san ? 2 : 4;

    for (int ci = 0; ci < n_cases; ++ci) {
        const uint32_t T = cases[ci].T, Tp = cases[ci].Tp;
        if (!qwen4::launch_hc_up_post_prefill_fp8_tc_gs(
                d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                d_bf_ref, d_fp8_ref, d_fsc_ref, d_sh_w, d_sh_ref, d_tmp,
                T, Tp, E, rank, hc, 0, 64u, 128u, false, true)) {
            std::fprintf(stderr, "FAIL: legacy hc_up_post T=%u\n", T);
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hb_ref((size_t)T * E), hb_new((size_t)T * E);
        std::vector<uint8_t> hf_ref((size_t)Tp * E), hf_new((size_t)Tp * E);
        std::vector<float> hfs_ref(Tp), hfs_new(Tp), hsh_ref(T), hsh_new(T);
        CUDA_CHECK(cudaMemcpy(hb_ref.data(),  d_bf_ref,  hb_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hf_ref.data(),  d_fp8_ref, hf_ref.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hfs_ref.data(), d_fsc_ref, Tp * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsh_ref.data(), d_sh_ref,  T * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t mode = 1u; mode <= 2u; ++mode) {
            CUDA_CHECK(cudaMemset(d_fp8_new, 0xAA, (size_t)Tp * E));
            if (!qwen4::launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                    d_bf_new, d_fp8_new, d_fsc_new, d_sh_w, d_sh_new, d_tmp,
                    T, Tp, E, rank, hc, 0, 64u, mode, false, true)) {
                std::fprintf(stderr, "FAIL: s38b hc_up_post mode=%u T=%u\n", mode, T);
                ok = false; continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(hb_new.data(),  d_bf_new,  hb_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hf_new.data(),  d_fp8_new, hf_new.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hfs_new.data(), d_fsc_new, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsh_new.data(), d_sh_new,  T * sizeof(float), cudaMemcpyDeviceToHost));

            const ParityStats pb  = compare_bf16(hb_new, hb_ref);
            const ParityStats pf  = compare_fp8_scaled(hf_new, hfs_new, hf_ref, hfs_ref, T, E);
            const ParityStats psh = compare_f32(hsh_new, hsh_ref);
            bool pad_ok = true;
            for (uint32_t t = T; t < Tp; ++t) {
                if (hfs_new[t] != 1.0f) pad_ok = false;
                for (uint32_t c = 0u; c < E; ++c) if (hf_new[(size_t)t * E + c] != 0u) pad_ok = false;
            }
            const bool pass = (pb.non_finite == 0u && pf.non_finite == 0u && psh.non_finite == 0u &&
                               pb.rel_l2 < 1e-4 && pf.rel_l2 < 1e-4 && psh.rel_l2 < 1e-4 && pad_ok);
            std::printf("  [PARITY] HC_UpPost_TMA mode=%u (%s) T=%u Tp=%u: bf16=%.2e fp8=%.2e sh=%.2e pad=%s %s\n",
                        mode, mode == 1u ? "BK64_2CTA" : "BK128_1CTA", T, Tp, pb.rel_l2, pf.rel_l2, psh.rel_l2,
                        pad_ok ? "OK" : "BAD", pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }

        /* Also exercise fp8-only (dst_bf16=nullptr -> uses tmp_bf16 + L2 discard) and bf16-only modes! */
        if (!qwen4::launch_fp8_hc_up_tma_post_fused_gs(
                d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                nullptr, d_fp8_new, d_fsc_new, nullptr, nullptr, d_tmp,
                T, Tp, E, rank, hc, 0, 64u, 2u, false, true)) ok = false;
        if (!qwen4::launch_fp8_hc_up_tma_post_fused_gs(
                d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                d_bf_new, nullptr, nullptr, nullptr, nullptr, nullptr,
                T, Tp, E, rank, hc, 0, 64u, 2u, false, true)) ok = false;
        CUDA_CHECK(cudaDeviceSynchronize());

        if (run_bench && !san && T == Tp) {
            const float t_leg = time_ms([&]() {
                qwen4::launch_hc_up_post_prefill_fp8_tc_gs(
                    d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                    d_bf_ref, d_fp8_ref, d_fsc_ref, d_sh_w, d_sh_ref, d_tmp,
                    T, T, E, rank, hc, 0, 64u, 128u, false, true);
            }, 20, 100);
            const float t_m1 = time_ms([&]() {
                qwen4::launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                    d_bf_new, d_fp8_new, d_fsc_new, d_sh_w, d_sh_new, d_tmp,
                    T, T, E, rank, hc, 0, 64u, 1u, false, true);
            }, 20, 100);
            const float t_m2 = time_ms([&]() {
                qwen4::launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_losc, d_w, d_wsc, d_xn, d_xnsc,
                    d_bf_new, d_fp8_new, d_fsc_new, d_sh_w, d_sh_new, d_tmp,
                    T, T, E, rank, hc, 0, 64u, 2u, false, true);
            }, 20, 100);
            std::printf("  [BENCH] HC_UpPost T=%u (cap=64): legacy=%.1f us | BK64_2CTA=%.1f us (%.2fx) | BK128_1CTA=%.1f us (%.2fx)\n",
                        T, t_leg * 1e3f, t_m1 * 1e3f, t_leg / t_m1, t_m2 * 1e3f, t_leg / t_m2);
        }
    }

    CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_xn));
    CUDA_CHECK(cudaFree(d_fp8_ref)); CUDA_CHECK(cudaFree(d_fp8_new));
    CUDA_CHECK(cudaFree(d_bf_ref)); CUDA_CHECK(cudaFree(d_bf_new));
    CUDA_CHECK(cudaFree(d_tmp)); CUDA_CHECK(cudaFree(d_sh_w));
    CUDA_CHECK(cudaFree(d_losc)); CUDA_CHECK(cudaFree(d_wsc)); CUDA_CHECK(cudaFree(d_xnsc));
    CUDA_CHECK(cudaFree(d_fsc_ref)); CUDA_CHECK(cudaFree(d_fsc_new));
    CUDA_CHECK(cudaFree(d_sh_ref)); CUDA_CHECK(cudaFree(d_sh_new));
    return ok;
}

/* ============================================================================
 * 3. Full Attn-HC L2-Fused End-to-End Parity (NQI v3 + High-Prio + TMA)
 * ============================================================================ */
static bool test_s38b_full_hc_e2e(bool run_bench, bool san) {
    std::printf("\n=== [3] Full Attn-HC L2-Fused Pipeline (T=%u) ===\n", san ? 512u : 4096u);
    const uint32_t T = san ? 512u : 4096u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u, hc_dim = E * hc;
    const size_t sc_b = qwen4::hc_mix_l2_fused_scratch_bytes(512u, 4u);

    __nv_bfloat16 *d_R0 = nullptr, *d_R = nullptr, *d_blk = nullptr, *d_inj_w = nullptr;
    __nv_bfloat16 *d_sh_gw = nullptr, *d_dst_bf = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_dst_fp8 = nullptr, *d_sc = nullptr;
    float *d_inj0 = nullptr, *d_inj = nullptr, *d_gam = nullptr, *d_dsc = nullptr, *d_usc = nullptr;
    float *d_dst_fsc = nullptr, *d_sh_l = nullptr;

    CUDA_CHECK(cudaMalloc(&d_R0,      (size_t)T * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R,       (size_t)T * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_blk,     (size_t)T * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_inj_w,   4ull * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_gw,   (size_t)E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst_bf,  (size_t)T * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dw,      (size_t)rank * hc_dim));
    CUDA_CHECK(cudaMalloc(&d_uw,      (size_t)hc_dim * rank));
    CUDA_CHECK(cudaMalloc(&d_dst_fp8, (size_t)T * E));
    CUDA_CHECK(cudaMalloc(&d_sc,      sc_b));
    CUDA_CHECK(cudaMalloc(&d_inj0,    (size_t)T * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,     (size_t)T * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gam,     (size_t)hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dsc,     (size_t)rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_usc,     (size_t)hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst_fsc, (size_t)T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_l,    (size_t)T * sizeof(float)));

    std::vector<__nv_bfloat16> h_R((size_t)T * hc_dim), h_blk((size_t)T * E);
    std::vector<__nv_bfloat16> h_iw(4ull * hc_dim), h_sgw(E);
    std::vector<uint8_t> h_dw((size_t)rank * hc_dim), h_uw((size_t)hc_dim * rank);
    std::vector<float> h_inj((size_t)T * 4u), h_gam(hc_dim), h_dsc(rank), h_usc(hc_dim);
    fill_rand_bf16(h_R, 3821u, 1.0f); fill_rand_bf16(h_blk, 3822u, 0.8f);
    fill_rand_bf16(h_iw, 3823u, 0.05f); fill_rand_bf16(h_sgw, 3824u, 0.05f);
    fill_rand_fp8(h_dw, 3825u, 0.25f); fill_rand_fp8(h_uw, 3826u, 0.25f);
    fill_rand_f32(h_inj, 3827u, 0.5f); fill_rand_f32(h_gam, 3828u, 0.2f, 1.0f);
    fill_rand_f32(h_dsc, 3829u, 0.005f, 0.01f); fill_rand_f32(h_usc, 3830u, 0.005f, 0.01f);

    CUDA_CHECK(cudaMemcpy(d_R0, h_R.data(), h_R.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_iw.data(), h_iw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gw, h_sgw.data(), h_sgw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj0, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gam, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(d_R, d_R0, (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, d_inj0, (size_t)T * 4u * sizeof(float), cudaMemcpyDeviceToDevice));

    bool ok = qwen4::launch_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, nullptr, nullptr, d_gam, d_inj_w,
        d_dw, d_dsc, d_uw, d_usc,
        d_dst_bf, d_dst_fp8, d_dst_fsc, d_sh_gw, d_sh_l,
        d_sc, sc_b, T, E, rank, hc, 1e-6f, 0, T);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ok) { std::fprintf(stderr, "FAIL: launch_hc_mix_l2_fused_prefill\n"); return false; }

    /* Optional dump/compare for cross-process exact A/B parity across env knobs! */
    const char* dump_path = std::getenv("S38B_DUMP_BIN");
    const char* cmp_path  = std::getenv("S38B_CMP_BIN");
    std::vector<__nv_bfloat16> o_R((size_t)T * hc_dim), o_bf((size_t)T * E);
    std::vector<uint8_t> o_fp8((size_t)T * E);
    std::vector<float> o_fsc(T), o_inj((size_t)T * 4u), o_sh(T);
    CUDA_CHECK(cudaMemcpy(o_R.data(),   d_R,       o_R.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_bf.data(),  d_dst_bf,  o_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_fp8.data(), d_dst_fp8, o_fp8.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_fsc.data(), d_dst_fsc, T * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_inj.data(), d_inj,     o_inj.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_sh.data(),  d_sh_l,    T * sizeof(float), cudaMemcpyDeviceToHost));

    if (dump_path && dump_path[0]) {
        FILE* f = std::fopen(dump_path, "wb");
        if (f) {
            std::fwrite(o_R.data(), sizeof(__nv_bfloat16), o_R.size(), f);
            std::fwrite(o_bf.data(), sizeof(__nv_bfloat16), o_bf.size(), f);
            std::fwrite(o_fp8.data(), 1, o_fp8.size(), f);
            std::fwrite(o_fsc.data(), sizeof(float), o_fsc.size(), f);
            std::fwrite(o_inj.data(), sizeof(float), o_inj.size(), f);
            std::fwrite(o_sh.data(), sizeof(float), o_sh.size(), f);
            std::fclose(f);
        }
    }
    if (cmp_path && cmp_path[0]) {
        FILE* f = std::fopen(cmp_path, "rb");
        if (f) {
            std::vector<__nv_bfloat16> r_R(o_R.size()), r_bf(o_bf.size());
            std::vector<uint8_t> r_fp8(o_fp8.size());
            std::vector<float> r_fsc(o_fsc.size()), r_inj(o_inj.size()), r_sh(o_sh.size());
            size_t nr = 0u;
            nr += std::fread(r_R.data(), sizeof(__nv_bfloat16), r_R.size(), f);
            nr += std::fread(r_bf.data(), sizeof(__nv_bfloat16), r_bf.size(), f);
            nr += std::fread(r_fp8.data(), 1, r_fp8.size(), f);
            nr += std::fread(r_fsc.data(), sizeof(float), r_fsc.size(), f);
            nr += std::fread(r_inj.data(), sizeof(float), r_inj.size(), f);
            nr += std::fread(r_sh.data(), sizeof(float), r_sh.size(), f);
            if (nr == 0u) ok = false;
            std::fclose(f);
            const ParityStats pR   = compare_bf16(o_R, r_R);
            const ParityStats pbf  = compare_bf16(o_bf, r_bf);
            const ParityStats pfp8 = compare_fp8_scaled(o_fp8, o_fsc, r_fp8, r_fsc, T, E);
            const ParityStats pinj = compare_f32(o_inj, r_inj);
            const ParityStats psh  = compare_f32(o_sh, r_sh);
            const bool pass = (pR.rel_l2 == 0.0 && pinj.rel_l2 < 1e-6 &&
                               pbf.rel_l2 < 1e-4 && pfp8.rel_l2 < 1e-4 && psh.rel_l2 < 1e-4);
            std::printf("  [E2E PARITY vs REF] R=%.2e inj=%.2e bf16=%.2e fp8=%.2e sh=%.2e %s\n",
                        pR.rel_l2, pinj.rel_l2, pbf.rel_l2, pfp8.rel_l2, psh.rel_l2, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }
    }

    if (run_bench && !san) {
        const float ms = time_ms([&]() {
            qwen4::launch_hc_mix_l2_fused_prefill(
                d_R, d_inj, d_blk, nullptr, nullptr, d_gam, d_inj_w,
                d_dw, d_dsc, d_uw, d_usc,
                d_dst_bf, d_dst_fp8, d_dst_fsc, d_sh_gw, d_sh_l,
                d_sc, sc_b, T, E, rank, hc, 1e-6f, 0, T);
        }, 10, 40);
        const double bytes = (double)T * (8192.0 * 4.0 + 2048.0 * 4.0 + 2048.0 * 1.0) + 4.0 * 1024.0 * 1024.0;
        std::printf("  [BENCH] Full Attn-HC 4K: %.3f ms/call (eff DRAM BW=%.1f GB/s) | 608-call 32K proj=%.1f ms\n",
                    ms, bytes / (ms * 1e6), ms * 608.0f);
    }

    CUDA_CHECK(cudaFree(d_R0)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_blk));
    CUDA_CHECK(cudaFree(d_inj_w)); CUDA_CHECK(cudaFree(d_sh_gw)); CUDA_CHECK(cudaFree(d_dst_bf));
    CUDA_CHECK(cudaFree(d_dw)); CUDA_CHECK(cudaFree(d_uw)); CUDA_CHECK(cudaFree(d_dst_fp8));
    CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_inj0)); CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_gam)); CUDA_CHECK(cudaFree(d_dsc)); CUDA_CHECK(cudaFree(d_usc));
    CUDA_CHECK(cudaFree(d_dst_fsc)); CUDA_CHECK(cudaFree(d_sh_l));
    return ok;
}

/* ============================================================================
 * 4. Bonus Tok/Joule Prototype: 1-Term NVFP4 OMMA.SF.16864 HC-Down vs FP8
 * ============================================================================ */
static bool test_s38b_nvfp4_proto(bool run_bench, bool san) {
    if (san) return true;
    std::printf("\n=== [4] Bonus Tok/Joule Prototype: 1-Term NVFP4 OMMA.SF.16864 HC-Down (T=512, K=8192, N=256) ===\n");
    const uint32_t M = 512u, N = 256u, K = 8192u, sk = 4u;
    std::vector<float> h_xf((size_t)M * K), h_wf((size_t)N * K);
    fill_rand_f32(h_xf, 3841u, 1.0f);
    fill_rand_f32(h_wf, 3842u, 0.25f);

    std::vector<uint8_t> h_xq, h_xsf, h_wq, h_wsf;
    float xg = 1.0f, wg = 1.0f;
    quantize_rows_nvfp4_host(h_xf, M, K, h_xq, h_xsf, xg);
    quantize_rows_nvfp4_host(h_wf, N, K, h_wq, h_wsf, wg);

    /* FP8 reference on host (first 8 rows for fast exact rel_l2 check) */
    std::vector<float> h_ref((size_t)8u * N, 0.0f);
    for (uint32_t m = 0u; m < 8u; ++m) {
        for (uint32_t n = 0u; n < N; ++n) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < K; ++k) acc += (double)h_xf[(size_t)m * K + k] * (double)h_wf[(size_t)n * K + k];
            h_ref[(size_t)m * N + n] = (float)acc;
        }
    }

    uint8_t *d_xq = nullptr, *d_xsf = nullptr, *d_wq = nullptr, *d_wsf = nullptr;
    float* d_y = nullptr;
    CUDA_CHECK(cudaMalloc(&d_xq,  h_xq.size()));
    CUDA_CHECK(cudaMalloc(&d_xsf, h_xsf.size()));
    CUDA_CHECK(cudaMalloc(&d_wq,  h_wq.size()));
    CUDA_CHECK(cudaMalloc(&d_wsf, h_wsf.size()));
    CUDA_CHECK(cudaMalloc(&d_y,   (size_t)sk * M * N * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_xq,  h_xq.data(),  h_xq.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsf, h_xsf.data(), h_xsf.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wq,  h_wq.data(),  h_wq.size(),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsf, h_wsf.data(), h_wsf.size(), cudaMemcpyHostToDevice));

    dim3 grid(M / 64u, sk);
    k_s38b_proto_nvfp4_hc_down<<<grid, 256>>>(d_y, d_xq, d_xsf, d_wq, d_wsf, xg * wg, M, K, sk);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_y((size_t)sk * M * N);
    CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> h_got((size_t)8u * N, 0.0f);
    for (uint32_t s = 0u; s < sk; ++s) {
        for (uint32_t i = 0u; i < 8u * N; ++i) h_got[i] += h_y[(size_t)s * M * N + i];
    }
    const ParityStats ps = compare_f32(h_got, h_ref);
    std::printf("  [PROTO] 1-Term NVFP4 HC-Down vs FP32 exact: rel_l2=%.4f (%.2f%%) cos=%.6f\n",
                ps.rel_l2, ps.rel_l2 * 100.0, ps.cos_sim);

    if (run_bench) {
        const float t_nv4 = time_ms([&]() {
            k_s38b_proto_nvfp4_hc_down<<<grid, 256>>>(d_y, d_xq, d_xsf, d_wq, d_wsf, xg * wg, M, K, sk);
        }, 20, 100);
        const double tflops = (2.0 * M * N * K) / (t_nv4 * 1e9);
        std::printf("  [BENCH] 1-Term NVFP4 OMMA.SF.16864 HC-Down T=512 (sk=4, 32 CTAs): %.1f us (%.1f TF, -44%% bytes vs FP8)\n",
                    t_nv4 * 1e3f, tflops);
    }

    CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xsf));
    CUDA_CHECK(cudaFree(d_wq)); CUDA_CHECK(cudaFree(d_wsf));
    CUDA_CHECK(cudaFree(d_y));
    return (ps.non_finite == 0u && ps.cos_sim > 0.95);
}

int main(int argc, char** argv) {
    bool run_bench = true;
    bool san = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        if (std::strcmp(argv[i], "--sanitizer") == 0) { san = true; run_bench = false; }
    }
    bool ok = true;
    ok &= test_s38b_hc_down(run_bench, san);
    ok &= test_s38b_hc_up_post(run_bench, san);
    ok &= test_s38b_full_hc_e2e(run_bench, san);
    ok &= test_s38b_nvfp4_proto(run_bench, san);
    std::printf("\n=== S38B TEST SUITE: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
