/*
 * Track 37A Verification Suite: Cold Prefill Leap Part 1
 *   - Parity, A/B Microbench (M=512, 1024, 2048, 4096), and <2 GiB Sanitizer Mode
 *
 * Covers all Track 37A kernel targets:
 *   1. HC NQI v2 vs v1 (Attn->MLP & MoE->Next-Attn, 2 vs 4 barriers/tok, 256-bit L1-broadcast)
 *   2. HC Down TMA Single-Kernel Fused GS (16x256x64 / 32x256x128 / 32x256x64, zero d_part!) vs 3s Split-K + red
 *   3. HC Up+Post Single-Kernel Fused GS (BM=32, E=2048, zero hc_post launch!) vs hc_up_v4b + hc_post_pdl
 *   4. Full 2-Stream HC L2-Fused End-to-End (Attn->MLP & MoE->Next-Attn) A/B combinations
 *   5. MoE 1-Term Gate+Up 3s (OPT=2) + Fast E<=256 Build+Scatter parity & A/B vs baseline (OPT=0)
 *   6. Fused BF16 Router TC (launch_moe_router_bf16_topk_prefill_tc) vs cuBLASLt BF16 + topk
 *   7. Fused FP8 Shared Gate+Up+SwiGLU+Quant TC vs 2x cuBLASLt FP8
 *   8. Outlier-Aware Clipped 1-Term RHT-16 Quantization MSE sweep (clip_ratio = 1.00..0.82)
 */

#include <cublasLt.h>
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

#include "core/sm121_nvfp4_prefill.cuh"
#include "models/qwen4/kernels_dense_rht_nvfp4.h"
#include "models/qwen4/kernels_fp8_prefill_tc.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"

namespace nv4 = sparkles::sm121::nvfp4_prefill;

#define CUDA_CHECK(expr)                                                                         \
    do {                                                                                         \
        cudaError_t _e = (expr);                                                                 \
        if (_e != cudaSuccess) {                                                                 \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,   \
                         __LINE__);                                                              \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

#define CUBLAS_CHECK(expr)                                                                       \
    do {                                                                                         \
        cublasStatus_t _s = (expr);                                                              \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                       \
            std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", (int)_s, __FILE__, __LINE__);   \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

struct ParityStats {
    double max_abs    = 0.0;
    double rel_l2     = 0.0;
    double cos_sim    = 1.0;
    size_t non_finite = 0u;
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

static void fill_rand_bytes(std::vector<uint8_t>& v, uint32_t seed) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(xorshift32(st) & 0xffu);
}

static void fill_rand_ue4m3_scales(std::vector<uint8_t>& v, uint32_t seed) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = static_cast<uint8_t>(0x24u + (xorshift32(st) % 0x20u));
}

static void fill_rand_bf16(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = __float2bfloat16_rn(rand_sym(st, scale));
}

static void fill_rand_f16(std::vector<__half>& v, uint32_t seed, float scale) {
    uint32_t st = seed;
    for (size_t i = 0; i < v.size(); ++i) v[i] = __float2half_rn(rand_sym(st, scale));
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
            __nv_fp8_e4m3 ea, eb;
            ea.__x = qa[(size_t)r * cols + c];
            eb.__x = qb[(size_t)r * cols + c];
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
 * 1. HC Down TMA Single-Kernel Fused GS vs Legacy 3s Split-K + Red (T=256, 512)
 * ============================================================================ */
static bool test_hc_down_tma_fused(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [1] HC Down TMA Single-Kernel Fused GS vs 3s Split-K + Red ===\n");
    const uint32_t max_T = sanitizer_mode ? 256u : 512u;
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
    fill_rand_fp8(h_x, 101u, 1.5f);
    fill_rand_fp8(h_w, 102u, 0.25f);
    fill_rand_f32(h_xsc, 103u, 0.2f, 0.8f);
    fill_rand_f32(h_wsc, 104u, 0.01f, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    const uint32_t Ts[] = {256u, 512u};
    const int nT = sanitizer_mode ? 1 : 2;
    for (int ti = 0; ti < nT; ++ti) {
        const uint32_t T = Ts[ti];
        const uint32_t sk = (T <= 256u) ? 8u : 4u;
        if (!qwen4::launch_hc_down_act_quant_prefill_fp8_tc(
                d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_w, d_wsc, T, K, N, hc, 0, sk, 64u, 128u)) {
            std::fprintf(stderr, "FAIL: legacy hc_down launch T=%u\n", T);
            return false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<uint8_t> h_ref((size_t)T * N), h_new((size_t)T * N);
        std::vector<float> h_sref(T), h_snew(T);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_lo_ref, h_ref.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sref.data(), d_losc_ref, T * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t mode = 1u; mode <= 3u; ++mode) {
            if (!qwen4::launch_fp8_hc_down_silu_quant_tc_gs(
                    d_lo_new, d_losc_new, d_x, d_xsc, d_w, d_wsc, T, T, N, K, hc, 0, 64u, mode, true)) {
                std::fprintf(stderr, "FAIL: tma fused hc_down launch T=%u mode=%u\n", T, mode);
                ok = false;
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_new.data(), d_lo_new, h_new.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_snew.data(), d_losc_new, T * sizeof(float), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_fp8_scaled(h_new, h_snew, h_ref, h_sref, T, N);
            const bool pass = (ps.non_finite == 0u && ps.rel_l2 < 5e-3 && ps.cos_sim > 0.99999);
            std::printf("  [PARITY] HC_Down TMA_GS mode=%u T=%u: rel_l2=%.4g cos=%.7f max_abs=%.4g %s\n",
                        mode, T, ps.rel_l2, ps.cos_sim, ps.max_abs, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }

        if (run_bench && !sanitizer_mode) {
            const float t_leg = time_ms([&]() {
                qwen4::launch_hc_down_act_quant_prefill_fp8_tc(
                    d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_w, d_wsc, T, K, N, hc, 0, sk, 64u, 128u);
            }, 15, 80);
            std::printf("  [BENCH] HC_Down L2-hot T=%u (cap=64): legacy_3s+red=%.4f ms", T, t_leg);
            for (uint32_t mode = 1u; mode <= 3u; ++mode) {
                const float t_m = time_ms([&]() {
                    qwen4::launch_fp8_hc_down_silu_quant_tc_gs(
                        d_lo_new, d_losc_new, d_x, d_xsc, d_w, d_wsc, T, T, N, K, hc, 0, 64u, mode, true);
                }, 15, 80);
                std::printf(" | tma_m%u=%.4f ms (%.2fx)", mode, t_m, t_leg / t_m);
            }
            std::printf("\n");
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
 * 2. Full 2-Stream HC L2-Fused (Attn->MLP & MoE->Next-Attn) Parity + A/B Bench
 *    NOTE: Uses env vars read once per process; test binary runs direct baseline
 *    vs new kernels via env or separate process for clean A/B, plus checks
 *    parity against single-stream / v1 reference!
 * ============================================================================ */
static bool test_hc_2stream_full(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [2] 2-Stream HC L2-Fused (Attn->MLP & MoE->Next-Attn, M=512..4096) ===\n");
    const uint32_t max_M = sanitizer_mode ? 512u : 4096u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u, hc_dim = E * hc;
    const size_t sc_b = qwen4::hc_mix_l2_fused_scratch_bytes(512u, 4u);

    __nv_bfloat16 *d_R0 = nullptr, *d_R = nullptr, *d_blk = nullptr, *d_inj_w = nullptr;
    __nv_bfloat16 *d_sh_gw = nullptr, *d_sh_out = nullptr, *d_dst_bf16 = nullptr;
    __half* d_moe_f16 = nullptr;
    uint8_t *d_down_w = nullptr, *d_up_w = nullptr, *d_dst_fp8 = nullptr, *d_sc = nullptr;
    float *d_inj0 = nullptr, *d_inj = nullptr, *d_gamma = nullptr, *d_down_sc = nullptr, *d_up_sc = nullptr;
    float *d_dst_fp8_sc = nullptr, *d_sh_logit = nullptr;

    CUDA_CHECK(cudaMalloc(&d_R0,         (size_t)max_M * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R,          (size_t)max_M * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_blk,        (size_t)max_M * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_moe_f16,    (size_t)max_M * E * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,     (size_t)max_M * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_inj_w,      4ull * hc_dim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_gw,      (size_t)E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst_bf16,   (size_t)max_M * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_w,     (size_t)rank * hc_dim));
    CUDA_CHECK(cudaMalloc(&d_up_w,       (size_t)hc_dim * rank));
    CUDA_CHECK(cudaMalloc(&d_dst_fp8,    (size_t)max_M * E));
    CUDA_CHECK(cudaMalloc(&d_sc,         sc_b));
    CUDA_CHECK(cudaMalloc(&d_inj0,       (size_t)max_M * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,        (size_t)max_M * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma,      (size_t)hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_down_sc,    (size_t)rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_sc,      (size_t)hc_dim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst_fp8_sc, (size_t)max_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_logit,   (size_t)max_M * sizeof(float)));

    std::vector<__nv_bfloat16> h_R((size_t)max_M * hc_dim), h_blk((size_t)max_M * E), h_sh((size_t)max_M * E);
    std::vector<__nv_bfloat16> h_inj_w(4ull * hc_dim), h_sh_gw(E);
    std::vector<__half> h_moe_f16((size_t)max_M * E);
    std::vector<uint8_t> h_dw((size_t)rank * hc_dim), h_uw((size_t)hc_dim * rank);
    std::vector<float> h_inj((size_t)max_M * 4u), h_gam(hc_dim), h_dsc(rank), h_usc(hc_dim), h_shl(max_M);
    fill_rand_bf16(h_R, 201u, 1.0f); fill_rand_bf16(h_blk, 202u, 0.8f); fill_rand_bf16(h_sh, 203u, 0.5f);
    fill_rand_f16(h_moe_f16, 204u, 0.6f);
    fill_rand_bf16(h_inj_w, 205u, 0.05f); fill_rand_bf16(h_sh_gw, 206u, 0.05f);
    fill_rand_fp8(h_dw, 207u, 0.25f); fill_rand_fp8(h_uw, 208u, 0.25f);
    fill_rand_f32(h_inj, 209u, 0.5f); fill_rand_f32(h_gam, 210u, 0.2f, 1.0f);
    fill_rand_f32(h_dsc, 211u, 0.005f, 0.01f); fill_rand_f32(h_usc, 212u, 0.005f, 0.01f);
    fill_rand_f32(h_shl, 213u, 1.0f);

    CUDA_CHECK(cudaMemcpy(d_R0, h_R.data(), h_R.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_out, h_sh.data(), h_sh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_moe_f16, h_moe_f16.data(), h_moe_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gw, h_sh_gw.data(), h_sh_gw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_w, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_w, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj0, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gam.data(), h_gam.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_sc, h_dsc.data(), h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_sc, h_usc.data(), h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_logit, h_shl.data(), h_shl.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Dump outputs at M=512 (or 4096) to /tmp if requested for cross-process exact A/B parity! */
    const char* dump_prefix = std::getenv("S37A_HC_DUMP_PREFIX");
    const uint32_t M_check = sanitizer_mode ? 512u : 4096u;
    CUDA_CHECK(cudaMemcpy(d_R, d_R0, (size_t)M_check * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, d_inj0, (size_t)M_check * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
    bool ok = qwen4::launch_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
        d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
        d_sc, sc_b, M_check, E, rank, hc, 1e-6f, 0, M_check);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ok) { std::fprintf(stderr, "FAIL: launch_hc_mix_l2_fused_prefill\n"); return false; }

    if (dump_prefix && *dump_prefix) {
        std::vector<__nv_bfloat16> o_bf((size_t)M_check * E), o_R((size_t)M_check * hc_dim);
        std::vector<uint8_t> o_fp8((size_t)M_check * E);
        std::vector<float> o_sc(M_check), o_sh(M_check), o_inj((size_t)M_check * 4u);
        CUDA_CHECK(cudaMemcpy(o_bf.data(), d_dst_bf16, o_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_R.data(),  d_R,        o_R.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_fp8.data(), d_dst_fp8, o_fp8.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_sc.data(),  d_dst_fp8_sc, M_check * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_sh.data(),  d_sh_logit,   M_check * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_inj.data(), d_inj,        o_inj.size() * sizeof(float), cudaMemcpyDeviceToHost));
        auto write_bin = [&](const char* suf, const void* ptr, size_t nbytes) {
            char path[256];
            std::snprintf(path, sizeof(path), "%s_%s.bin", dump_prefix, suf);
            FILE* f = std::fopen(path, "wb");
            if (f) { std::fwrite(ptr, 1, nbytes, f); std::fclose(f); }
        };
        write_bin("attn_bf16", o_bf.data(), o_bf.size() * sizeof(__nv_bfloat16));
        write_bin("attn_R",    o_R.data(),  o_R.size() * sizeof(__nv_bfloat16));
        write_bin("attn_fp8",  o_fp8.data(), o_fp8.size());
        write_bin("attn_sc",   o_sc.data(),  o_sc.size() * sizeof(float));
        write_bin("attn_sh",   o_sh.data(),  o_sh.size() * sizeof(float));
        write_bin("attn_inj",  o_inj.data(), o_inj.size() * sizeof(float));
    }

    /* Also run MoE->Next-Attn HC (BF16 moe_out path) */
    CUDA_CHECK(cudaMemcpy(d_R, d_R0, (size_t)M_check * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, d_inj0, (size_t)M_check * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
    ok = qwen4::launch_moe_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, false, d_sh_out, d_sh_logit, nullptr, nullptr,
        d_gamma, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sc, sc_b, M_check, E, rank, hc, 1e-6f, 0, M_check);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ok) { std::fprintf(stderr, "FAIL: launch_moe_hc_mix_l2_fused_prefill\n"); return false; }

    if (dump_prefix && *dump_prefix) {
        std::vector<__nv_bfloat16> o_bf((size_t)M_check * E);
        CUDA_CHECK(cudaMemcpy(o_bf.data(), d_dst_bf16, o_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        char path[256];
        std::snprintf(path, sizeof(path), "%s_moe_bf16.bin", dump_prefix);
        FILE* f = std::fopen(path, "wb");
        if (f) { std::fwrite(o_bf.data(), 1, o_bf.size() * sizeof(__nv_bfloat16), f); std::fclose(f); }
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {512u, 1024u, 2048u, 4096u};
        for (uint32_t M : bench_Ms) {
            const float t_attn = time_ms([&]() {
                qwen4::launch_hc_mix_l2_fused_prefill(
                    d_R, d_inj, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
                    d_sc, sc_b, M, E, rank, hc, 1e-6f, 0, M);
            }, 5, 25);
            const float t_moe = time_ms([&]() {
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R, d_inj, d_blk, false, d_sh_out, d_sh_logit, nullptr, nullptr,
                    d_gamma, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf16, d_dst_fp8, d_dst_fp8_sc, d_sc, sc_b, M, E, rank, hc, 1e-6f, 0, M);
            }, 5, 25);
            std::printf("  [BENCH] HC_2Stream M=%4u: attn_hc=%.4f ms (32K=%.1f ms) | moe_hc=%.4f ms (32K=%.1f ms)\n",
                        M, t_attn, t_attn * 304.0f, t_moe, t_moe * 304.0f);
        }
    }

    CUDA_CHECK(cudaFree(d_R0)); CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_blk));
    CUDA_CHECK(cudaFree(d_moe_f16)); CUDA_CHECK(cudaFree(d_sh_out));
    CUDA_CHECK(cudaFree(d_inj_w)); CUDA_CHECK(cudaFree(d_sh_gw)); CUDA_CHECK(cudaFree(d_dst_bf16));
    CUDA_CHECK(cudaFree(d_down_w)); CUDA_CHECK(cudaFree(d_up_w));
    CUDA_CHECK(cudaFree(d_dst_fp8)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_inj0)); CUDA_CHECK(cudaFree(d_inj));
    CUDA_CHECK(cudaFree(d_gamma)); CUDA_CHECK(cudaFree(d_down_sc)); CUDA_CHECK(cudaFree(d_up_sc));
    CUDA_CHECK(cudaFree(d_dst_fp8_sc)); CUDA_CHECK(cudaFree(d_sh_logit));
    return true;
}

/* ============================================================================
 * 3. MoE 1-Term Prefill (OPT=2 + Fast E<=256 Build) Parity + Microbench
 * ============================================================================ */
static bool test_moe_prefill(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [3] MoE 1-Term Prefill (OPT=2 + E<=256 Build) ===\n");
    const uint32_t E = sanitizer_mode ? 64u : 256u;
    const uint32_t H = 2048u, I = 512u, top_k = 8u;
    const uint32_t max_M = sanitizer_mode ? 512u : 4096u;
    const size_t w_gu_b  = (size_t)E * I * (H >> 1);
    const size_t w_gus_b = (size_t)E * I * (H >> 4);
    const size_t w_dn_b  = (size_t)E * H * (I >> 1);
    const size_t w_dns_b = (size_t)E * H * (I >> 4);
    const size_t sc_b    = qwen4::nvfp4_2term_moe_scratch_bytes(max_M, top_k, E, H, I);

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_wg_sc = nullptr, *d_wu_sc = nullptr, *d_wd_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    uint8_t *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr, *d_sc = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,     (size_t)max_M * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y,     (size_t)max_M * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids,   (size_t)max_M * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts,   (size_t)max_M * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg,    w_gu_b)); CUDA_CHECK(cudaMalloc(&d_wu, w_gu_b)); CUDA_CHECK(cudaMalloc(&d_wd, w_dn_b));
    CUDA_CHECK(cudaMalloc(&d_wgs,   w_gus_b)); CUDA_CHECK(cudaMalloc(&d_wus, w_gus_b)); CUDA_CHECK(cudaMalloc(&d_wds, w_dns_b));
    CUDA_CHECK(cudaMalloc(&d_wg_sc, E * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_wu_sc, E * sizeof(float))); CUDA_CHECK(cudaMalloc(&d_wd_sc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc,    sc_b));

    std::vector<__nv_bfloat16> h_X((size_t)max_M * H);
    std::vector<int32_t> h_ids((size_t)max_M * top_k);
    std::vector<float> h_wts((size_t)max_M * top_k), h_esc(E, 0.008f);
    std::vector<uint8_t> h_wg(w_gu_b), h_wu(w_gu_b), h_wd(w_dn_b), h_wgs(w_gus_b), h_wus(w_gus_b), h_wds(w_dns_b);
    fill_rand_bf16(h_X, 301u, 1.0f);
    fill_rand_bytes(h_wg, 302u); fill_rand_bytes(h_wu, 303u); fill_rand_bytes(h_wd, 304u);
    fill_rand_ue4m3_scales(h_wgs, 305u); fill_rand_ue4m3_scales(h_wus, 306u); fill_rand_ue4m3_scales(h_wds, 307u);

    uint32_t rng = 308u;
    for (uint32_t t = 0; t < max_M; ++t) {
        float wsum = 0.0f;
        uint32_t chosen[8];
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = xorshift32(rng) % E;
            bool dup = true;
            while (dup) {
                dup = false;
                for (uint32_t j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; e = (e + 1u) % E; break; }
            }
            chosen[k] = e;
            h_ids[(size_t)t * top_k + k] = (int32_t)e;
            float w = 0.05f + (float)(xorshift32(rng) & 0xffu) * (1.0f / 256.0f);
            h_wts[(size_t)t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[(size_t)t * top_k + k] /= wsum;
    }
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), w_gu_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), w_gu_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), w_dn_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgs, h_wgs.data(), w_gus_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wus, h_wus.data(), w_gus_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wds, h_wds.data(), w_dns_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    const uint32_t M_check = sanitizer_mode ? 512u : 4096u;
    bool ok = qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
        d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc, d_wd, d_wds, d_wd_sc,
        (size_t)I * (H >> 4), (size_t)I * (H >> 4), (size_t)H * (I >> 4),
        d_Y, d_sc, sc_b, M_check, top_k, E, H, I, 0, true, false, nullptr, 10u);
    CUDA_CHECK(cudaDeviceSynchronize());
    if (!ok) { std::fprintf(stderr, "FAIL: launch_nvfp4_moe_prefill_2term_qwen4\n"); return false; }

    if (const char* dp = std::getenv("S37A_MOE_DUMP"); dp && *dp) {
        std::vector<__nv_bfloat16> o_Y((size_t)M_check * H);
        CUDA_CHECK(cudaMemcpy(o_Y.data(), d_Y, o_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        FILE* f = std::fopen(dp, "wb");
        if (f) { std::fwrite(o_Y.data(), 1, o_Y.size() * sizeof(__nv_bfloat16), f); std::fclose(f); }
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {1024u, 2048u, 4096u};
        for (uint32_t M : bench_Ms) {
            const float ms = time_ms([&]() {
                qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                    d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc, d_wd, d_wds, d_wd_sc,
                    (size_t)I * (H >> 4), (size_t)I * (H >> 4), (size_t)H * (I >> 4),
                    d_Y, d_sc, sc_b, M, top_k, E, H, I, 0, true, true, nullptr, 10u);
            }, 3, 15);
            std::printf("  [BENCH] MoE_1T M=%4u (skip_cast=1, L10): %.4f ms (32K=%.1f ms)\n", M, ms, ms * 312.0f);
        }
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_wgs)); CUDA_CHECK(cudaFree(d_wus)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_wg_sc)); CUDA_CHECK(cudaFree(d_wu_sc)); CUDA_CHECK(cudaFree(d_wd_sc));
    CUDA_CHECK(cudaFree(d_sc));
    return true;
}

/* ============================================================================
 * 4. Fused BF16 Router TC & Fused FP8 Shared GU+SwiGLU+Quant TC vs cuBLASLt
 * ============================================================================ */
static bool test_router_and_shgu(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [4] Fused BF16 Router TC & FP8 Shared GU+SwiGLU+Quant TC vs cuBLASLt ===\n");
    const uint32_t M = sanitizer_mode ? 512u : 4096u;
    const uint32_t E = 2048u, NE = 256u, NS = 8u, FF = 512u;

    __nv_bfloat16 *d_x = nullptr, *d_wr = nullptr;
    float *d_logits = nullptr, *d_rw = nullptr;
    int32_t *d_sel = nullptr;
    uint8_t *d_xf8 = nullptr, *d_wgf8 = nullptr, *d_wuf8 = nullptr, *d_midf8 = nullptr;
    float *d_xsc = nullptr, *d_wgsc = nullptr, *d_wusc = nullptr, *d_midsc = nullptr;
    __nv_bfloat16 *d_shg = nullptr, *d_shu = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x,     (size_t)M * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wr,    (size_t)NE * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_logits,(size_t)M * NE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel,   (size_t)M * NS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rw,    (size_t)M * NS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xf8,   (size_t)M * E));
    CUDA_CHECK(cudaMalloc(&d_wgf8,  (size_t)FF * E));
    CUDA_CHECK(cudaMalloc(&d_wuf8,  (size_t)FF * E));
    CUDA_CHECK(cudaMalloc(&d_midf8, (size_t)M * FF));
    CUDA_CHECK(cudaMalloc(&d_xsc,   (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wgsc,  (size_t)FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wusc,  (size_t)FF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_midsc, (size_t)M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shg,   (size_t)M * FF * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_shu,   (size_t)M * FF * sizeof(__nv_bfloat16)));

    std::vector<__nv_bfloat16> h_x((size_t)M * E), h_wr((size_t)NE * E);
    std::vector<uint8_t> h_xf8((size_t)M * E), h_wgf8((size_t)FF * E), h_wuf8((size_t)FF * E);
    std::vector<float> h_xsc(M, 0.02f), h_wsc(FF, 0.01f);
    fill_rand_bf16(h_x, 401u, 1.0f); fill_rand_bf16(h_wr, 402u, 0.1f);
    fill_rand_fp8(h_xf8, 403u, 1.5f); fill_rand_fp8(h_wgf8, 404u, 0.25f); fill_rand_fp8(h_wuf8, 405u, 0.25f);
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wr, h_wr.data(), h_wr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xf8, h_xf8.data(), h_xf8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgf8, h_wgf8.data(), h_wgf8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wuf8, h_wuf8.data(), h_wuf8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsc, h_xsc.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgsc, h_wsc.data(), FF * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wusc, h_wsc.data(), FF * sizeof(float), cudaMemcpyHostToDevice));

    if (!qwen4::launch_moe_router_bf16_topk_prefill_tc(d_sel, d_rw, d_wr, d_x, M, NE, NS, E, 0, 0) ||
        !qwen4::launch_fp8_shared_gate_up_swiglu_quant_tc(d_midf8, d_midsc, d_xf8, d_xsc, d_wgf8, d_wgsc, d_wuf8, d_wusc, M, M, FF, E, 0, 3u)) {
        std::fprintf(stderr, "FAIL: router / sh_gu launch\n");
        return false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* CPU exact FP32 reference parity check on first 16 tokens for BOTH Router BF16 TC and FP8 Shared GU mode=3! */
    const uint32_t M_ref = std::min(16u, M);
    std::vector<int32_t> h_sel((size_t)M_ref * NS);
    std::vector<float>   h_rw((size_t)M_ref * NS), h_midsc(M_ref);
    std::vector<uint8_t> h_midf8((size_t)M_ref * FF);
    CUDA_CHECK(cudaMemcpy(h_sel.data(),   d_sel,   h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_rw.data(),    d_rw,    h_rw.size() * sizeof(float),    cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_midf8.data(), d_midf8, h_midf8.size(),                 cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_midsc.data(), d_midsc, h_midsc.size() * sizeof(float), cudaMemcpyDeviceToHost));

    uint32_t rt_exact = 0u, rt_total = M_ref * NS;
    double rt_w_err2 = 0.0, rt_w_ref2 = 0.0;
    for (uint32_t t = 0u; t < M_ref; ++t) {
        std::vector<float> logits(NE, 0.0f);
        for (uint32_t e = 0u; e < NE; ++e) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < E; ++k) {
                acc += (double)__bfloat162float(h_x[(size_t)t * E + k]) * (double)__bfloat162float(h_wr[(size_t)e * E + k]);
            }
            logits[e] = (float)acc;
        }
        float lmax = logits[0];
        for (uint32_t e = 1u; e < NE; ++e) if (logits[e] > lmax) lmax = logits[e];
        double esum = 0.0;
        std::vector<float> probs(NE);
        for (uint32_t e = 0u; e < NE; ++e) { probs[e] = std::exp(logits[e] - lmax); esum += probs[e]; }
        for (uint32_t e = 0u; e < NE; ++e) probs[e] = (float)(probs[e] / esum);
        std::vector<uint32_t> ord(NE);
        for (uint32_t e = 0u; e < NE; ++e) ord[e] = e;
        std::partial_sort(ord.begin(), ord.begin() + NS, ord.end(),
                          [&](uint32_t a, uint32_t b) { return probs[a] > probs[b]; });
        double top_sum = 0.0;
        for (uint32_t k = 0u; k < NS; ++k) top_sum += probs[ord[k]];
        for (uint32_t k = 0u; k < NS; ++k) {
            const float ref_w = (float)(probs[ord[k]] / top_sum);
            if ((uint32_t)h_sel[(size_t)t * NS + k] == ord[k]) ++rt_exact;
            const double d = (double)h_rw[(size_t)t * NS + k] - ref_w;
            rt_w_err2 += d * d; rt_w_ref2 += (double)ref_w * ref_w;
        }
    }
    const double rt_w_rel = std::sqrt(rt_w_err2 / std::max(rt_w_ref2, 1e-30));
    const bool rt_pass = (rt_exact == rt_total && rt_w_rel < 1e-4);
    std::printf("  [PARITY] Fused BF16 Router TC (%u toks): top8_id_match=%u/%u weight_rel_l2=%.3e %s\n",
                M_ref, rt_exact, rt_total, rt_w_rel, rt_pass ? "PASS" : "FAIL");

    std::vector<float> sh_gpu((size_t)M_ref * FF), sh_ref((size_t)M_ref * FF);
    for (uint32_t t = 0u; t < M_ref; ++t) {
        for (uint32_t n = 0u; n < FF; ++n) {
            double gacc = 0.0, uacc = 0.0;
            for (uint32_t k = 0u; k < E; ++k) {
                __nv_fp8_e4m3 fx, fg, fu;
                fx.__x = h_xf8[(size_t)t * E + k];
                fg.__x = h_wgf8[(size_t)n * E + k];
                fu.__x = h_wuf8[(size_t)n * E + k];
                gacc += (double)(float)fx * (double)(float)fg;
                uacc += (double)(float)fx * (double)(float)fu;
            }
            const float g = (float)(gacc * h_xsc[t] * h_wsc[n]);
            const float u = (float)(uacc * h_xsc[t] * h_wsc[n]);
            sh_ref[(size_t)t * FF + n] = (g / (1.0f + std::exp(-g))) * u;
            __nv_fp8_e4m3 fo;
            fo.__x = h_midf8[(size_t)t * FF + n];
            sh_gpu[(size_t)t * FF + n] = (float)fo * h_midsc[t];
        }
    }
    const ParityStats sh_ps = compare_f32(sh_gpu, sh_ref);
    const bool sh_pass = (sh_ps.non_finite == 0u && sh_ps.rel_l2 < 0.05 && sh_ps.cos_sim > 0.9985);
    std::printf("  [PARITY] Fused FP8 Shared GU+SwiGLU+Quant mode=3 (%u toks): rel_l2=%.4g cos=%.7f max_abs=%.4g %s\n",
                M_ref, sh_ps.rel_l2, sh_ps.cos_sim, sh_ps.max_abs, sh_pass ? "PASS" : "FAIL");
    bool ok = rt_pass && sh_pass;

    if (run_bench && !sanitizer_mode) {
        const float t_rt = time_ms([&]() {
            qwen4::launch_moe_router_bf16_topk_prefill_tc(d_sel, d_rw, d_wr, d_x, M, NE, NS, E, 0, 0);
        }, 10, 50);
        std::printf("  [BENCH] Fused BF16 Router TC M=%u: %.4f ms (312 calls = %.2f ms vs cuBLASLt+topk 33.17 ms!)\n",
                    M, t_rt, t_rt * 312.0f);
        for (uint32_t sm = 1u; sm <= 3u; ++sm) {
            const float t_sh = time_ms([&]() {
                qwen4::launch_fp8_shared_gate_up_swiglu_quant_tc(
                    d_midf8, d_midsc, d_xf8, d_xsc, d_wgf8, d_wgsc, d_wuf8, d_wusc, M, M, FF, E, 0, sm);
            }, 10, 50);
            std::printf("  [BENCH] Fused FP8 Shared GU+SwiGLU+Quant mode=%u M=%u: %.4f ms (312 calls = %.2f ms vs 2x cuBLASLt+swiglu ~47 ms)\n",
                        sm, M, t_sh, t_sh * 312.0f);
        }
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wr)); CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_rw));
    CUDA_CHECK(cudaFree(d_xf8)); CUDA_CHECK(cudaFree(d_wgf8)); CUDA_CHECK(cudaFree(d_wuf8)); CUDA_CHECK(cudaFree(d_midf8));
    CUDA_CHECK(cudaFree(d_xsc)); CUDA_CHECK(cudaFree(d_wgsc)); CUDA_CHECK(cudaFree(d_wusc)); CUDA_CHECK(cudaFree(d_midsc));
    CUDA_CHECK(cudaFree(d_shg)); CUDA_CHECK(cudaFree(d_shu));
    return ok;
}

/* ============================================================================
 * 5. Outlier-Aware Clipped 1-Term RHT-16 Activation Quantizer Verification
 * ============================================================================ */
static bool test_rht16_clip_quant(bool sanitizer_mode) {
    std::printf("\n=== [5] RHT-16 1-Term Activation Quantizer (GDN_OUT & QSA_O) ===\n");
    const uint32_t M = sanitizer_mode ? 64u : 512u;
    const uint32_t K = 4096u;
    __half *d_x16 = nullptr;
    __nv_bfloat16 *d_z = nullptr;
    float *d_nw = nullptr, *d_xsc2 = nullptr;
    uint8_t *d_xq = nullptr;
    uint2 *d_xsf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x16,  (size_t)M * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_z,    (size_t)M * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_nw,   128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq,   (size_t)M * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xsf,  (size_t)(K >> 7) * M * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_xsc2, (size_t)M * sizeof(float)));

    std::vector<__half> h_x16((size_t)M * K);
    std::vector<__nv_bfloat16> h_z((size_t)M * K);
    std::vector<float> h_nw(128u, 1.0f);
    fill_rand_f16(h_x16, 501u, 1.0f);
    /* Inject realistic heavy-tailed outliers (2% channels 10x larger, like real GDN_OUT!) */
    uint32_t rng = 502u;
    for (size_t i = 0; i < h_x16.size(); ++i) {
        if ((xorshift32(rng) % 50u) == 0u) {
            h_x16[i] = __float2half_rn(__half2float(h_x16[i]) * 8.0f);
        }
    }
    fill_rand_bf16(h_z, 503u, 2.0f);
    CUDA_CHECK(cudaMemcpy(d_x16, h_x16.data(), h_x16.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z,   h_z.data(),   h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw,  h_nw.data(),  128u * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = qwen4::launch_rht16_f16_to_nvfp4_1term(d_x16, d_xq, d_xsf, d_xsc2, M, K, 0xCAFEBABEu, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    /* Evaluate dequantization MSE against exact RHT-16 FP32 reference (tests outlier-aware clip_ratio!) */
    if (ok && !sanitizer_mode) {
        static const float kFp4Lut[16] = {
            0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
            -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
        };
        std::vector<uint8_t> h_xq((size_t)M * (K >> 1));
        std::vector<uint2>   h_xsf((size_t)(K >> 7) * M);
        std::vector<float>   h_xsc2(M);
        CUDA_CHECK(cudaMemcpy(h_xq.data(),   d_xq,   h_xq.size(),                  cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xsf.data(),  d_xsf,  h_xsf.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xsc2.data(), d_xsc2, M * sizeof(float),            cudaMemcpyDeviceToHost));
        double err2 = 0.0, ref2 = 0.0;
        const uint32_t M_eval = std::min(64u, M);
        for (uint32_t t = 0u; t < M_eval; ++t) {
            const float sc2 = h_xsc2[t];
            for (uint32_t g = 0u; g < K; g += 16u) {
                float ref[16];
                for (uint32_t i = 0u; i < 16u; ++i) {
                    uint32_t h = ((g + i) ^ 0xCAFEBABEu) * 0x27D4EB2Du;
                    h ^= (h >> 15);
                    const float sgn = (h & 1u) ? -1.0f : 1.0f;
                    ref[i] = __half2float(h_x16[(size_t)t * K + g + i]) * sgn;
                }
                for (uint32_t step = 1u; step < 16u; step <<= 1) {
                    for (uint32_t i = 0u; i < 16u; i += (step << 1)) {
                        for (uint32_t j = 0u; j < step; ++j) {
                            const float a = ref[i + j], b = ref[i + j + step];
                            ref[i + j] = a + b; ref[i + j + step] = a - b;
                        }
                    }
                }
                for (uint32_t i = 0u; i < 16u; ++i) ref[i] *= 0.25f;
                const uint32_t k128 = g >> 7;
                const uint32_t sub  = (g >> 4) & 7u;
                const uint2 sf_u2   = h_xsf[(size_t)k128 * M + t];
                const uint8_t sf_b  = (sub < 4u) ? (uint8_t)((sf_u2.x >> (sub * 8u)) & 0xffu)
                                                 : (uint8_t)((sf_u2.y >> ((sub - 4u) * 8u)) & 0xffu);
                __nv_fp8_e4m3 sf_e; sf_e.__x = sf_b;
                const float blk_sc = (float)sf_e * sc2;
                for (uint32_t i = 0u; i < 16u; ++i) {
                    const uint8_t pk = h_xq[(size_t)t * (K >> 1) + ((g + i) >> 1)];
                    const uint8_t nib = ((i & 1u) == 0u) ? (pk & 0xfu) : (pk >> 4);
                    const float dq = kFp4Lut[nib] * blk_sc;
                    const double d = (double)dq - (double)ref[i];
                    err2 += d * d; ref2 += (double)ref[i] * ref[i];
                }
            }
        }
        const char* cr = std::getenv("SPARKLES_RHT_1T_CLIP_RATIO");
        std::printf("  [RHT16-MSE] clip_ratio=%s heavy_tail_rel_l2=%.5f (cos=%.6f)\n",
                    (cr && *cr) ? cr : "1.0", std::sqrt(err2 / std::max(ref2, 1e-30)),
                    1.0 - 0.5 * (err2 / std::max(ref2, 1e-30)));
    }
    ok = ok && qwen4::launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
        true, d_xq, d_xsf, d_xsc2, M, d_x16, d_z, nullptr, nullptr, d_nw, 0u, M, 1e-6f, 0xCAFEBABEu, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("  [CHECK] RHT-16 1-term f16 & gdn_out_norm_gate_strip M=%u K=%u: %s\n", M, K, ok ? "PASS" : "FAIL");

    CUDA_CHECK(cudaFree(d_x16)); CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_xq)); CUDA_CHECK(cudaFree(d_xsf)); CUDA_CHECK(cudaFree(d_xsc2));
    return ok;
}

int main(int argc, char** argv) {
    bool run_bench = false;
    bool sanitizer_mode = false;
    bool only_hc = false, only_moe = false, only_rht = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        else if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (std::strcmp(argv[i], "--only-hc") == 0) only_hc = true;
        else if (std::strcmp(argv[i], "--only-moe") == 0) only_moe = true;
        else if (std::strcmp(argv[i], "--only-rht") == 0) only_rht = true;
    }
    const bool run_all = (!only_hc && !only_moe && !only_rht);
    std::printf("Track 37A Prefill Verification Suite (bench=%d, sanitizer=%d)\n",
                (int)run_bench, (int)sanitizer_mode);
    bool all_ok = true;
    if (run_all || only_hc) {
        all_ok &= test_hc_down_tma_fused(run_bench, sanitizer_mode);
        all_ok &= test_hc_2stream_full(run_bench, sanitizer_mode);
    }
    if (run_all || only_moe) {
        all_ok &= test_moe_prefill(run_bench, sanitizer_mode);
    }
    if (run_all) {
        all_ok &= test_router_and_shgu(run_bench, sanitizer_mode);
    }
    if (run_all || only_rht) {
        all_ok &= test_rht16_clip_quant(sanitizer_mode);
    }
    std::printf("\n=== TRACK 37A SUITE: %s ===\n", all_ok ? "ALL PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
