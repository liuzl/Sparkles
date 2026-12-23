/*
 * Track 36D: GDN + QSA Prefill Core Compression, M=8192 Readiness & C8/C4 Polish
 * Standalone Parity + M=512/4096/8192 Scalability + Microbenchmark + Sanitizer Suite.
 *
 * Usage:
 *   ./test_s36d_gdn_qsa_prefill              # Full M=512,4096,8192 & B=1,2,4,8 parity + microbench
 *   ./test_s36d_gdn_qsa_prefill --sanitizer  # Lean (< 2 GiB) parity & memory-safety suite for memcheck/racecheck
 *   ./test_s36d_gdn_qsa_prefill --bench-only # Microbenchmarks only (fast A/B iteration)
 */

#include "qwen4_kernels.h"
#include "core/sm121_primitives.cuh"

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

using namespace qwen4;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _e = (call);                                                                  \
        if (_e != cudaSuccess) {                                                                  \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e));\
            std::exit(1);                                                                         \
        }                                                                                         \
    } while (0)

struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float next_f32(float scale = 1.0f) {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 8388608.0f) - 1.0f;
        return u * scale;
    }
};

struct DiffStats {
    double max_abs = 0.0;
    double mean_abs = 0.0;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int non_finite = 0;
};

static DiffStats compare_f32(const float* a, const float* b, size_t n) {
    DiffStats st{};
    double sum_abs = 0.0, diff2 = 0.0, na2 = 0.0, nb2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i];
        const double vb = b[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            st.non_finite++;
            continue;
        }
        const double d = std::fabs(va - vb);
        if (d > st.max_abs) st.max_abs = d;
        sum_abs += d;
        diff2 += d * d;
        na2 += va * va;
        nb2 += vb * vb;
        dot += va * vb;
    }
    st.mean_abs = n ? (sum_abs / static_cast<double>(n)) : 0.0;
    st.rel_l2 = (nb2 > 1e-30) ? std::sqrt(diff2 / nb2) : std::sqrt(diff2);
    st.cos_sim = (na2 > 1e-30 && nb2 > 1e-30) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    return st;
}

static DiffStats compare_f16(const __half* a, const __half* b, size_t n) {
    DiffStats st{};
    double sum_abs = 0.0, diff2 = 0.0, na2 = 0.0, nb2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double va = __half2float(a[i]);
        const double vb = __half2float(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            st.non_finite++;
            continue;
        }
        const double d = std::fabs(va - vb);
        if (d > st.max_abs) st.max_abs = d;
        sum_abs += d;
        diff2 += d * d;
        na2 += va * va;
        nb2 += vb * vb;
        dot += va * vb;
    }
    st.mean_abs = n ? (sum_abs / static_cast<double>(n)) : 0.0;
    st.rel_l2 = (nb2 > 1e-30) ? std::sqrt(diff2 / nb2) : std::sqrt(diff2);
    st.cos_sim = (na2 > 1e-30 && nb2 > 1e-30) ? (dot / (std::sqrt(na2) * std::sqrt(nb2))) : 1.0;
    return st;
}

static __global__ void l2_flush_kernel(uint4* __restrict__ buf, uint64_t n_u4, uint32_t salt) {
    const uint64_t i = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint32_t v = static_cast<uint32_t>(i) ^ salt;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    uint64_t n_u4 = (32ull * 1024ull * 1024ull) / sizeof(uint4); // 32 MiB > 24 MiB GB10 L2
    uint32_t salt = 0x12345678u;
    void init() { CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4))); }
    void flush(cudaStream_t stream) {
        salt += 0x9E3779B9u;
        l2_flush_kernel<<<static_cast<uint32_t>((n_u4 + 255ull) / 256ull), 256, 0, stream>>>(d_buf, n_u4, salt);
    }
    void destroy() { if (d_buf) cudaFree(d_buf); d_buf = nullptr; }
};

template <typename Fn>
static double time_kernel_us(Fn&& fn, cudaStream_t stream, int warmup, int iters, L2Flusher* flusher = nullptr) {
    for (int i = 0; i < warmup; ++i) {
        if (flusher) flusher->flush(stream);
        fn();
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));
    std::vector<double> samples;
    samples.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if (flusher) flusher->flush(stream);
        CUDA_CHECK(cudaEventRecord(ev_s, stream));
        fn();
        CUDA_CHECK(cudaEventRecord(ev_e, stream));
        CUDA_CHECK(cudaEventSynchronize(ev_e));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_s, ev_e));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_CHECK(cudaEventDestroy(ev_s));
    CUDA_CHECK(cudaEventDestroy(ev_e));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

/* ============================================================================
 * 1. PLE Fused Gate+Conv & Gather Parity + M=4096/8192 Readiness
 * ============================================================================ */
static bool test_ple_prefill(uint32_t T, bool bench, L2Flusher* flusher, cudaStream_t stream) {
    constexpr uint32_t E = 2048u, hc = 4u, hc_dim = E * hc;
    constexpr uint32_t conv_k = 4u, dil = 3u, hist_f = 9u;
    constexpr float eps = 1e-6f;

    Lcg rng(0x36D001ull + T);
    std::vector<float> h_R0(static_cast<size_t>(T) * hc_dim);
    std::vector<float> h_key(static_cast<size_t>(T) * hc_dim);
    std::vector<float> h_val(static_cast<size_t>(T) * E);
    std::vector<float> h_hist0(static_cast<size_t>(hist_f) * hc_dim);
    std::vector<float> h_nk(hc_dim), h_nq(hc_dim), h_nc(hc_dim), h_cw(static_cast<size_t>(hc_dim) * conv_k);
    for (auto& v : h_R0) v = rng.next_f32(1.0f);
    for (auto& v : h_key) v = rng.next_f32(1.0f);
    for (auto& v : h_val) v = rng.next_f32(1.0f);
    for (auto& v : h_hist0) v = rng.next_f32(0.5f);
    for (auto& v : h_nk) v = 1.0f + rng.next_f32(0.1f);
    for (auto& v : h_nq) v = 1.0f + rng.next_f32(0.1f);
    for (auto& v : h_nc) v = 1.0f + rng.next_f32(0.1f);
    for (auto& v : h_cw) v = rng.next_f32(0.4f);

    float *d_R_ref = nullptr, *d_R_opt = nullptr, *d_key = nullptr, *d_val = nullptr;
    float *d_hist_ref = nullptr, *d_hist_opt = nullptr, *d_gated = nullptr, *d_normed = nullptr;
    float *d_nk = nullptr, *d_nq = nullptr, *d_nc = nullptr, *d_cw = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R_ref, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R_opt, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist_ref, h_hist0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist_opt, h_hist0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gated, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_normed, h_R0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nk, h_nk.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nq, h_nq.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_nc, h_nc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_R_ref, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R_opt, h_R0.data(), h_R0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist_ref, h_hist0.data(), h_hist0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist_opt, h_hist0.data(), h_hist0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nk, h_nk.data(), h_nk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nq, h_nq.data(), h_nq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nc, h_nc.data(), h_nc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));

    launch_ple_gate(d_gated, d_normed, d_R_ref, d_key, d_val, d_nk, d_nq, d_nc, E, hc, T, eps, stream);
    launch_ple_conv(d_R_ref, d_gated, d_normed, d_hist_ref, d_cw, T, hc_dim, conv_k, dil, nullptr, nullptr, nullptr, stream);
    bool ok_launch = launch_ple_gate_conv_fused_prefill(
        d_R_opt, d_hist_opt, d_gated, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
        E, hc, T, conv_k, dil, eps, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> out_ref(h_R0.size()), out_opt(h_R0.size());
    std::vector<float> hist_ref(h_hist0.size()), hist_opt(h_hist0.size());
    CUDA_CHECK(cudaMemcpy(out_ref.data(), d_R_ref, out_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(out_opt.data(), d_R_opt, out_opt.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hist_ref.data(), d_hist_ref, hist_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hist_opt.data(), d_hist_opt, hist_opt.size() * sizeof(float), cudaMemcpyDeviceToHost));

    DiffStats st_r = compare_f32(out_opt.data(), out_ref.data(), out_ref.size());
    DiffStats st_h = compare_f32(hist_opt.data(), hist_ref.data(), hist_ref.size());
    bool pass = ok_launch && st_r.non_finite == 0 && st_h.non_finite == 0 &&
                st_r.max_abs < 2e-4 && st_h.max_abs < 2e-4;
    printf("[PLE fused T=%4u] %s | R max_abs=%.3e cos=%.8f | hist max_abs=%.3e",
           T, pass ? "PASS" : "FAIL", st_r.max_abs, st_r.cos_sim, st_h.max_abs);
    if (bench) {
        double us = time_kernel_us([&]() {
            launch_ple_gate_conv_fused_prefill(
                d_R_opt, d_hist_opt, d_gated, d_key, d_val, d_nk, d_nq, d_nc, d_cw,
                E, hc, T, conv_k, dil, eps, stream);
        }, stream, 3, 15, flusher);
        double calls_32k = 32768.0 / static_cast<double>(T);
        printf(" | %.1f us/call (%.2f ms/32K)", us, us * calls_32k / 1000.0);
    }
    printf("\n");

    cudaFree(d_R_ref); cudaFree(d_R_opt); cudaFree(d_key); cudaFree(d_val);
    cudaFree(d_hist_ref); cudaFree(d_hist_opt); cudaFree(d_gated); cudaFree(d_normed);
    cudaFree(d_nk); cudaFree(d_nq); cudaFree(d_nc); cudaFree(d_cw);
    return pass;
}

/* ============================================================================
 * 2. GDN Prefill Strip Pipeline (conv_strip + wy_gram_prep + wy_recurrence)
 *    Parity vs FP32 reference + M=512, 4096, 8192 + microbench
 * ============================================================================ */
static bool test_gdn_prefill(uint32_t T, bool has_scales, bool bench, L2Flusher* flusher, cudaStream_t stream) {
    constexpr uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    constexpr uint32_t C = (2u * Hk + Hv) * Dl; // 8192
    constexpr uint32_t STRIP_T = 256u;
    constexpr uint32_t STRIP_CH = STRIP_T / 32u;

    Lcg rng(0x36D002ull + T + (has_scales ? 17u : 0u));
    std::vector<__nv_bfloat16> h_raw(static_cast<size_t>(T) * C);
    std::vector<float> h_wsc(C), h_xsc(T), h_hist0(3ull * C), h_cw(static_cast<size_t>(C) * 4u);
    std::vector<float> h_ga(static_cast<size_t>(T) * Hv), h_gb(static_cast<size_t>(T) * Hv);
    std::vector<float> h_negA(Hv), h_dt(Hv), h_state0(static_cast<size_t>(Hv) * Dl * Dl);

    for (auto& v : h_raw) v = __float2bfloat16(rng.next_f32(0.8f));
    for (auto& v : h_wsc) v = has_scales ? (0.5f + std::fabs(rng.next_f32(0.5f))) : 1.0f;
    for (auto& v : h_xsc) v = has_scales ? (0.5f + std::fabs(rng.next_f32(0.5f))) : 1.0f;
    for (auto& v : h_hist0) v = rng.next_f32(0.4f);
    for (auto& v : h_cw) v = rng.next_f32(0.4f);
    for (auto& v : h_ga) v = rng.next_f32(1.0f);
    for (auto& v : h_gb) v = rng.next_f32(1.0f);
    for (auto& v : h_negA) v = -(0.05f + std::fabs(rng.next_f32(0.15f)));
    for (auto& v : h_dt) v = rng.next_f32(0.5f);
    for (auto& v : h_state0) v = rng.next_f32(0.1f);

    __nv_bfloat16* d_raw = nullptr;
    float *d_wsc = nullptr, *d_xsc = nullptr, *d_hist_ref = nullptr, *d_hist_opt = nullptr, *d_cw = nullptr;
    float *d_ga_ref = nullptr, *d_gb_ref = nullptr, *d_ga_raw = nullptr, *d_gb_raw = nullptr;
    float *d_negA = nullptr, *d_dt = nullptr;
    float *d_state_ref = nullptr, *d_state_opt = nullptr;
    float *d_qkv_ref = nullptr, *d_o_ref = nullptr;
    __half *d_qkv_strip = nullptr, *d_o_strip = nullptr, *d_o_all = nullptr;
    float *d_gram = nullptr, *d_G = nullptr;
    __half *d_W = nullptr, *d_U0 = nullptr, *d_QK_dec = nullptr;

    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wsc, h_wsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xsc, h_xsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist_ref, h_hist0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist_opt, h_hist0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga_ref, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb_ref, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga_raw, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb_raw, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_negA, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_ref, h_state0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_opt, h_state0.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_ref, static_cast<size_t>(T) * C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_o_ref, static_cast<size_t>(T) * Hv * Dl * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv_strip, static_cast<size_t>(STRIP_T) * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o_strip, static_cast<size_t>(STRIP_T) * Hv * Dl * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o_all, static_cast<size_t>(T) * Hv * Dl * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gram, static_cast<size_t>(STRIP_CH) * Hk * 2048ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, static_cast<size_t>(STRIP_CH) * Hv * 32ull * 128ull * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U0, static_cast<size_t>(STRIP_CH) * Hv * 32ull * 128ull * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_QK_dec, static_cast<size_t>(STRIP_CH) * Hv * 1024ull * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_G, static_cast<size_t>(STRIP_CH) * Hv * 32ull * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), h_wsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist_ref, h_hist0.data(), h_hist0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist_opt, h_hist0.data(), h_hist0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga_ref, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb_ref, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga_raw, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb_raw, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state_ref, h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_state_opt, h_state0.data(), h_state0.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Exact FP32 reference: conv_silu_prefill_k4_scaled + gdn_prep + gdn_scan
    launch_gdn_conv_silu_prefill_k4_scaled(
        true, d_qkv_ref, d_raw, has_scales ? d_wsc : nullptr, has_scales ? d_xsc : nullptr,
        d_hist_ref, d_cw, T, C, stream);
    launch_gdn_prep(d_qkv_ref, d_ga_ref, d_gb_ref, d_negA, d_dt, T, Hk, Hv, Dl, nullptr, nullptr, stream);
    bool ok_scan = launch_gdn_scan(d_o_ref, d_state_ref, d_qkv_ref, d_ga_ref, d_gb_ref, T, Hk, Hv, Dl, false, false, nullptr, stream, false);

    // Production 256-tok strip pipeline
    for (uint32_t t0 = 0u; t0 < T; t0 += STRIP_T) {
        const uint32_t st_T = std::min(STRIP_T, T - t0);
        const uint32_t st_ch = (st_T + 31u) >> 5;
        launch_gdn_conv_silu_prep_f16_scaled_strip(
            true, d_qkv_strip, d_raw, has_scales ? d_wsc : nullptr, has_scales ? d_xsc : nullptr,
            d_hist_opt, d_cw, t0, st_T, Hk, Hv, stream);
        launch_gdn_wy_tc_f16(
            d_o_all + static_cast<size_t>(t0) * Hv * Dl, d_state_opt, d_qkv_strip,
            d_ga_raw + static_cast<size_t>(t0) * Hv, d_gb_raw + static_cast<size_t>(t0) * Hv,
            d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, st_ch, st_T, Hk, Hv, false, stream);
    }
    launch_gdn_conv_update_hist_k4_scaled_any(
        true, d_hist_opt, d_raw, has_scales ? d_wsc : nullptr, has_scales ? d_xsc : nullptr, T, C, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> o_ref(static_cast<size_t>(T) * Hv * Dl);
    std::vector<__half> o_opt_h(o_ref.size());
    std::vector<float> o_opt(o_ref.size());
    std::vector<float> st_ref(h_state0.size()), st_opt(h_state0.size());
    std::vector<float> hi_ref(h_hist0.size()), hi_opt(h_hist0.size());
    CUDA_CHECK(cudaMemcpy(o_ref.data(), d_o_ref, o_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(o_opt_h.data(), d_o_all, o_opt_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < o_ref.size(); ++i) o_opt[i] = __half2float(o_opt_h[i]);
    CUDA_CHECK(cudaMemcpy(st_ref.data(), d_state_ref, st_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(st_opt.data(), d_state_opt, st_opt.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hi_ref.data(), d_hist_ref, hi_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(hi_opt.data(), d_hist_opt, hi_opt.size() * sizeof(float), cudaMemcpyDeviceToHost));

    DiffStats do_s = compare_f32(o_opt.data(), o_ref.data(), o_ref.size());
    DiffStats ds_s = compare_f32(st_opt.data(), st_ref.data(), st_ref.size());
    DiffStats dh_s = compare_f32(hi_opt.data(), hi_ref.data(), hi_ref.size());
    bool pass = ok_scan && do_s.non_finite == 0 && ds_s.non_finite == 0 && dh_s.non_finite == 0 &&
                do_s.cos_sim > 0.99999 && ds_s.cos_sim > 0.99999 && dh_s.max_abs < 1e-5;
    printf("[GDN strip T=%4u sc=%d] %s | O relL2=%.4e cos=%.7f | S relL2=%.4e cos=%.7f | hist max=%.2e\n",
           T, has_scales ? 1 : 0, pass ? "PASS" : "FAIL", do_s.rel_l2, do_s.cos_sim, ds_s.rel_l2, ds_s.cos_sim, dh_s.max_abs);

    if (bench) {
        // Measure single 256-tok strip conv + wy_tc (L2-cold for conv input, L2-hot for strip!)
        // In real 32K prefill: 30 layers * (32768 / 256) = 3,840 strips!
        // Simulate full-T strip sweep (T/256 strips) so raw_qkv streams from DRAM while strip buffers stay L2-hot!
        const uint32_t n_strips = T / STRIP_T;
        double us_conv = time_kernel_us([&]() {
            for (uint32_t s = 0u; s < n_strips; ++s) {
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_strip, d_raw, has_scales ? d_wsc : nullptr, has_scales ? d_xsc : nullptr,
                    d_hist_opt, d_cw, s * STRIP_T, STRIP_T, Hk, Hv, stream);
            }
        }, stream, 2, 10, flusher) / static_cast<double>(n_strips);

        double us_wy = time_kernel_us([&]() {
            launch_gdn_wy_tc_f16(
                d_o_strip, d_state_opt, d_qkv_strip,
                d_ga_raw, d_gb_raw, d_negA, d_dt,
                d_gram, d_W, d_U0, d_QK_dec, d_G, STRIP_CH, STRIP_T, Hk, Hv, false, stream);
        }, stream, 5, 30, nullptr); // L2-hot strip!

        double us_pipe = time_kernel_us([&]() {
            for (uint32_t s = 0u; s < n_strips; ++s) {
                const uint32_t t0 = s * STRIP_T;
                launch_gdn_conv_silu_prep_f16_scaled_strip(
                    true, d_qkv_strip, d_raw, has_scales ? d_wsc : nullptr, has_scales ? d_xsc : nullptr,
                    d_hist_opt, d_cw, t0, STRIP_T, Hk, Hv, stream);
                launch_gdn_wy_tc_f16(
                    d_o_strip, d_state_opt, d_qkv_strip,
                    d_ga_raw + static_cast<size_t>(t0) * Hv, d_gb_raw + static_cast<size_t>(t0) * Hv,
                    d_negA, d_dt, d_gram, d_W, d_U0, d_QK_dec, d_G, STRIP_CH, STRIP_T, Hk, Hv, false, stream);
            }
        }, stream, 2, 10, flusher) / static_cast<double>(n_strips);

        printf("   BENCH (T=%u sc=%d): conv_strip=%.2f us (%.1f ms/32K) | wy_tc=%.2f us (%.1f ms/32K) | coupled_strip=%.2f us (%.1f ms/32K)\n",
               T, has_scales ? 1 : 0,
               us_conv, us_conv * 3.840,
               us_wy, us_wy * 3.840,
               us_pipe, us_pipe * 3.840);
    }

    cudaFree(d_raw); cudaFree(d_wsc); cudaFree(d_xsc); cudaFree(d_hist_ref); cudaFree(d_hist_opt); cudaFree(d_cw);
    cudaFree(d_ga_ref); cudaFree(d_gb_ref); cudaFree(d_ga_raw); cudaFree(d_gb_raw);
    cudaFree(d_negA); cudaFree(d_dt); cudaFree(d_state_ref); cudaFree(d_state_opt);
    cudaFree(d_qkv_ref); cudaFree(d_o_ref); cudaFree(d_qkv_strip); cudaFree(d_o_strip); cudaFree(d_o_all);
    cudaFree(d_gram); cudaFree(d_W); cudaFree(d_U0); cudaFree(d_QK_dec); cudaFree(d_G);
    return pass;
}

/* ============================================================================
 * 3. QSA Prefill Prep + Tiled16_v2 Indexer + MQ1-OMMA-P2T Sparse Attention
 *    Parity + M=512, 4096, 8192 + Chunk-0 M=8192 split boundary check!
 * ============================================================================ */
static bool test_qsa_prefill(uint32_t pos0, uint32_t T, bool paged, bool bench, L2Flusher* flusher, cudaStream_t stream) {
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u;
    constexpr uint32_t ratio = 4u, k_blocks = 512u;
    constexpr float eps = 1e-6f;
    const float q_scale = 1.0f / std::sqrt(static_cast<float>(D));
    const RopeArgs rp = make_rope_args(64u, 10000000.0f);

    const uint32_t total_ctx = pos0 + T;
    const uint32_t n_pages = (total_ctx + 15u) / 16u + 4u;
    const uint32_t total_cap = n_pages * 16u;
    const uint32_t n_block_cap = ((total_cap / ratio) + 15u) & ~15u;
    uint32_t ring = 32u;
    while (ring < T + 16u) ring <<= 1;
    const uint32_t ik_ring_mask = ring - 1u;

    Lcg rng(0x36D003ull + pos0 * 31u + T * 7u + (paged ? 1u : 0u));
    std::vector<int32_t> h_pt(n_pages);
    for (uint32_t i = 0; i < n_pages; ++i) h_pt[i] = static_cast<int32_t>(i);
    if (paged) {
        // Deterministic permutation of physical pages
        for (uint32_t i = n_pages - 1u; i > 0u; --i) {
            uint32_t j = rng.next_u32() % (i + 1u);
            std::swap(h_pt[i], h_pt[j]);
        }
    }

    // 3a. QSA Attn Prep Prefill F16 parity vs launch_qsa_attn_prep
    std::vector<__nv_bfloat16> h_qg_bf16(static_cast<size_t>(T) * H * 2u * D);
    std::vector<float> h_qg_f32(h_qg_bf16.size());
    std::vector<float> h_kp(static_cast<size_t>(T) * Hkv * D), h_vp(static_cast<size_t>(T) * Hkv * D);
    std::vector<float> h_iqk(static_cast<size_t>(T) * (Hi + 1u) * Di);
    std::vector<float> h_qn(D), h_kn(D), h_iqn_w(Di);
    for (size_t i = 0; i < h_qg_bf16.size(); ++i) {
        float v = rng.next_f32(1.0f);
        h_qg_bf16[i] = __float2bfloat16(v);
        h_qg_f32[i] = __bfloat162float(h_qg_bf16[i]);
    }
    for (auto& v : h_kp) v = rng.next_f32(1.0f);
    for (auto& v : h_vp) v = rng.next_f32(1.0f);
    for (auto& v : h_iqk) v = rng.next_f32(1.0f);
    for (auto& v : h_qn) v = 1.0f + rng.next_f32(0.1f);
    for (auto& v : h_kn) v = 1.0f + rng.next_f32(0.1f);
    for (auto& v : h_iqn_w) v = 1.0f + rng.next_f32(0.1f);

    __half *d_q_f16 = nullptr, *d_g_f16 = nullptr;
    float *d_q_f32 = nullptr, *d_g_f32 = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    uint8_t *d_kc_ref = nullptr, *d_vc_ref = nullptr, *d_kbs_ref = nullptr, *d_vbs_ref = nullptr;
    float *d_ksc = nullptr, *d_vsc = nullptr, *d_ksc_ref = nullptr, *d_vsc_ref = nullptr;
    float *d_iqn = nullptr, *d_ikc = nullptr;
    __nv_bfloat16* d_qg_bf16 = nullptr;
    float *d_qg_f32 = nullptr, *d_kp = nullptr, *d_vp = nullptr, *d_iqk = nullptr;
    float *d_qn = nullptr, *d_kn = nullptr, *d_iqnw = nullptr;
    int32_t* d_pt = nullptr;

    const size_t kv_slots = static_cast<size_t>(total_cap) * Hkv;
    CUDA_CHECK(cudaMalloc(&d_q_f16, static_cast<size_t>(T) * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_g_f16, static_cast<size_t>(T) * H * D * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_q_f32, static_cast<size_t>(T) * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g_f32, static_cast<size_t>(T) * H * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, kv_slots * (D / 2u)));
    CUDA_CHECK(cudaMalloc(&d_vc, kv_slots * (D / 2u)));
    CUDA_CHECK(cudaMalloc(&d_kbs, kv_slots * (D / 16u)));
    CUDA_CHECK(cudaMalloc(&d_vbs, kv_slots * (D / 16u)));
    CUDA_CHECK(cudaMalloc(&d_ksc, kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc_ref, kv_slots * (D / 2u)));
    CUDA_CHECK(cudaMalloc(&d_vc_ref, kv_slots * (D / 2u)));
    CUDA_CHECK(cudaMalloc(&d_kbs_ref, kv_slots * (D / 16u)));
    CUDA_CHECK(cudaMalloc(&d_vbs_ref, kv_slots * (D / 16u)));
    CUDA_CHECK(cudaMalloc(&d_ksc_ref, kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc_ref, kv_slots * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqn, static_cast<size_t>(T) * Hi * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ikc, static_cast<size_t>(ring) * Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qg_bf16, h_qg_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qg_f32, h_qg_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kp, h_kp.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vp, h_vp.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqk, h_iqk.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kn, D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_iqnw, Di * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));

    // Populate KV cache with deterministic valid NVFP4 data for all positions [0..total_cap)
    {
        std::vector<uint8_t> h_kv_q(kv_slots * (D / 2u));
        std::vector<uint8_t> h_kv_bs(kv_slots * (D / 16u));
        std::vector<float> h_kv_sc(kv_slots);
        for (size_t i = 0; i < h_kv_q.size(); ++i) h_kv_q[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (size_t i = 0; i < h_kv_bs.size(); ++i) h_kv_bs[i] = static_cast<uint8_t>(0x28u + (rng.next_u32() & 0x1Fu)); // valid UE4M3
        for (size_t i = 0; i < h_kv_sc.size(); ++i) h_kv_sc[i] = 0.01f + std::fabs(rng.next_f32(0.05f));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kv_q.data(), h_kv_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_kv_q.data(), h_kv_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs, h_kv_bs.data(), h_kv_bs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs, h_kv_bs.data(), h_kv_bs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ksc, h_kv_sc.data(), h_kv_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vsc, h_kv_sc.data(), h_kv_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc_ref, h_kv_q.data(), h_kv_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc_ref, h_kv_q.data(), h_kv_q.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs_ref, h_kv_bs.data(), h_kv_bs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs_ref, h_kv_bs.data(), h_kv_bs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ksc_ref, h_kv_sc.data(), h_kv_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vsc_ref, h_kv_sc.data(), h_kv_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    CUDA_CHECK(cudaMemcpy(d_qg_bf16, h_qg_bf16.data(), h_qg_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qg_f32, h_qg_f32.data(), h_qg_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_iqnw, h_iqn_w.data(), Di * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));

    const int32_t* pt_arg = paged ? d_pt : nullptr;
    launch_qsa_attn_prep(
        false, d_q_f32, d_g_f32, d_kc_ref, d_vc_ref, d_ksc_ref, d_vsc_ref, d_iqn, d_ikc,
        d_qg_f32, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqnw,
        H, Hkv, D, Hi, Di, pos0, T, nullptr, eps, rp, ik_ring_mask, nullptr, stream,
        pt_arg, true, d_kbs_ref, d_vbs_ref);
    launch_qsa_attn_prep_prefill_f16(
        false, true, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
        d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqnw,
        H, Hkv, D, Hi, Di, pos0, T, eps, rp, q_scale, ik_ring_mask, stream,
        pt_arg, true, d_kbs, d_vbs);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> q_ref(static_cast<size_t>(T) * H * D), q_opt(q_ref.size());
    std::vector<__half> q_opt_h(q_ref.size());
    CUDA_CHECK(cudaMemcpy(q_ref.data(), d_q_f32, q_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(q_opt_h.data(), d_q_f16, q_opt_h.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < q_ref.size(); ++i) {
        q_ref[i] *= q_scale;
        q_opt[i] = __half2float(q_opt_h[i]);
    }
    DiffStats st_prep = compare_f32(q_opt.data(), q_ref.data(), q_ref.size());
    bool pass_prep = (st_prep.non_finite == 0 && st_prep.cos_sim > 0.99999);
    printf("[QSA prep pos0=%5u T=%4u pg=%d] %s | Q relL2=%.3e cos=%.7f",
           pos0, T, paged ? 1 : 0, pass_prep ? "PASS" : "FAIL", st_prep.rel_l2, st_prep.cos_sim);
    if (bench) {
        double us = time_kernel_us([&]() {
            launch_qsa_attn_prep_prefill_f16(
                false, true, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqnw,
                H, Hkv, D, Hi, Di, pos0, T, eps, rp, q_scale, ik_ring_mask, stream,
                pt_arg, true, d_kbs, d_vbs);
        }, stream, 3, 15, flusher);
        double calls_32k = 10.0 * (32768.0 / static_cast<double>(T));
        printf(" | %.1f us/call (%.1f ms/32K)", us, us * calls_32k / 1000.0);
    }
    printf("\n");

    // 3b. QSA Tiled16_v2 FP8-TC Indexer Parity vs Reference (only when max_blocks > 1024)
    const uint32_t max_blocks = (pos0 + T) / ratio;
    bool pass_idx = true;
    int32_t* d_sel_blocks = nullptr;
    uint32_t* d_is_sparse = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sel_blocks, static_cast<size_t>(T) * k_blocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_is_sparse, static_cast<size_t>(T) * sizeof(uint32_t)));

    if (max_blocks > 1024u) {
        uint8_t* d_bk = nullptr;
        float* d_bks = nullptr;
        const size_t scratch_bytes = 144ull * 16ull * 1024ull * sizeof(uint64_t); // 18.87 MiB
        void* d_scratch = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bk, static_cast<size_t>(n_block_cap) * Di));
        CUDA_CHECK(cudaMalloc(&d_bks, static_cast<size_t>(n_block_cap) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

        std::vector<uint8_t> h_bk(static_cast<size_t>(n_block_cap) * Di);
        std::vector<float> h_bks(n_block_cap);
        for (size_t i = 0; i < h_bk.size(); ++i) {
            __nv_fp8_e4m3 f8(rng.next_f32(1.5f));
            std::memcpy(&h_bk[i], &f8, 1);
        }
        for (auto& v : h_bks) v = 0.01f + std::fabs(rng.next_f32(0.05f));
        CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));

        bool ok_idx = launch_qsa_idx_score_select_tiled_fp8_tc(
            d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
            T, pos0, stream, pt_arg, nullptr, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        // Verify parity against exact FP8-Q reference on first min(T, 64) tokens (100% bit-exact top-512!)
        const uint32_t check_T = std::min(T, 64u);
        std::vector<float> h_iq_fp8(static_cast<size_t>(check_T) * Hi * Di);
        {
            std::vector<float> h_iq_orig(static_cast<size_t>(check_T) * Hi * Di);
            CUDA_CHECK(cudaMemcpy(h_iq_orig.data(), d_iqn, h_iq_orig.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t r = 0u; r < check_T * Hi; ++r) {
                float am = 0.0f;
                for (uint32_t d = 0u; d < Di; ++d) am = std::max(am, std::fabs(h_iq_orig[static_cast<size_t>(r) * Di + d]));
                const float qsc = std::max(am * (1.0f / 448.0f), 1e-30f);
                const float inv = 1.0f / qsc;
                for (uint32_t d = 0u; d < Di; ++d) {
                    __nv_fp8_e4m3 f8(h_iq_orig[static_cast<size_t>(r) * Di + d] * inv);
                    h_iq_fp8[static_cast<size_t>(r) * Di + d] = static_cast<float>(f8) * qsc;
                }
            }
        }
        float* d_iq_fp8 = nullptr;
        float* d_ref_scores = nullptr;
        int32_t* d_ref_sel = nullptr;
        uint32_t* d_ref_sp = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iq_fp8, h_iq_fp8.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_iq_fp8, h_iq_fp8.data(), h_iq_fp8.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_ref_scores, static_cast<size_t>(check_T) * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ref_sel, static_cast<size_t>(check_T) * k_blocks * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_ref_sp, static_cast<size_t>(check_T) * sizeof(uint32_t)));

        launch_qsa_idx_score_batch(
            true, d_ref_scores, d_iq_fp8, d_bk, d_bks, n_block_cap, max_blocks, check_T, Hi, Di, pos0, ratio, k_blocks, stream, pt_arg);
        launch_qsa_idx_select_blocks(
            d_ref_sel, d_ref_sp, d_ref_scores, n_block_cap, k_blocks, ratio, pos0, check_T, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<int32_t> h_sel_opt(static_cast<size_t>(check_T) * k_blocks);
        std::vector<int32_t> h_sel_ref(static_cast<size_t>(check_T) * k_blocks);
        std::vector<uint32_t> h_sp_opt(check_T), h_sp_ref(check_T);
        CUDA_CHECK(cudaMemcpy(h_sel_opt.data(), d_sel_blocks, h_sel_opt.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sel_ref.data(), d_ref_sel, h_sel_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sp_opt.data(), d_is_sparse, check_T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sp_ref.data(), d_ref_sp, check_T * sizeof(uint32_t), cudaMemcpyDeviceToHost));

        size_t total_match = 0, total_checked = 0, bad_order = 0;
        for (uint32_t t = 0; t < check_T; ++t) {
            if (h_sp_opt[t] != h_sp_ref[t]) bad_order++;
            if (!h_sp_opt[t]) continue;
            const uint32_t nblk_t = (pos0 + t + 1u) / ratio;
            const int32_t* oa = &h_sel_opt[static_cast<size_t>(t) * k_blocks];
            const int32_t* ra = &h_sel_ref[static_cast<size_t>(t) * k_blocks];
            for (uint32_t k = 0; k < k_blocks; ++k) {
                if (oa[k] < 0 || static_cast<uint32_t>(oa[k]) >= nblk_t) bad_order++;
                if (k > 0u && oa[k] <= oa[k - 1u]) bad_order++;
            }
            uint32_t i = 0, j = 0;
            while (i < k_blocks && j < k_blocks) {
                if (oa[i] == ra[j]) { total_match++; i++; j++; }
                else if (oa[i] < ra[j]) i++;
                else j++;
            }
            total_checked += k_blocks;
        }
        double recall = total_checked ? (static_cast<double>(total_match) / static_cast<double>(total_checked)) : 1.0;
        pass_idx = ok_idx && bad_order == 0 && recall >= 0.995;
        printf("[QSA idx_v2 pos0=%5u T=%4u pg=%d] %s | bad_order=%zu exact_fp8q_recall=%.5f",
               pos0, T, paged ? 1 : 0, pass_idx ? "PASS" : "FAIL", bad_order, recall);
        if (bench) {
            double us = time_kernel_us([&]() {
                launch_qsa_idx_score_select_tiled_fp8_tc(
                    d_sel_blocks, d_is_sparse, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
                    T, pos0, stream, pt_arg, nullptr, nullptr);
            }, stream, 3, 15, flusher);
            double calls_32k = 10.0 * (28672.0 / static_cast<double>(T));
            printf(" | %.1f us/call (%.1f ms/32K @avgctx)", us, us * calls_32k / 1000.0);
        }
        printf("\n");

        cudaFree(d_iq_fp8); cudaFree(d_ref_scores); cudaFree(d_ref_sel); cudaFree(d_ref_sp);
        cudaFree(d_bk); cudaFree(d_bks); cudaFree(d_scratch);
    } else {
        // Synthesize valid sorted sel_blocks for sparse attention test
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * k_blocks, 0);
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t nblk_t = (pos0 + t + 1u) / ratio;
            if (nblk_t > k_blocks) {
                for (uint32_t k = 0; k < k_blocks; ++k) {
                    h_sel[static_cast<size_t>(t) * k_blocks + k] = static_cast<int32_t>((k * nblk_t) / k_blocks);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel_blocks, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    // 3c. QSA Sparse Attention (MQ1-OMMA-P2T Q2T & Q1T) Parity vs launch_qsa_attention_prefill_sparse_f16
    const uint32_t sparse_pos0 = (k_blocks + 1u) * ratio - 1u;
    const uint32_t T_dense = (pos0 >= sparse_pos0) ? 0u : std::min(T, sparse_pos0 - pos0);
    const uint32_t T_sparse = T - T_dense;
    bool pass_attn = true;
    if (T_sparse > 0u) {
        __half *d_o_ref = nullptr, *d_o_q2t = nullptr, *d_o_q1t = nullptr;
        CUDA_CHECK(cudaMalloc(&d_o_ref, static_cast<size_t>(T) * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_o_q2t, static_cast<size_t>(T) * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_o_q1t, static_cast<size_t>(T) * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_o_ref, 0, static_cast<size_t>(T) * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_o_q2t, 0, static_cast<size_t>(T) * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMemset(d_o_q1t, 0, static_cast<size_t>(T) * H * D * sizeof(__half)));

        bool ok_ref = launch_qsa_attention_prefill_sparse_f16(
            false, d_o_ref, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc,
            d_sel_blocks, k_blocks, H, Hkv, pos0, T_dense, T_sparse, stream, pt_arg,
            true, d_kbs, d_vbs);
        bool ok_q2t = launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o_q2t, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
            d_sel_blocks, k_blocks, H, Hkv, D, pos0, T_dense, T_sparse, true, stream, pt_arg);
        bool ok_q1t = launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o_q1t, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
            d_sel_blocks, k_blocks, H, Hkv, D, pos0, T_dense, T_sparse, false, stream, pt_arg);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const size_t sp_elems = static_cast<size_t>(T_sparse) * H * D;
        const size_t sp_off = static_cast<size_t>(T_dense) * H * D;
        std::vector<__half> h_ref(sp_elems), h_q2t(sp_elems), h_q1t(sp_elems);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_o_ref + sp_off, sp_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_q2t.data(), d_o_q2t + sp_off, sp_elems * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_q1t.data(), d_o_q1t + sp_off, sp_elems * sizeof(__half), cudaMemcpyDeviceToHost));

        DiffStats s2 = compare_f16(h_q2t.data(), h_ref.data(), sp_elems);
        DiffStats s1 = compare_f16(h_q1t.data(), h_ref.data(), sp_elems);
        pass_attn = ok_ref && ok_q2t && ok_q1t && s2.non_finite == 0 && s1.non_finite == 0 &&
                    s2.cos_sim > 0.9950 && s1.cos_sim > 0.9880;
        printf("[QSA OMMA pos0=%5u T=%4u Tsp=%4u pg=%d] %s | Q2T cos=%.6f relL2=%.4f | Q1T cos=%.6f relL2=%.4f",
               pos0, T, T_sparse, paged ? 1 : 0, pass_attn ? "PASS" : "FAIL",
               s2.cos_sim, s2.rel_l2, s1.cos_sim, s1.rel_l2);
        if (bench) {
            double us2 = time_kernel_us([&]() {
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o_q2t, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel_blocks, k_blocks, H, Hkv, D, pos0, T_dense, T_sparse, true, stream, pt_arg);
            }, stream, 3, 12, flusher);
            double us1 = time_kernel_us([&]() {
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o_q1t, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel_blocks, k_blocks, H, Hkv, D, pos0, T_dense, T_sparse, false, stream, pt_arg);
            }, stream, 3, 12, flusher);
            // Also test realistic ~75% block overlap between adjacent tokens (typical real text!)
            std::vector<int32_t> h_sel_ov(static_cast<size_t>(T) * k_blocks);
            for (uint32_t t = 0u; t < T; ++t) {
                const uint32_t nblk_t = std::max(k_blocks + 1u, (pos0 + t + 1u) / ratio);
                const uint32_t base_shift = (t / 4u) * 16u;
                for (uint32_t k = 0u; k < k_blocks; ++k) {
                    uint32_t b = (k < 64u) ? k : (64u + ((k - 64u) * (nblk_t - 64u)) / (k_blocks - 64u));
                    if (k >= 128u && k < 256u) b = std::min(nblk_t - 1u, (b + (t & 3u)) );
                    else if (k >= 256u && k < 384u) b = std::min(nblk_t - 1u, b + (base_shift % 7u));
                    h_sel_ov[static_cast<size_t>(t) * k_blocks + k] = static_cast<int32_t>(b);
                }
                std::sort(&h_sel_ov[static_cast<size_t>(t) * k_blocks], &h_sel_ov[static_cast<size_t>(t) * k_blocks + k_blocks]);
                for (uint32_t k = 1u; k < k_blocks; ++k) {
                    if (h_sel_ov[static_cast<size_t>(t) * k_blocks + k] <= h_sel_ov[static_cast<size_t>(t) * k_blocks + k - 1u]) {
                        h_sel_ov[static_cast<size_t>(t) * k_blocks + k] = std::min(static_cast<int32_t>(nblk_t - 1u), h_sel_ov[static_cast<size_t>(t) * k_blocks + k - 1u] + 1);
                    }
                }
            }
            CUDA_CHECK(cudaMemcpy(d_sel_blocks, h_sel_ov.data(), h_sel_ov.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            double us2_ov = time_kernel_us([&]() {
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o_q2t, d_q_f16, d_g_f16, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs,
                    d_sel_blocks, k_blocks, H, Hkv, D, pos0, T_dense, T_sparse, true, stream, pt_arg);
            }, stream, 3, 12, flusher);
            double calls_32k = (T_sparse == 4096u) ? 63.0 : (63.0 * 4096.0 / static_cast<double>(T_sparse));
            printf("\n   BENCH: Q2T(rand)=%.1f us (%.1f ms/32K) | Q1T(rand)=%.1f us (%.1f ms/32K) | Q2T(ov75)=%.1f us (%.1f ms/32K)",
                   us2, us2 * calls_32k / 1000.0,
                   us1, us1 * calls_32k / 1000.0,
                   us2_ov, us2_ov * calls_32k / 1000.0);
        }
        printf("\n");

        cudaFree(d_o_ref); cudaFree(d_o_q2t); cudaFree(d_o_q1t);
    }

    cudaFree(d_sel_blocks); cudaFree(d_is_sparse);
    cudaFree(d_q_f16); cudaFree(d_g_f16); cudaFree(d_q_f32); cudaFree(d_g_f32);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs); cudaFree(d_ksc); cudaFree(d_vsc);
    cudaFree(d_kc_ref); cudaFree(d_vc_ref); cudaFree(d_kbs_ref); cudaFree(d_vbs_ref); cudaFree(d_ksc_ref); cudaFree(d_vsc_ref);
    cudaFree(d_iqn); cudaFree(d_ikc); cudaFree(d_qg_bf16); cudaFree(d_qg_f32);
    cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_iqk); cudaFree(d_qn); cudaFree(d_kn); cudaFree(d_iqnw); cudaFree(d_pt);
    return pass_prep && pass_idx && pass_attn;
}

/* ============================================================================
 * 4. C8/C4 Polish: GDN Batch Decode (B=1,2,4,8) & QSA Batch Verify (K1 & W8)
 * ============================================================================ */
static bool test_gdn_batch_decode(uint32_t B, bool state_bf16, bool bench, L2Flusher* flusher, cudaStream_t stream) {
    constexpr uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    constexpr uint32_t C = (2u * Hk + Hv) * Dl;
    constexpr uint64_t state_stride = static_cast<uint64_t>(Hv) * Dl * Dl;
    const size_t elem_sz = state_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);

    Lcg rng(0x36D004ull + B * 13u + (state_bf16 ? 1u : 0u));
    std::vector<float> h_qkv(static_cast<size_t>(B) * C);
    std::vector<float> h_a(static_cast<size_t>(B) * Hv), h_b(static_cast<size_t>(B) * Hv);
    std::vector<float> h_st_f32(static_cast<size_t>(B) * state_stride);
    std::vector<__nv_bfloat16> h_st_bf16(state_bf16 ? h_st_f32.size() : 1u);
    for (auto& v : h_qkv) v = rng.next_f32(0.5f);
    for (auto& v : h_a) v = 0.5f + std::fabs(rng.next_f32(0.45f));
    for (auto& v : h_b) v = 0.05f + std::fabs(rng.next_f32(0.4f));
    for (size_t i = 0; i < h_st_f32.size(); ++i) {
        float v = rng.next_f32(0.5f);
        if (state_bf16) {
            h_st_bf16[i] = __float2bfloat16(v);
            h_st_f32[i] = __bfloat162float(h_st_bf16[i]);
        } else {
            h_st_f32[i] = v;
        }
    }

    // CPU exact reference
    std::vector<float> ref_out(static_cast<size_t>(B) * Hv * Dl, 0.0f);
    std::vector<float> ref_st = h_st_f32;
    for (uint32_t s = 0; s < B; ++s) {
        for (uint32_t h = 0; h < Hv; ++h) {
            const uint32_t kh = h / (Hv / Hk);
            const float* q = &h_qkv[static_cast<size_t>(s) * C + kh * Dl];
            const float* k = q + Hk * Dl;
            const float* v = &h_qkv[static_cast<size_t>(s) * C + (2u * Hk + h) * Dl];
            const float dec = h_a[s * Hv + h];
            const float bet = h_b[s * Hv + h];
            for (uint32_t dv = 0; dv < Dl; ++dv) {
                float* row = &ref_st[s * state_stride + (h * Dl + dv) * Dl];
                float u = 0.0f;
                for (uint32_t dk = 0; dk < Dl; ++dk) {
                    row[dk] *= dec;
                    u += row[dk] * k[dk];
                }
                const float delta = (v[dv] - u) * bet;
                float o = 0.0f;
                for (uint32_t dk = 0; dk < Dl; ++dk) {
                    row[dk] += k[dk] * delta;
                    o += row[dk] * q[dk];
                }
                ref_out[(s * Hv + h) * Dl + dv] = o;
            }
        }
    }

    float *d_o = nullptr, *d_qkv = nullptr, *d_a = nullptr, *d_b = nullptr;
    void* d_st = nullptr;
    CUDA_CHECK(cudaMalloc(&d_o, ref_out.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_b, h_b.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st, static_cast<size_t>(B) * state_stride * elem_sz));
    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_b, h_b.data(), h_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (state_bf16) CUDA_CHECK(cudaMemcpy(d_st, h_st_bf16.data(), h_st_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    else            CUDA_CHECK(cudaMemcpy(d_st, h_st_f32.data(), h_st_f32.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = launch_gdn_scan_batch_decode(
        d_o, d_st, d_qkv, d_a, d_b, B, Hk, Hv, Dl, false, state_stride, stream, nullptr, state_bf16);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got_o(ref_out.size());
    CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    DiffStats st = compare_f32(got_o.data(), ref_out.data(), ref_out.size());
    bool pass = ok && st.non_finite == 0 && st.max_abs < 2e-4;
    printf("[GDN batch_decode B=%u bf16=%d] %s | max_abs=%.3e cos=%.8f",
           B, state_bf16 ? 1 : 0, pass ? "PASS" : "FAIL", st.max_abs, st.cos_sim);
    if (bench) {
        double us = time_kernel_us([&]() {
            launch_gdn_scan_batch_decode(
                d_o, d_st, d_qkv, d_a, d_b, B, Hk, Hv, Dl, false, state_stride, stream, nullptr, state_bf16);
        }, stream, 5, 30, flusher);
        double bytes = 2.0 * static_cast<double>(B) * static_cast<double>(state_stride) * static_cast<double>(elem_sz);
        printf(" | %.2f us/layer (%.2f ms/30L, %.1f GB/s)", us, us * 30.0 / 1000.0, bytes / (us * 1e3));
    }
    printf("\n");

    cudaFree(d_o); cudaFree(d_qkv); cudaFree(d_a); cudaFree(d_b); cudaFree(d_st);
    return pass;
}

static bool test_qsa_batch_verify(uint32_t B, uint32_t W, uint32_t ctx_pos, bool bench, L2Flusher* flusher, cudaStream_t stream) {
    constexpr uint32_t H = 16u, Hkv = 2u, D = 256u, ratio = 4u;
    const uint32_t u_stride = 1024u;
    const uint32_t splits = (B >= 8u) ? 6u : 12u;
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    const uint32_t total_ctx = ctx_pos + W + 16u;
    const uint64_t kv_stride_b = static_cast<uint64_t>(total_ctx) * Hkv * (D / 2u);
    const uint64_t kvs_stride = static_cast<uint64_t>(total_ctx) * Hkv;
    const uint64_t kvbs_stride = static_cast<uint64_t>(total_ctx) * Hkv * (D / 16u);

    Lcg rng(0x36D005ull + B * 37u + W * 11u);
    BatchDecodeControl h_bctrl{};
    for (uint32_t s = 0; s < B; ++s) {
        h_bctrl.slot_ids[s] = s;
        h_bctrl.pos[s] = ctx_pos;
    }

    std::vector<float> h_q(static_cast<size_t>(W) * B * H * D);
    std::vector<float> h_g(h_q.size());
    for (auto& v : h_q) v = rng.next_f32(0.8f);
    for (auto& v : h_g) v = rng.next_f32(0.8f);

    std::vector<uint8_t> h_kc(static_cast<size_t>(B) * kv_stride_b);
    std::vector<uint8_t> h_vc(static_cast<size_t>(B) * kv_stride_b);
    std::vector<uint8_t> h_kbs(static_cast<size_t>(B) * kvbs_stride);
    std::vector<uint8_t> h_vbs(static_cast<size_t>(B) * kvbs_stride);
    std::vector<float> h_ksc(static_cast<size_t>(B) * kvs_stride);
    std::vector<float> h_vsc(static_cast<size_t>(B) * kvs_stride);
    for (auto& v : h_kc) v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (auto& v : h_vc) v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (auto& v : h_kbs) v = static_cast<uint8_t>(0x28u + (rng.next_u32() & 0x1Fu));
    for (auto& v : h_vbs) v = static_cast<uint8_t>(0x28u + (rng.next_u32() & 0x1Fu));
    for (auto& v : h_ksc) v = 0.01f + std::fabs(rng.next_f32(0.05f));
    for (auto& v : h_vsc) v = 0.01f + std::fabs(rng.next_f32(0.05f));

    // Sparse union: 560 unique blocks per session
    const uint32_t ucnt = 560u;
    const uint32_t mask_bits = (W <= 4u) ? 4u : 8u;
    const uint32_t all_mask = (1u << W) - 1u;
    std::vector<uint32_t> h_up(static_cast<size_t>(B) * u_stride, 0u);
    std::vector<uint32_t> h_uc(B, ucnt);
    for (uint32_t s = 0; s < B; ++s) {
        const uint32_t nblk = ctx_pos / ratio;
        for (uint32_t i = 0; i < ucnt; ++i) {
            uint32_t blk = (i * nblk) / ucnt;
            uint32_t m = (rng.next_u32() & all_mask);
            if (m == 0u) m = 1u;
            h_up[static_cast<size_t>(s) * u_stride + i] = (blk << mask_bits) | m;
        }
    }

    BatchDecodeControl* d_bctrl = nullptr;
    float *d_o = nullptr, *d_part = nullptr, *d_q = nullptr, *d_g = nullptr, *d_ksc = nullptr, *d_vsc = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    uint32_t *d_up = nullptr, *d_uc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bctrl, sizeof(BatchDecodeControl)));
    CUDA_CHECK(cudaMalloc(&d_o, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(W) * B * H * splits * (D + 2u) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
    CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
    CUDA_CHECK(cudaMalloc(&d_ksc, h_ksc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vsc, h_vsc.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up, h_up.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_uc, h_uc.size() * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_bctrl, &h_bctrl, sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up, h_up.data(), h_up.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uc, h_uc.data(), h_uc.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));

    bool ok = false;
    if (W <= 4u) {
        ok = launch_qsa_attention_batch_verify_k1(
            false, d_o, d_part, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_up, d_uc,
            H, Hkv, D, B, W, d_bctrl, ratio, u_stride, splits, scale, kv_stride_b, kvs_stride, stream,
            nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
    } else {
        ok = launch_qsa_attention_batch_verify(
            false, d_o, d_part, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_up, d_uc,
            H, Hkv, D, B, W, d_bctrl, ratio, u_stride, splits, scale, kv_stride_b, kvs_stride, stream,
            nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> got_o(h_q.size());
    CUDA_CHECK(cudaMemcpy(got_o.data(), d_o, got_o.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int nf = 0;
    double l2 = 0.0;
    for (float x : got_o) { if (!std::isfinite(x)) nf++; else l2 += static_cast<double>(x) * x; }
    bool pass = ok && nf == 0 && l2 > 0.0;
    printf("[QSA batch_verify B=%u W=%u ctx=%u] %s | nf=%d l2=%.4f",
           B, W, ctx_pos, pass ? "PASS" : "FAIL", nf, std::sqrt(l2));
    if (bench) {
        double us = time_kernel_us([&]() {
            if (W <= 4u) {
                launch_qsa_attention_batch_verify_k1(
                    false, d_o, d_part, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_up, d_uc,
                    H, Hkv, D, B, W, d_bctrl, ratio, u_stride, splits, scale, kv_stride_b, kvs_stride, stream,
                    nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
            } else {
                launch_qsa_attention_batch_verify(
                    false, d_o, d_part, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_up, d_uc,
                    H, Hkv, D, B, W, d_bctrl, ratio, u_stride, splits, scale, kv_stride_b, kvs_stride, stream,
                    nullptr, 0u, true, d_kbs, d_vbs, kvbs_stride);
            }
        }, stream, 5, 25, flusher);
        printf(" | %.2f us/layer (%.3f ms/10L)", us, us * 10.0 / 1000.0);
    }
    printf("\n");

    cudaFree(d_bctrl); cudaFree(d_o); cudaFree(d_part); cudaFree(d_q); cudaFree(d_g);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs); cudaFree(d_ksc); cudaFree(d_vsc);
    cudaFree(d_up); cudaFree(d_uc);
    return pass;
}

int main(int argc, char** argv) {
    bool sanitizer = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
        if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));
    L2Flusher flusher;
    if (!sanitizer) flusher.init();
    L2Flusher* flp = sanitizer ? nullptr : &flusher;

    bool all_ok = true;
    printf("=== Track 36D GDN + QSA Prefill & C8/C4 Test Suite (%s) ===\n",
           sanitizer ? "SANITIZER" : (bench_only ? "BENCH" : "FULL"));

    if (sanitizer) {
        all_ok &= test_ple_prefill(512u, false, flp, stream);
        all_ok &= test_gdn_prefill(512u, true, false, flp, stream);
        all_ok &= test_gdn_prefill(512u, false, false, flp, stream);
        all_ok &= test_qsa_prefill(4096u, 512u, true, false, flp, stream);
        all_ok &= test_qsa_prefill(4096u, 512u, false, false, flp, stream);
        all_ok &= test_gdn_batch_decode(4u, true, false, flp, stream);
        all_ok &= test_gdn_batch_decode(8u, true, false, flp, stream);
        all_ok &= test_qsa_batch_verify(8u, 2u, 4096u, false, flp, stream);
        all_ok &= test_qsa_batch_verify(4u, 8u, 4096u, false, flp, stream);
    } else {
        if (!bench_only) {
            // Parity across M=512, 4096, 8192 + Chunk-0 M=8192 boundary!
            all_ok &= test_ple_prefill(512u, false, flp, stream);
            all_ok &= test_gdn_prefill(512u, true, false, flp, stream);
            all_ok &= test_gdn_prefill(512u, false, false, flp, stream);
            all_ok &= test_qsa_prefill(4096u, 512u, true, false, flp, stream);
            all_ok &= test_qsa_prefill(0u, 4352u, true, false, flp, stream); // exercises 4096 MQ4->MQ1 split!
            all_ok &= test_gdn_batch_decode(1u, true, false, flp, stream);
            all_ok &= test_gdn_batch_decode(2u, true, false, flp, stream);
        }
        // Full M=4096 & M=8192 parity + microbench
        all_ok &= test_ple_prefill(4096u, true, flp, stream);
        all_ok &= test_ple_prefill(8192u, true, flp, stream);
        all_ok &= test_gdn_prefill(4096u, true, true, flp, stream);
        all_ok &= test_gdn_prefill(4096u, false, true, flp, stream);
        all_ok &= test_gdn_prefill(8192u, true, true, flp, stream);
        all_ok &= test_qsa_prefill(16384u, 4096u, true, true, flp, stream);
        all_ok &= test_qsa_prefill(16384u, 8192u, true, true, flp, stream);
        all_ok &= test_gdn_batch_decode(4u, true, true, flp, stream);
        all_ok &= test_gdn_batch_decode(8u, true, true, flp, stream);
        all_ok &= test_qsa_batch_verify(8u, 2u, 4096u, true, flp, stream);
        all_ok &= test_qsa_batch_verify(4u, 4u, 4096u, true, flp, stream);
        all_ok &= test_qsa_batch_verify(4u, 8u, 4096u, true, flp, stream);
    }

    if (!sanitizer) flusher.destroy();
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("=== OVERALL: %s ===\n", all_ok ? "ALL PASS" : "FAILED");
    return all_ok ? 0 : 1;
}
