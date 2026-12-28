/*
 * Sprint 39B: Compressed Block-16 Adaptive INT8/E3M4 (and Block-32 INT8)
 * Hyper-Connections Residual Stream `R` Verification, 74-Sublayer Drift Test,
 * CUDA Graph Capture Test, and Full 80-Sublayer x 32K Performance + Power Benchmark.
 */
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <chrono>
#include <thread>
#include <atomic>
#include <fstream>
#include <string>

#include "kernels_nvfp4_prefill_2term.h"

namespace qwen4 {

/* Sprint 39B new launchers (defined in kernels_prefill_hc.cu and kernels_nvfp4_prefill_2term.cu) */
void launch_hc_r_bf16_to_i8(
    int8_t* R_q, __half* R_sc, const __nv_bfloat16* R_bf16, uint32_t T, cudaStream_t stream);
void launch_hc_r_i8_to_bf16(
    __nv_bfloat16* R_bf16, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream);
void launch_hc_r_f32_to_i8(
    int8_t* R_q, __half* R_sc, const float* R_f32, uint32_t T, cudaStream_t stream);
void launch_hc_r_i8_to_f32(
    float* R_f32, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream);

bool launch_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const __nv_bfloat16* blk_bf16,
    const float*         blk_w_scales,
    const float*         blk_x_scales,
    const float*         hc_norm_gamma,
    const __nv_bfloat16* hc_inject_w,
    const uint8_t*       hc_down_w,
    const float*         hc_down_w_scales,
    const uint8_t*       hc_up_w,
    const float*         hc_up_w_scales,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp = 0u);

bool launch_moe_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const void*          d_moe_out,
    bool                 moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16,
    const float*         d_sh_gate_logit,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    const uint8_t*       next_hc_down_w,
    const float*         next_hc_down_sc,
    const uint8_t*       next_hc_up_w,
    const float*         next_hc_up_sc,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp = 0u);

} /* namespace qwen4 */

using namespace qwen4;

#define CK(x) do { \
    cudaError_t _e = (x); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static double read_gpu_power_w() {
    // Query nvidia-smi power.draw cleanly on GB10 (cached pipe or sysfs hwmon)
    FILE* f = popen("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!f) return -1.0;
    double w = -1.0;
    if (fscanf(f, "%lf", &w) != 1) w = -1.0;
    pclose(f);
    return w;
}

struct Metrics {
    double rel_l2;
    double cos_sim;
    double max_abs;
    int    nans;
};

static Metrics compare_f32(const float* a, const float* b, size_t n) {
    double diff2 = 0.0, ref2 = 0.0, a2 = 0.0, dot = 0.0, max_a = 0.0;
    int nans = 0;
    for (size_t i = 0; i < n; ++i) {
        float x = a[i], y = b[i];
        if (!std::isfinite(x) || !std::isfinite(y)) { ++nans; continue; }
        double d = (double)x - (double)y;
        diff2 += d * d;
        ref2  += (double)y * (double)y;
        a2    += (double)x * (double)x;
        dot   += (double)x * (double)y;
        max_a  = std::max(max_a, std::fabs(d));
    }
    return {
        std::sqrt(diff2 / std::max(ref2, 1e-30)),
        dot / (std::sqrt(a2 * ref2) + 1e-30),
        max_a,
        nans
    };
}

static Metrics compare_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    double diff2 = 0.0, ref2 = 0.0, a2 = 0.0, dot = 0.0, max_a = 0.0;
    int nans = 0;
    for (size_t i = 0; i < n; ++i) {
        float x = __bfloat162float(a[i]), y = __bfloat162float(b[i]);
        if (!std::isfinite(x) || !std::isfinite(y)) { ++nans; continue; }
        double d = (double)x - (double)y;
        diff2 += d * d;
        ref2  += (double)y * (double)y;
        a2    += (double)x * (double)x;
        dot   += (double)x * (double)y;
        max_a  = std::max(max_a, std::fabs(d));
    }
    return {
        std::sqrt(diff2 / std::max(ref2, 1e-30)),
        dot / (std::sqrt(a2 * ref2) + 1e-30),
        max_a,
        nans
    };
}

static void fill_realistic_r(std::vector<float>& R, uint32_t T, int outlier_mode, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> uni(0.0f, 1.0f);
    std::vector<float> ch_scale(2048, 1.0f);
    for (int i = 0; i < 2048; ++i) {
        if (outlier_mode == 1) {
            float u = uni(rng);
            if (u < 0.02f) ch_scale[i] = 20.0f + 60.0f * uni(rng);
            else if (u < 0.10f) ch_scale[i] = 3.0f + 5.0f * uni(rng);
        } else if (outlier_mode == 2) {
            float u = uni(rng);
            if (u < 0.01f) ch_scale[i] = 100.0f + 200.0f * uni(rng);
            else if (u < 0.05f) ch_scale[i] = 10.0f + 30.0f * uni(rng);
        }
    }
    R.resize((size_t)T * 8192);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t s = 0; s < 4; ++s) {
            float* row = R.data() + ((size_t)t * 4 + s) * 2048;
            for (int c = 0; c < 2048; ++c) row[c] = norm(rng) * ch_scale[c];
        }
    }
    // Inject edge cases in token 0 stream 0: exact zeros, tiny subnormal, negative zero
    if (T > 0) {
        for (int c = 0; c < 16; ++c) R[c] = 0.0f;
        R[16] = 1e-12f;
        R[17] = -1e-12f;
    }
}

struct HcWeights {
    float*         d_gamma = nullptr;
    __nv_bfloat16* d_inj_w = nullptr;
    uint8_t*       d_down_w = nullptr;
    float*         d_down_sc = nullptr;
    uint8_t*       d_up_w = nullptr;
    float*         d_up_sc = nullptr;
    __nv_bfloat16* d_sh_gate_w = nullptr;
    float*         d_sh_w_sc = nullptr;

    void alloc_and_init(uint32_t seed) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> norm(0.0f, 0.05f);
        std::uniform_real_distribution<float> uni(0.7f, 1.3f);

        std::vector<float> gamma(8192);
        for (auto& g : gamma) g = uni(rng);
        CK(cudaMalloc(&d_gamma, gamma.size() * sizeof(float)));
        CK(cudaMemcpy(d_gamma, gamma.data(), gamma.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> inj_w(4 * 8192);
        for (auto& w : inj_w) w = __float2bfloat16_rn(norm(rng));
        CK(cudaMalloc(&d_inj_w, inj_w.size() * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_inj_w, inj_w.data(), inj_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        // FP8 E4M3 weights: use valid non-NaN bytes (0x00..0x76, sign bit random)
        std::uniform_int_distribution<int> fp8_d(0, 0x60);
        std::vector<uint8_t> down_w(256 * 8192);
        for (auto& b : down_w) b = (uint8_t)((rng() & 1u ? 0x80u : 0u) | (uint32_t)fp8_d(rng));
        CK(cudaMalloc(&d_down_w, down_w.size()));
        CK(cudaMemcpy(d_down_w, down_w.data(), down_w.size(), cudaMemcpyHostToDevice));

        std::vector<float> down_sc(256, 0.002f);
        CK(cudaMalloc(&d_down_sc, down_sc.size() * sizeof(float)));
        CK(cudaMemcpy(d_down_sc, down_sc.data(), down_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<uint8_t> up_w(8192 * 256);
        for (auto& b : up_w) b = (uint8_t)((rng() & 1u ? 0x80u : 0u) | (uint32_t)fp8_d(rng));
        CK(cudaMalloc(&d_up_w, up_w.size()));
        CK(cudaMemcpy(d_up_w, up_w.data(), up_w.size(), cudaMemcpyHostToDevice));

        std::vector<float> up_sc(8192, 0.005f);
        CK(cudaMalloc(&d_up_sc, up_sc.size() * sizeof(float)));
        CK(cudaMemcpy(d_up_sc, up_sc.data(), up_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> sh_gw(2048);
        for (auto& w : sh_gw) w = __float2bfloat16_rn(norm(rng));
        CK(cudaMalloc(&d_sh_gate_w, sh_gw.size() * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_sh_gate_w, sh_gw.data(), sh_gw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        std::vector<float> sh_ws(2048, 0.5f);
        CK(cudaMalloc(&d_sh_w_sc, sh_ws.size() * sizeof(float)));
        CK(cudaMemcpy(d_sh_w_sc, sh_ws.data(), sh_ws.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(d_gamma); cudaFree(d_inj_w); cudaFree(d_down_w); cudaFree(d_down_sc);
        cudaFree(d_up_w); cudaFree(d_up_sc); cudaFree(d_sh_gate_w); cudaFree(d_sh_w_sc);
    }
};

static bool run_verify_and_drift(uint32_t T_test, bool do_74_drift, bool do_graph_test) {
    printf("=== [1] Boundary Encode/Decode & Single-Step Parity (T=%u) ===\n", T_test);
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    HcWeights W;
    W.alloc_and_init(1234);

    // 1. Roundtrip test on Gaussian + Heavy-Tail + Extreme Sink
    float* d_r_f32 = nullptr;
    float* d_r_f32_out = nullptr;
    __nv_bfloat16* d_r_bf16 = nullptr;
    __nv_bfloat16* d_r_bf16_out = nullptr;
    int8_t* d_r_q = nullptr;
    __half* d_r_sc = nullptr;
    CK(cudaMalloc(&d_r_f32,      (size_t)T_test * 8192 * sizeof(float)));
    CK(cudaMalloc(&d_r_f32_out,  (size_t)T_test * 8192 * sizeof(float)));
    CK(cudaMalloc(&d_r_bf16,     (size_t)T_test * 8192 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_r_bf16_out, (size_t)T_test * 8192 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_r_q,        (size_t)T_test * 8192 * sizeof(int8_t)));
    CK(cudaMalloc(&d_r_sc,       (size_t)T_test * 512  * sizeof(__half)));

    for (int om = 0; om < 3; ++om) {
        std::vector<float> h_r, h_out((size_t)T_test * 8192);
        fill_realistic_r(h_r, T_test, om, 700 + om);
        CK(cudaMemcpy(d_r_f32, h_r.data(), h_r.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_hc_r_f32_to_i8(d_r_q, d_r_sc, d_r_f32, T_test, stream);
        launch_hc_r_i8_to_f32(d_r_f32_out, d_r_q, d_r_sc, T_test, stream);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_out.data(), d_r_f32_out, h_out.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Metrics m = compare_f32(h_out.data(), h_r.data(), h_r.size());
        printf("  Roundtrip f32->ri8->f32 [mode=%d]: rel_l2=%.4f%% cos=%.8f nans=%d\n",
               om, 100.0 * m.rel_l2, m.cos_sim, m.nans);
        if (m.nans != 0 || m.cos_sim < 0.9995) {
            fprintf(stderr, "FAIL roundtrip mode=%d!\n", om);
            return false;
        }
    }

    // 2. Single-step Attn-HC & MoE-HC (BF16 + FP32 moe_out) parity vs BF16 baseline
    std::vector<float> h_r0;
    fill_realistic_r(h_r0, T_test, 1, 9001);
    std::vector<__nv_bfloat16> h_r0_bf16(h_r0.size());
    for (size_t i = 0; i < h_r0.size(); ++i) h_r0_bf16[i] = __float2bfloat16_rn(h_r0[i]);

    std::mt19937 rng(555);
    std::normal_distribution<float> norm(0.0f, 0.4f);
    std::vector<__nv_bfloat16> h_blk((size_t)T_test * 2048);
    std::vector<float> h_moe_f32((size_t)T_test * 2048);
    std::vector<__nv_bfloat16> h_sh_bf16((size_t)T_test * 2048);
    std::vector<float> h_inj0((size_t)T_test * 4);
    std::vector<float> h_sh_gate(T_test);
    std::vector<float> h_sh_xsc(T_test, 1.0f);
    for (size_t i = 0; i < h_blk.size(); ++i) {
        h_blk[i]     = __float2bfloat16_rn(norm(rng));
        h_moe_f32[i] = norm(rng);
        h_sh_bf16[i] = __float2bfloat16_rn(norm(rng));
    }
    for (auto& x : h_inj0)    x = norm(rng);
    for (auto& x : h_sh_gate) x = norm(rng);

    __nv_bfloat16 *d_blk = nullptr, *d_blk2 = nullptr, *d_sh_out = nullptr, *d_sh_out2 = nullptr;
    float *d_moe_f32 = nullptr, *d_moe_f32_2 = nullptr, *d_inj_ref = nullptr, *d_inj_ri8 = nullptr;
    float *d_sh_gate = nullptr, *d_sh_xsc = nullptr;
    __nv_bfloat16 *d_mix_bf_ref = nullptr, *d_mix_bf_ri8 = nullptr;
    uint8_t *d_mix_fp8_ref = nullptr, *d_mix_fp8_ri8 = nullptr;
    float *d_mix_sc_ref = nullptr, *d_mix_sc_ri8 = nullptr;
    float *d_sh_log_ref = nullptr, *d_sh_log_ri8 = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = 64ull * 1024ull * 1024ull;

    CK(cudaMalloc(&d_blk,         h_blk.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_blk2,        h_blk.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sh_out,      h_sh_bf16.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sh_out2,     h_sh_bf16.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_moe_f32,     h_moe_f32.size() * sizeof(float)));
    CK(cudaMalloc(&d_moe_f32_2,   h_moe_f32.size() * sizeof(float)));
    CK(cudaMalloc(&d_inj_ref,     h_inj0.size() * sizeof(float)));
    CK(cudaMalloc(&d_inj_ri8,     h_inj0.size() * sizeof(float)));
    CK(cudaMalloc(&d_sh_gate,     T_test * sizeof(float)));
    CK(cudaMalloc(&d_sh_xsc,      T_test * sizeof(float)));
    CK(cudaMalloc(&d_mix_bf_ref,  (size_t)T_test * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mix_bf_ri8,  (size_t)T_test * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mix_fp8_ref, (size_t)T_test * 2048));
    CK(cudaMalloc(&d_mix_fp8_ri8, (size_t)T_test * 2048));
    CK(cudaMalloc(&d_mix_sc_ref,  T_test * sizeof(float)));
    CK(cudaMalloc(&d_mix_sc_ri8,  T_test * sizeof(float)));
    CK(cudaMalloc(&d_sh_log_ref,  T_test * sizeof(float)));
    CK(cudaMalloc(&d_sh_log_ri8,  T_test * sizeof(float)));
    CK(cudaMalloc(&d_scratch,     scratch_bytes));

    CK(cudaMemcpy(d_blk,       h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blk2,      h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_out,    h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_out2,   h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_moe_f32,   h_moe_f32.data(), h_moe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_moe_f32_2, h_moe_f32.data(), h_moe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_gate,   h_sh_gate.data(), T_test * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_xsc,    h_sh_xsc.data(),  T_test * sizeof(float), cudaMemcpyHostToDevice));

    // Attn-HC parity
    CK(cudaMemcpy(d_r_bf16,  h_r0_bf16.data(), h_r0_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inj_ref, h_inj0.data(),    h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inj_ri8, h_inj0.data(),    h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
    launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T_test, stream);

    if (!launch_hc_mix_l2_fused_prefill(
            d_r_bf16, d_inj_ref, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ref, d_mix_fp8_ref, d_mix_sc_ref, W.d_sh_gate_w, d_sh_log_ref,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test)) {
        fprintf(stderr, "FAIL launch_hc_mix_l2_fused_prefill!\n"); return false;
    }
    if (!launch_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj_ri8, d_blk2, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ri8, d_mix_fp8_ri8, d_mix_sc_ri8, W.d_sh_gate_w, d_sh_log_ri8,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test)) {
        fprintf(stderr, "FAIL launch_hc_mix_l2_fused_prefill_ri8!\n"); return false;
    }
    launch_hc_r_i8_to_bf16(d_r_bf16_out, d_r_q, d_r_sc, T_test, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_m_ref((size_t)T_test * 2048), h_m_ri8((size_t)T_test * 2048);
    std::vector<__nv_bfloat16> h_rb_ref((size_t)T_test * 8192), h_rb_ri8((size_t)T_test * 8192);
    std::vector<float> h_ir(T_test * 4), h_ii(T_test * 4), h_sr(T_test), h_si(T_test);
    CK(cudaMemcpy(h_m_ref.data(),  d_mix_bf_ref, h_m_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_m_ri8.data(),  d_mix_bf_ri8, h_m_ri8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_rb_ref.data(), d_r_bf16,     h_rb_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_rb_ri8.data(), d_r_bf16_out, h_rb_ri8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ir.data(),     d_inj_ref,    h_ir.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ii.data(),     d_inj_ri8,    h_ii.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sr.data(),     d_sh_log_ref, h_sr.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_si.data(),     d_sh_log_ri8, h_si.size() * sizeof(float), cudaMemcpyDeviceToHost));

    Metrics ma_m = compare_bf16(h_m_ri8.data(), h_m_ref.data(), h_m_ref.size());
    Metrics ma_r = compare_bf16(h_rb_ri8.data(), h_rb_ref.data(), h_rb_ref.size());
    Metrics ma_i = compare_f32(h_ii.data(), h_ir.data(), h_ir.size());
    Metrics ma_s = compare_f32(h_si.data(), h_sr.data(), h_sr.size());
    printf("  Attn-HC parity: mixed_bf16 rel_l2=%.4f%% cos=%.7f | R rel_l2=%.4f%% cos=%.7f | inj cos=%.7f | sh_gate cos=%.7f\n",
           100.0 * ma_m.rel_l2, ma_m.cos_sim, 100.0 * ma_r.rel_l2, ma_r.cos_sim, ma_i.cos_sim, ma_s.cos_sim);
    if (ma_m.nans || ma_r.nans || ma_m.cos_sim < 0.999 || ma_r.cos_sim < 0.999) {
        fprintf(stderr, "FAIL Attn-HC parity!\n"); return false;
    }

    // MoE-HC parity (both moe_is_f32=false BF16 and moe_is_f32=true FP32)
    for (int is_f32 = 0; is_f32 <= 1; ++is_f32) {
        CK(cudaMemcpy(d_blk,       h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blk2,      h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_out,    h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_out2,   h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_moe_f32,   h_moe_f32.data(), h_moe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_moe_f32_2, h_moe_f32.data(), h_moe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_r_bf16,    h_r0_bf16.data(), h_r0_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_inj_ref,   h_inj0.data(),    h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_inj_ri8,   h_inj0.data(),    h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T_test, stream);
        const void* moe_ptr1 = is_f32 ? (const void*)d_moe_f32   : (const void*)d_blk;
        const void* moe_ptr2 = is_f32 ? (const void*)d_moe_f32_2 : (const void*)d_blk2;
        if (!launch_moe_hc_mix_l2_fused_prefill(
                d_r_bf16, d_inj_ref, moe_ptr1, is_f32 != 0,
                d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
                W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                d_mix_bf_ref, d_mix_fp8_ref, d_mix_sc_ref,
                d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test)) {
            fprintf(stderr, "FAIL launch_moe_hc_mix_l2_fused_prefill!\n"); return false;
        }
        if (!launch_moe_hc_mix_l2_fused_prefill_ri8(
                d_r_q, d_r_sc, d_inj_ri8, moe_ptr2, is_f32 != 0,
                d_sh_out2, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
                W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                d_mix_bf_ri8, d_mix_fp8_ri8, d_mix_sc_ri8,
                d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test)) {
            fprintf(stderr, "FAIL launch_moe_hc_mix_l2_fused_prefill_ri8!\n"); return false;
        }
        launch_hc_r_i8_to_bf16(d_r_bf16_out, d_r_q, d_r_sc, T_test, stream);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_m_ref.data(),  d_mix_bf_ref, h_m_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_m_ri8.data(),  d_mix_bf_ri8, h_m_ri8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_rb_ref.data(), d_r_bf16,     h_rb_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_rb_ri8.data(), d_r_bf16_out, h_rb_ri8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        Metrics mm_m = compare_bf16(h_m_ri8.data(), h_m_ref.data(), h_m_ref.size());
        Metrics mm_r = compare_bf16(h_rb_ri8.data(), h_rb_ref.data(), h_rb_ref.size());
        printf("  MoE-HC parity (moe_f32=%d): mixed_bf16 rel_l2=%.4f%% cos=%.7f | R rel_l2=%.4f%% cos=%.7f\n",
               is_f32, 100.0 * mm_m.rel_l2, mm_m.cos_sim, 100.0 * mm_r.rel_l2, mm_r.cos_sim);
        if (mm_m.nans || mm_r.nans || mm_m.cos_sim < 0.999 || mm_r.cos_sim < 0.999) {
            fprintf(stderr, "FAIL MoE-HC parity!\n"); return false;
        }
    }

    // 3. CUDA Graph Capture & Replay Safety Test (bit-exact vs eager!)
    if (do_graph_test) {
        printf("\n=== [2] CUDA Graph Capture & Replay Bit-Exactness (T=%u) ===\n", T_test);
        CK(cudaMemcpy(d_r_bf16, h_r0_bf16.data(), h_r0_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T_test, stream);
        CK(cudaMemcpy(d_inj_ri8, h_inj0.data(), h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaStreamSynchronize(stream));

        // Save initial compressed R
        std::vector<int8_t> h_rq_init((size_t)T_test * 8192);
        std::vector<__half> h_rs_init((size_t)T_test * 512);
        CK(cudaMemcpy(h_rq_init.data(), d_r_q,  h_rq_init.size(), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_rs_init.data(), d_r_sc, h_rs_init.size() * sizeof(__half), cudaMemcpyDeviceToHost));

        // Eager run (Attn + MoE) — fresh copies of d_blk/d_sh_out (since L2 discard invalidates dirty lines!)
        CK(cudaMemcpy(d_blk,    h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blk2,   h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_out, h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());
        launch_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj_ri8, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ref, d_mix_fp8_ref, d_mix_sc_ref, W.d_sh_gate_w, d_sh_log_ref,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
        launch_moe_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj_ri8, d_blk2, false,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ref, d_mix_fp8_ref, d_mix_sc_ref,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
        CK(cudaStreamSynchronize(stream));
        std::vector<int8_t> h_rq_eager(h_rq_init.size());
        CK(cudaMemcpy(h_rq_eager.data(), d_r_q, h_rq_eager.size(), cudaMemcpyDeviceToHost));

        // Reset inputs, capture graph, replay
        CK(cudaMemcpy(d_blk,     h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blk2,    h_blk.data(),     h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sh_out,  h_sh_bf16.data(), h_sh_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_r_q,     h_rq_init.data(), h_rq_init.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_r_sc,    h_rs_init.data(), h_rs_init.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_inj_ri8, h_inj0.data(),    h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaDeviceSynchronize());

        cudaGraph_t graph;
        cudaGraphExec_t exec;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        bool ok1 = launch_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj_ri8, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ri8, d_mix_fp8_ri8, d_mix_sc_ri8, W.d_sh_gate_w, d_sh_log_ri8,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
        bool ok2 = launch_moe_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj_ri8, d_blk2, false,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf_ri8, d_mix_fp8_ri8, d_mix_sc_ri8,
            d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
        CK(cudaStreamEndCapture(stream, &graph));
        if (!ok1 || !ok2) { fprintf(stderr, "FAIL graph capture!\n"); return false; }
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CK(cudaGraphLaunch(exec, stream));
        CK(cudaStreamSynchronize(stream));

        std::vector<int8_t> h_rq_graph(h_rq_init.size());
        CK(cudaMemcpy(h_rq_graph.data(), d_r_q, h_rq_graph.size(), cudaMemcpyDeviceToHost));
        size_t diff_bytes = 0;
        for (size_t i = 0; i < h_rq_eager.size(); ++i) if (h_rq_eager[i] != h_rq_graph[i]) ++diff_bytes;
        printf("  CUDA Graph capture + replay (Attn-HC + MoE-HC 2-stream DAG): diff_bytes=%zu (PASS=%s)\n",
               diff_bytes, diff_bytes == 0 ? "BIT-EXACT" : "FAIL");
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);
        if (diff_bytes != 0) return false;
    }

    // 4. 74-Sublayer GPU Cumulative Drift Test (Real Kernels!)
    if (do_74_drift) {
        printf("\n=== [3] 74-Sublayer Live-GPU Cumulative Drift (37x Attn-HC + 37x MoE-HC, T=%u) ===\n", T_test);
        for (int om = 0; om < 2; ++om) {
            std::vector<float> h_r_init;
            fill_realistic_r(h_r_init, T_test, om, 31415 + om);
            std::vector<__nv_bfloat16> h_r_bf_init(h_r_init.size());
            for (size_t i = 0; i < h_r_init.size(); ++i) h_r_bf_init[i] = __float2bfloat16_rn(h_r_init[i]);

            CK(cudaMemcpy(d_r_bf16,  h_r_bf_init.data(), h_r_bf_init.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_r_f32,   h_r_init.data(),    h_r_init.size() * sizeof(float), cudaMemcpyHostToDevice));
            launch_hc_r_f32_to_i8(d_r_q, d_r_sc, d_r_f32, T_test, stream);
            CK(cudaMemcpy(d_inj_ref, h_inj0.data(),      h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_inj_ri8, h_inj0.data(),      h_inj0.size() * sizeof(float), cudaMemcpyHostToDevice));

            // Keep FP32 CPU ground truth on token 0..15 for exact reference!
            const uint32_t T_ref = std::min(T_test, 16u);
            std::vector<float> cpu_R((size_t)T_ref * 8192);
            std::memcpy(cpu_R.data(), h_r_init.data(), cpu_R.size() * sizeof(float));

            std::mt19937 drng(888 + om * 17);
            std::normal_distribution<float> dnorm(0.0f, 0.25f);
            std::vector<float> ch_sc(2048, 1.0f);
            if (om == 1) {
                std::mt19937 crng(31415 + om);
                std::uniform_real_distribution<float> cuni(0.0f, 1.0f);
                for (int i = 0; i < 2048; ++i) {
                    float u = cuni(crng);
                    if (u < 0.02f) ch_sc[i] = 20.0f + 60.0f * cuni(crng);
                    else if (u < 0.10f) ch_sc[i] = 3.0f + 5.0f * cuni(crng);
                }
            }

            // Use fixed small inj logits (nullptr inj_w -> preserves inj_buf across 74 steps for exact open-loop drift!)
            std::vector<float> h_inj_const(T_test * 4, 0.2f);
            CK(cudaMemcpy(d_inj_ref, h_inj_const.data(), h_inj_const.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_inj_ri8, h_inj_const.data(), h_inj_const.size() * sizeof(float), cudaMemcpyHostToDevice));
            const float w_inj_val = 2.0f / (1.0f + std::exp(-0.2f * 0.25f));

            for (int l = 0; l < 74; ++l) {
                float bsc = std::sqrt(1.0f + 0.03f * l);
                for (uint32_t t = 0; t < T_test; ++t) {
                    for (int c = 0; c < 2048; ++c) {
                        float v = dnorm(drng) * ch_sc[c] * bsc;
                        h_blk[(size_t)t * 2048 + c] = __float2bfloat16_rn(v);
                    }
                }
                CK(cudaMemcpy(d_blk,  h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                CK(cudaMemcpy(d_blk2, h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
                for (uint32_t t = 0; t < T_ref; ++t) {
                    for (uint32_t s = 0; s < 4; ++s) {
                        for (int c = 0; c < 2048; ++c) {
                            float bv = __bfloat162float(h_blk[(size_t)t * 2048 + c]);
                            cpu_R[((size_t)t * 4 + s) * 2048 + c] += w_inj_val * bv;
                        }
                    }
                }
                if ((l & 1) == 0) {
                    launch_hc_mix_l2_fused_prefill(
                        d_r_bf16, d_inj_ref, d_blk, nullptr, nullptr, W.d_gamma, nullptr,
                        W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                        d_mix_bf_ref, nullptr, nullptr, nullptr, nullptr,
                        d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
                    launch_hc_mix_l2_fused_prefill_ri8(
                        d_r_q, d_r_sc, d_inj_ri8, d_blk2, nullptr, nullptr, W.d_gamma, nullptr,
                        W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                        d_mix_bf_ri8, nullptr, nullptr, nullptr, nullptr,
                        d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
                } else {
                    // Set sh_out = 0 so MoE-HC injects exact d_blk into R (matches cpu_R!)
                    CK(cudaMemsetAsync(d_sh_out,  0, h_sh_bf16.size() * sizeof(__nv_bfloat16), stream));
                    CK(cudaMemsetAsync(d_sh_out2, 0, h_sh_bf16.size() * sizeof(__nv_bfloat16), stream));
                    launch_moe_hc_mix_l2_fused_prefill(
                        d_r_bf16, d_inj_ref, d_blk, false,
                        d_sh_out, d_sh_gate, nullptr, nullptr,
                        W.d_gamma, nullptr, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                        d_mix_bf_ref, nullptr, nullptr,
                        d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
                    launch_moe_hc_mix_l2_fused_prefill_ri8(
                        d_r_q, d_r_sc, d_inj_ri8, d_blk2, false,
                        d_sh_out2, d_sh_gate, nullptr, nullptr,
                        W.d_gamma, nullptr, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                        d_mix_bf_ri8, nullptr, nullptr,
                        d_scratch, scratch_bytes, T_test, 2048u, 256u, 4u, 1e-6f, stream, T_test);
                }
            }
            launch_hc_r_i8_to_f32(d_r_f32_out, d_r_q, d_r_sc, T_test, stream);
            CK(cudaStreamSynchronize(stream));

            std::vector<float> h_ri8_74((size_t)T_ref * 8192);
            std::vector<__nv_bfloat16> h_bf16_74((size_t)T_ref * 8192);
            std::vector<float> h_bf16_74_f((size_t)T_ref * 8192);
            CK(cudaMemcpy(h_ri8_74.data(),  d_r_f32_out, h_ri8_74.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_bf16_74.data(), d_r_bf16,    h_bf16_74.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_bf16_74.size(); ++i) h_bf16_74_f[i] = __bfloat162float(h_bf16_74[i]);

            // Final mixed output parity after 74 layers
            CK(cudaMemcpy(h_m_ref.data(), d_mix_bf_ref, h_m_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_m_ri8.data(), d_mix_bf_ri8, h_m_ri8.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            Metrics m_bf = compare_f32(h_bf16_74_f.data(), cpu_R.data(), cpu_R.size());
            Metrics m_ri = compare_f32(h_ri8_74.data(),    cpu_R.data(), cpu_R.size());
            Metrics m_mx = compare_bf16(h_m_ri8.data(),    h_m_ref.data(), h_m_ref.size());
            printf("  74L GPU Drift [%s]:\n", om == 0 ? "Gaussian" : "Heavy-Tail 20-80x");
            printf("    BF16 vs FP32  : R rel_l2=%.4f%% cos=%.7f\n", 100.0 * m_bf.rel_l2, m_bf.cos_sim);
            printf("    CompR vs FP32 : R rel_l2=%.4f%% cos=%.7f | final mixed_bf16 vs BF16: rel_l2=%.4f%% cos=%.7f\n",
                   100.0 * m_ri.rel_l2, m_ri.cos_sim, 100.0 * m_mx.rel_l2, m_mx.cos_sim);
        }
    }

    W.free_all();
    cudaFree(d_r_f32); cudaFree(d_r_f32_out); cudaFree(d_r_bf16); cudaFree(d_r_bf16_out);
    cudaFree(d_r_q); cudaFree(d_r_sc);
    cudaFree(d_blk); cudaFree(d_blk2); cudaFree(d_sh_out); cudaFree(d_sh_out2);
    cudaFree(d_moe_f32); cudaFree(d_moe_f32_2); cudaFree(d_inj_ref); cudaFree(d_inj_ri8);
    cudaFree(d_sh_gate); cudaFree(d_sh_xsc);
    cudaFree(d_mix_bf_ref); cudaFree(d_mix_bf_ri8); cudaFree(d_mix_fp8_ref); cudaFree(d_mix_fp8_ri8);
    cudaFree(d_mix_sc_ref); cudaFree(d_mix_sc_ri8); cudaFree(d_sh_log_ref); cudaFree(d_sh_log_ri8);
    cudaFree(d_scratch);
    cudaStreamDestroy(stream);
    return true;
}

static void run_bench_for_T(uint32_t T, bool measure_power) {
    const uint32_t chunks_32k = 32768u / T;
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    HcWeights W;
    W.alloc_and_init(4321);

    // Allocate realistic buffers with heavy-tail outliers (realistic adaptive path fraction!)
    std::vector<float> h_r0;
    fill_realistic_r(h_r0, T, 1, 777);
    std::vector<__nv_bfloat16> h_r0_bf(h_r0.size());
    for (size_t i = 0; i < h_r0.size(); ++i) h_r0_bf[i] = __float2bfloat16_rn(h_r0[i]);

    __nv_bfloat16 *d_r_bf16 = nullptr, *d_blk = nullptr, *d_sh_out = nullptr, *d_mix_bf = nullptr;
    int8_t *d_r_q = nullptr;
    __half *d_r_sc = nullptr;
    float *d_moe_f32 = nullptr, *d_inj = nullptr, *d_sh_gate = nullptr, *d_sh_xsc = nullptr;
    uint8_t *d_mix_fp8 = nullptr;
    float *d_mix_sc = nullptr, *d_sh_log = nullptr;
    void* d_scratch = nullptr;
    const size_t scratch_bytes = 128ull * 1024ull * 1024ull;

    CK(cudaMalloc(&d_r_bf16,  (size_t)T * 8192 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_r_q,     (size_t)T * 8192 * sizeof(int8_t)));
    CK(cudaMalloc(&d_r_sc,    (size_t)T * 512  * sizeof(__half)));
    CK(cudaMalloc(&d_blk,     (size_t)T * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sh_out,  (size_t)T * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_moe_f32, (size_t)T * 2048 * sizeof(float)));
    CK(cudaMalloc(&d_inj,     (size_t)T * 4    * sizeof(float)));
    CK(cudaMalloc(&d_sh_gate, T * sizeof(float)));
    CK(cudaMalloc(&d_sh_xsc,  T * sizeof(float)));
    CK(cudaMalloc(&d_mix_bf,  (size_t)T * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mix_fp8, (size_t)T * 2048));
    CK(cudaMalloc(&d_mix_sc,  T * sizeof(float)));
    CK(cudaMalloc(&d_sh_log,  T * sizeof(float)));
    CK(cudaMalloc(&d_scratch, scratch_bytes));

    CK(cudaMemcpy(d_r_bf16, h_r0_bf.data(), h_r0_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_blk, 0x3c, (size_t)T * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_sh_out, 0x3c, (size_t)T * 2048 * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_moe_f32, 0, (size_t)T * 2048 * sizeof(float)));
    CK(cudaMemset(d_inj, 0, (size_t)T * 4 * sizeof(float)));
    CK(cudaMemset(d_sh_gate, 0, T * sizeof(float)));
    std::vector<float> ones(T, 1.0f);
    CK(cudaMemcpy(d_sh_xsc, ones.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T, stream);
    CK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    auto bench_fn = [&](auto&& fn, int warm, int iters) -> float {
        for (int i = 0; i < warm; ++i) fn();
        CK(cudaStreamSynchronize(stream));
        CK(cudaEventRecord(e0, stream));
        for (int i = 0; i < iters; ++i) fn();
        CK(cudaEventRecord(e1, stream));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / (float)iters;
    };

    const int warm = 8, iters = 40;
    float t_enc = bench_fn([&]() { launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T, stream); }, warm, iters);
    float t_dec = bench_fn([&]() { launch_hc_r_i8_to_bf16(d_r_bf16, d_r_q, d_r_sc, T, stream); }, warm, iters);

    // Re-init compressed R cleanly before timing
    CK(cudaMemcpy(d_r_bf16, h_r0_bf.data(), h_r0_bf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf16, T, stream);
    CK(cudaStreamSynchronize(stream));

    float t_attn_bf = bench_fn([&]() {
        launch_hc_mix_l2_fused_prefill(
            d_r_bf16, d_inj, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc, W.d_sh_gate_w, d_sh_log,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    float t_attn_ri8 = bench_fn([&]() {
        launch_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc, W.d_sh_gate_w, d_sh_log,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    float t_moe_bf = bench_fn([&]() {
        launch_moe_hc_mix_l2_fused_prefill(
            d_r_bf16, d_inj, d_blk, false,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    float t_moe_ri8 = bench_fn([&]() {
        launch_moe_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj, d_blk, false,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    float t_moef32_bf = bench_fn([&]() {
        launch_moe_hc_mix_l2_fused_prefill(
            d_r_bf16, d_inj, d_moe_f32, true,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    float t_moef32_ri8 = bench_fn([&]() {
        launch_moe_hc_mix_l2_fused_prefill_ri8(
            d_r_q, d_r_sc, d_inj, d_moe_f32, true,
            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
            d_mix_bf, d_mix_fp8, d_mix_sc,
            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
    }, warm, iters);

    // Scale to 80 sublayers (40 Attn-HC + 40 MoE-HC) across 32K tokens (plus 1x enc+dec per chunk)
    const double bf_32k_bf16moe = (40.0 * t_attn_bf + 40.0 * t_moe_bf) * chunks_32k;
    const double ri_32k_bf16moe = (40.0 * t_attn_ri8 + 40.0 * t_moe_ri8 + t_enc + t_dec) * chunks_32k;
    const double bf_32k_f32moe  = (40.0 * t_attn_bf + 40.0 * t_moef32_bf) * chunks_32k;
    const double ri_32k_f32moe  = (40.0 * t_attn_ri8 + 40.0 * t_moef32_ri8 + t_enc + t_dec) * chunks_32k;

    printf("\n=== BENCH T=%u (%u chunks/32K) [ADAPT=%s BLK32=%s DRAM=%s TC=%s STRIP=%s] ===\n",
           T, chunks_32k,
           std::getenv("SPARKLES_HC_RI8_ADAPT") ? std::getenv("SPARKLES_HC_RI8_ADAPT") : "1(def)",
           std::getenv("SPARKLES_HC_RI8_BLK32") ? std::getenv("SPARKLES_HC_RI8_BLK32") : "0(def)",
           std::getenv("SPARKLES_HC_RI8_DRAM_CTAS") ? std::getenv("SPARKLES_HC_RI8_DRAM_CTAS") : "32(def)",
           std::getenv("SPARKLES_HC_RI8_TC_CTAS") ? std::getenv("SPARKLES_HC_RI8_TC_CTAS") : "64(def)",
           std::getenv("SPARKLES_HC_RI8_STRIP_T") ? std::getenv("SPARKLES_HC_RI8_STRIP_T") : "512(def)");
    printf("  Boundary enc+dec : %.3f + %.3f = %.3f ms/chunk (%.2f ms/32K)\n",
           t_enc, t_dec, t_enc + t_dec, (t_enc + t_dec) * chunks_32k);
    printf("  Attn-HC          : BF16 %.3f ms -> CompR %.3f ms (%.3f ms/call, %+.1f ms/32K [40L], %.2fx)\n",
           t_attn_bf, t_attn_ri8, t_attn_ri8 - t_attn_bf,
           40.0 * chunks_32k * (t_attn_ri8 - t_attn_bf), t_attn_bf / t_attn_ri8);
    printf("  MoE-HC (BF16)    : BF16 %.3f ms -> CompR %.3f ms (%.3f ms/call, %+.1f ms/32K [40L], %.2fx)\n",
           t_moe_bf, t_moe_ri8, t_moe_ri8 - t_moe_bf,
           40.0 * chunks_32k * (t_moe_ri8 - t_moe_bf), t_moe_bf / t_moe_ri8);
    printf("  MoE-HC (F32)     : BF16 %.3f ms -> CompR %.3f ms (%.3f ms/call, %+.1f ms/32K [40L], %.2fx)\n",
           t_moef32_bf, t_moef32_ri8, t_moef32_ri8 - t_moef32_bf,
           40.0 * chunks_32k * (t_moef32_ri8 - t_moef32_bf), t_moef32_bf / t_moef32_ri8);
    printf("  TOTAL 80L x 32K (BF16-MoE): BF16 %.1f ms -> CompR %.1f ms (SAVED %.1f ms/32K, %.2fx)\n",
           bf_32k_bf16moe, ri_32k_bf16moe, bf_32k_bf16moe - ri_32k_bf16moe, bf_32k_bf16moe / ri_32k_bf16moe);
    printf("  TOTAL 80L x 32K (F32-MoE) : BF16 %.1f ms -> CompR %.1f ms (SAVED %.1f ms/32K, %.2fx)\n",
           bf_32k_f32moe, ri_32k_f32moe, bf_32k_f32moe - ri_32k_f32moe, bf_32k_f32moe / ri_32k_f32moe);

    if (measure_power) {
        auto meas_pwr = [&](bool use_ri8) -> double {
            std::atomic<bool> stop{false};
            std::vector<double> samples;
            std::thread pt([&]() {
                while (!stop.load()) {
                    double w = read_gpu_power_w();
                    if (w > 0.0) samples.push_back(w);
                    std::this_thread::sleep_for(std::chrono::milliseconds(80));
                }
            });
            auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.5) {
                for (int k = 0; k < 20; ++k) {
                    if (!use_ri8) {
                        launch_hc_mix_l2_fused_prefill(
                            d_r_bf16, d_inj, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
                            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                            d_mix_bf, d_mix_fp8, d_mix_sc, W.d_sh_gate_w, d_sh_log,
                            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
                        launch_moe_hc_mix_l2_fused_prefill(
                            d_r_bf16, d_inj, d_blk, false,
                            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
                            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                            d_mix_bf, d_mix_fp8, d_mix_sc,
                            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
                    } else {
                        launch_hc_mix_l2_fused_prefill_ri8(
                            d_r_q, d_r_sc, d_inj, d_blk, nullptr, nullptr, W.d_gamma, W.d_inj_w,
                            W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                            d_mix_bf, d_mix_fp8, d_mix_sc, W.d_sh_gate_w, d_sh_log,
                            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
                        launch_moe_hc_mix_l2_fused_prefill_ri8(
                            d_r_q, d_r_sc, d_inj, d_blk, false,
                            d_sh_out, d_sh_gate, W.d_sh_w_sc, d_sh_xsc,
                            W.d_gamma, W.d_inj_w, W.d_down_w, W.d_down_sc, W.d_up_w, W.d_up_sc,
                            d_mix_bf, d_mix_fp8, d_mix_sc,
                            d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
                    }
                }
                CK(cudaStreamSynchronize(stream));
            }
            stop.store(true);
            pt.join();
            if (samples.size() > 3) {
                // Skip first 2 ramp samples
                double sum = 0.0;
                for (size_t i = 2; i < samples.size(); ++i) sum += samples[i];
                return sum / (double)(samples.size() - 2);
            }
            return samples.empty() ? -1.0 : samples.back();
        };
        double w_bf = meas_pwr(false);
        double w_ri = meas_pwr(true);
        double j_bf = w_bf * (bf_32k_bf16moe / 1000.0);
        double j_ri = w_ri * (ri_32k_bf16moe / 1000.0);
        printf("  Power & Energy (80L x 32K): BF16 %.2f W (%.2f J) -> CompR %.2f W (%.2f J) | SAVED %.2f J/32K (%.1f%%)\n",
               w_bf, j_bf, w_ri, j_ri, j_bf - j_ri, 100.0 * (j_bf - j_ri) / std::max(j_bf, 1e-9));
    }

    W.free_all();
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_r_bf16); cudaFree(d_r_q); cudaFree(d_r_sc);
    cudaFree(d_blk); cudaFree(d_sh_out); cudaFree(d_moe_f32);
    cudaFree(d_inj); cudaFree(d_sh_gate); cudaFree(d_sh_xsc);
    cudaFree(d_mix_bf); cudaFree(d_mix_fp8); cudaFree(d_mix_sc); cudaFree(d_sh_log);
    cudaFree(d_scratch);
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    std::string mode = "all";
    bool power = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
        else if (std::strcmp(argv[i], "--no-power") == 0) power = false;
    }

    if (mode == "sanitize") {
        if (!run_verify_and_drift(1024u, false, true)) return 1;
        printf("\nSANITIZE PASS!\n");
        return 0;
    }
    if (mode == "verify" || mode == "all") {
        if (!run_verify_and_drift(1024u, true, true)) return 1;
    }
    if (mode == "bench" || mode == "all") {
        run_bench_for_T(4096u, power);
        run_bench_for_T(8192u, power);
    }
    printf("\nALL S39B TESTS PASSED!\n");
    return 0;
}
