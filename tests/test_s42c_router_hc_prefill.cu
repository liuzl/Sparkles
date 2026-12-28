/*
 * Sprint 42C: Zero-NLL Router TC + Shared SwiGLU + HC (BF16-R Partition & HC-Up TMA)
 *             Verification, Diagnostic & E2E Benchmark Suite
 *
 * Modes:
 *   --mode=verify   : Strict numerical parity (100% exact Top-8 / rel_l2 < 1e-6) + tail + Graph
 *   --mode=sanitize : Compact (< 1.5 GiB) parity + graph capture for compute-sanitizer
 *   --mode=router   : Cold-DRAM Router TC benchmark (T=8192, NE=256, NS=8, E=2048, x160 = 32K)
 *   --mode=swiglu   : Cold-DRAM & concurrent-with-router Shared Gate+Up+SwiGLU+Quant benchmark
 *   --mode=hc_diag  : Solo HC-Up+Post & full BF16-R + INT8-R HC sweep (reads production env vars!)
 *   --mode=hc_e2e   : Full 80L x 32K (14 BF16-R + 66 INT8-R) HC E2E ms + NVML W/J
 */
#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "models/qwen4/kernels_fp8_prefill_tc.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"

namespace qwen4 {
void launch_hc_r_bf16_to_i8(
    int8_t* R_q, __half* R_sc, const __nv_bfloat16* R_bf16, uint32_t T, cudaStream_t stream);
void launch_hc_r_i8_to_bf16(
    __nv_bfloat16* R_bf16, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream);

bool launch_hc_up_post_prefill_fp8_tc_gs(
    const uint8_t* lo_fp8, const float* lo_sc,
    const uint8_t* up_w_data, const float* up_w_scales,
    const uint8_t* xn_fp8, const float* xn_scales,
    __nv_bfloat16* dst_bf16, uint8_t* dst_fp8, float* dst_fp8_sc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    __nv_bfloat16* tmp_bf16,
    uint32_t T, uint32_t Tp, uint32_t E, uint32_t rank, uint32_t hc,
    cudaStream_t stream, uint32_t max_up_ctas, uint32_t max_post_ctas,
    bool discard_xn_l2, bool evict_bf16_on_post);

bool launch_hc_mix_l2_fused_prefill_ri8(
    int8_t* R_q, __half* R_sc, float* d_inj,
    const __nv_bfloat16* blk_bf16, const float* blk_w_scales, const float* blk_x_scales,
    const float* hc_norm_gamma, const __nv_bfloat16* hc_inject_w,
    const uint8_t* hc_down_w, const float* hc_down_w_scales,
    const uint8_t* hc_up_w, const float* hc_up_w_scales,
    __nv_bfloat16* dst_mixed_bf16, uint8_t* dst_mixed_fp8, float* dst_mixed_fp8_sc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    void* d_scratch, size_t scratch_bytes,
    uint32_t T, uint32_t E, uint32_t rank, uint32_t hc, float eps,
    cudaStream_t stream, uint32_t Tp = 0u);
} // namespace qwen4

using namespace qwen4;

#define CK(expr)                                                                                   \
    do {                                                                                           \
        cudaError_t _e = (expr);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(_e), __FILE__,     \
                         __LINE__);                                                                \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

struct NvmlMeter {
    void* lib = nullptr;
    void* dev = nullptr;
    int (*fn_pwr)(void*, unsigned int*) = nullptr;
    NvmlMeter() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) return;
        auto fn_init = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        auto fn_get  = reinterpret_cast<int (*)(unsigned int, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        fn_pwr       = reinterpret_cast<int (*)(void*, unsigned int*)>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
        if (!fn_init || !fn_get || !fn_pwr || fn_init() != 0 || fn_get(0, &dev) != 0) {
            dev = nullptr;
            fn_pwr = nullptr;
        }
    }
    double watts() const {
        if (!dev || !fn_pwr) return -1.0;
        unsigned int mw = 0;
        if (fn_pwr(dev, &mw) != 0) return -1.0;
        return static_cast<double>(mw) * 1e-3;
    }
};

struct Parity {
    double max_abs    = 0.0;
    double rel_l2     = 0.0;
    size_t nans       = 0;
    size_t exact_diff = 0;
};

static Parity cmp_f32(const float* a, const float* b, size_t n) {
    Parity p{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) { ++p.nans; continue; }
        double d = (double)a[i] - (double)b[i];
        p.max_abs = std::max(p.max_abs, std::fabs(d));
        num += d * d;
        den += (double)b[i] * (double)b[i];
        if (a[i] != b[i]) ++p.exact_diff;
    }
    p.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return p;
}

static Parity cmp_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, size_t n) {
    Parity p{};
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float fa = __bfloat162float(a[i]);
        float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) { ++p.nans; continue; }
        double d = (double)fa - (double)fb;
        p.max_abs = std::max(p.max_abs, std::fabs(d));
        num += d * d;
        den += (double)fb * (double)fb;
        uint16_t ua, ub;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++p.exact_diff;
    }
    p.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return p;
}

static Parity cmp_fp8(const uint8_t* a, const float* sa, const uint8_t* b, const float* sb, uint32_t T, uint32_t C) {
    Parity p{};
    double num = 0.0, den = 0.0;
    for (uint32_t t = 0; t < T; ++t) {
        float fac_a = sa[t], fac_b = sb[t];
        for (uint32_t c = 0; c < C; ++c) {
            __nv_fp8_e4m3 ea, eb;
            ea.__x = a[(size_t)t * C + c];
            eb.__x = b[(size_t)t * C + c];
            float fa = (float)ea * fac_a;
            float fb = (float)eb * fac_b;
            if (!std::isfinite(fa) || !std::isfinite(fb)) { ++p.nans; continue; }
            double d = (double)fa - (double)fb;
            p.max_abs = std::max(p.max_abs, std::fabs(d));
            num += d * d;
            den += (double)fb * (double)fb;
            if (a[(size_t)t * C + c] != b[(size_t)t * C + c]) ++p.exact_diff;
        }
    }
    p.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return p;
}

static __global__ void k_stream_read_32m(const uint4* __restrict__ src, uint32_t* __restrict__ sink, size_t n_u4) {
    uint32_t acc = 0u;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = __ldg(src + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

static void fill_fp8_host(std::vector<uint8_t>& v, uint32_t seed, float std_dev) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, std_dev);
    for (auto& x : v) { __nv_fp8_e4m3 f(nd(rng)); x = f.__x; }
}

static void fill_bf16_host(std::vector<__nv_bfloat16>& v, uint32_t seed, float std_dev) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, std_dev);
    for (auto& x : v) x = __float2bfloat16_rn(nd(rng));
}

static void fill_f32_host(std::vector<float>& v, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> ud(lo, hi);
    for (auto& x : v) x = ud(rng);
}

static void warmup_gpu_clocks(cudaStream_t stream, uint32_t ms_target = 600u) {
    /* Ramp GB10 boost clock & stabilize NVML moving-average power meter before timing! */
    const size_t n_u4 = (32ull << 20) / sizeof(uint4);
    uint4* d_buf = nullptr;
    uint32_t* d_sink = nullptr;
    CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CK(cudaMemsetAsync(d_buf, 0x55, n_u4 * sizeof(uint4), stream));
    auto t0 = std::chrono::steady_clock::now();
    while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count() < ms_target) {
        k_stream_read_32m<<<192, 256, 0, stream>>>(d_buf, d_sink, n_u4);
    }
    CK(cudaStreamSynchronize(stream));
    cudaFree(d_buf);
    cudaFree(d_sink);
}

template <typename Fn>
static void bench_power(const char* label, Fn&& fn, cudaStream_t stream, int warm, int iters,
                        double scale_to_32k_calls, bool do_power) {
    for (int i = 0; i < warm; ++i) fn(i);
    CK(cudaStreamSynchronize(stream));

    NvmlMeter meter;
    std::atomic<bool> stop{false};
    double w_sum = 0.0;
    int w_cnt = 0;
    std::thread pth;
    if (do_power && meter.dev) {
        /* Let NVML moving average settle during a short active pre-window (~250 ms) */
        auto tw0 = std::chrono::steady_clock::now();
        int wi = 0;
        while (std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - tw0).count() < 250) {
            fn(wi++);
        }
        CK(cudaStreamSynchronize(stream));
        pth = std::thread([&]() {
            while (!stop.load(std::memory_order_relaxed)) {
                double w = meter.watts();
                if (w > 0.0) { w_sum += w; ++w_cnt; }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn(i);
    CK(cudaEventRecord(e1, stream));
    CK(cudaEventSynchronize(e1));
    stop.store(true, std::memory_order_relaxed);
    if (pth.joinable()) pth.join();

    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    const double per_call_us = ((double)ms * 1000.0) / (double)iters;
    const double ms_32k = (per_call_us * scale_to_32k_calls) * 1e-3;
    const double avg_w = (w_cnt > 0) ? (w_sum / (double)w_cnt) : -1.0;
    const double j_32k = (avg_w > 0.0) ? (avg_w * ms_32k * 1e-3) : -1.0;
    std::printf("%-46s | %7.2f us | %6.2f ms/32K | %5.1f W | %6.3f J/32K\n",
                label, per_call_us, ms_32k, avg_w, j_32k);
}

/* ============================================================================
 * 0. Strict Verification & Sanitizer Suite (Router + Shared SwiGLU + HC-Up + Graph)
 * ============================================================================ */
static bool run_verify(bool sanitize_mode) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    bool ok = true;

    /* A. Router TC Parity across edge shapes & all 5 TMA modes */
    std::printf("\n=== VERIFY 1: ROUTER TMA TC vs BASELINE ===\n");
    const uint32_t r_Ts[] = {1u, 63u, 64u, 300u, 1024u};
    const int n_rTs = sanitize_mode ? 3 : 5;
    const uint32_t NE = 256u, E = 2048u;
    const uint32_t max_rT = r_Ts[n_rTs - 1];
    std::vector<__nv_bfloat16> h_rx((size_t)max_rT * E), h_rw((size_t)NE * E);
    fill_bf16_host(h_rx, 4201u, 1.0f);
    fill_bf16_host(h_rw, 4202u, 0.25f);
    __nv_bfloat16 *d_rx = nullptr, *d_rw = nullptr;
    int32_t *d_sel_ref = nullptr, *d_sel_got = nullptr;
    float *d_wt_ref = nullptr, *d_wt_got = nullptr;
    CK(cudaMalloc(&d_rx, (size_t)max_rT * E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_rw, (size_t)NE * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_rx, h_rx.data(), (size_t)max_rT * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_rw, h_rw.data(), (size_t)NE * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sel_ref, (size_t)max_rT * 16u * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel_got, (size_t)max_rT * 16u * sizeof(int32_t)));
    CK(cudaMalloc(&d_wt_ref,  (size_t)max_rT * 16u * sizeof(float)));
    CK(cudaMalloc(&d_wt_got,  (size_t)max_rT * 16u * sizeof(float)));

    for (int ci = 0; ci < n_rTs; ++ci) {
        const uint32_t T = r_Ts[ci];
        const uint32_t NS = (ci == 1) ? 10u : 8u;
        const int norm_m = (ci == 1) ? 1 : 0;
        if (!launch_moe_router_bf16_topk_prefill_tc(d_sel_ref, d_wt_ref, d_rw, d_rx, T, NE, NS, E, norm_m, stream)) {
            std::fprintf(stderr, "Router baseline launch failed\n"); return false;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<int32_t> h_sref((size_t)T * NS), h_sgot((size_t)T * NS);
        std::vector<float> h_wref((size_t)T * NS), h_wgot((size_t)T * NS);
        CK(cudaMemcpy(h_sref.data(), d_sel_ref, (size_t)T * NS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_wref.data(), d_wt_ref,  (size_t)T * NS * sizeof(float),   cudaMemcpyDeviceToHost));

        for (uint32_t mode = 1u; mode <= 12u; ++mode) {
            CK(cudaMemsetAsync(d_sel_got, 0xff, (size_t)T * NS * sizeof(int32_t), stream));
            CK(cudaMemsetAsync(d_wt_got,  0,    (size_t)T * NS * sizeof(float),   stream));
            if (!launch_moe_router_bf16_topk_prefill_tma_tc(d_sel_got, d_wt_got, d_rw, d_rx, T, NE, NS, E, norm_m, stream, mode)) {
                std::fprintf(stderr, "Router TMA mode=%u launch failed\n", mode); return false;
            }
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_sgot.data(), d_sel_got, (size_t)T * NS * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_wgot.data(), d_wt_got,  (size_t)T * NS * sizeof(float),   cudaMemcpyDeviceToHost));
            size_t idx_diff = 0;
            for (size_t i = 0; i < (size_t)T * NS; ++i) {
                if (h_sgot[i] != h_sref[i]) ++idx_diff;
            }
            Parity wp = cmp_f32(h_wgot.data(), h_wref.data(), (size_t)T * NS);
            const bool pass = (idx_diff == 0 && wp.nans == 0 && wp.rel_l2 < 1e-6);
            if (!pass) ok = false;
            if (ci == n_rTs - 1 || !pass) {
                std::printf("  Router T=%4u NS=%2u mode=%u: idx_diff=%zu/%zu wt_rel_l2=%.3e max_abs=%.3e [%s]\n",
                            T, NS, mode, idx_diff, (size_t)T * NS, wp.rel_l2, wp.max_abs, pass ? "PASS" : "FAIL");
            }
        }
    }
    cudaFree(d_rx); cudaFree(d_rw); cudaFree(d_sel_ref); cudaFree(d_sel_got); cudaFree(d_wt_ref); cudaFree(d_wt_got);

    /* B. Shared SwiGLU Parity across tail & full shapes for modes 5, 6, 7, 8 vs mode 3 */
    std::printf("\n=== VERIFY 2: SHARED GATE+UP+SWIGLU+QUANT MODES 5..8 vs MODE 3 ===\n");
    const uint32_t s_Ms[]  = {300u, 1024u};
    const uint32_t s_Tps[] = {320u, 1024u};
    const uint32_t s_N = 512u, s_K = 2048u;
    const int n_s = sanitize_mode ? 1 : 2;
    const uint32_t max_sTp = s_Tps[n_s - 1];
    std::vector<uint8_t> h_sx((size_t)max_sTp * s_K), h_swg((size_t)s_N * s_K), h_swu((size_t)s_N * s_K);
    std::vector<float> h_sxsc(max_sTp), h_sgsc(s_N), h_susc(s_N);
    fill_fp8_host(h_sx, 4211u, 1.0f); fill_fp8_host(h_swg, 4212u, 0.25f); fill_fp8_host(h_swu, 4213u, 0.25f);
    fill_f32_host(h_sxsc, 4214u, 0.5f, 1.5f); fill_f32_host(h_sgsc, 4215u, 0.05f, 0.2f); fill_f32_host(h_susc, 4216u, 0.05f, 0.2f);

    uint8_t *d_sx = nullptr, *d_swg = nullptr, *d_swu = nullptr, *d_so_ref = nullptr, *d_so_got = nullptr;
    float *d_sxsc = nullptr, *d_sgsc = nullptr, *d_susc = nullptr, *d_sosc_ref = nullptr, *d_sosc_got = nullptr;
    CK(cudaMalloc(&d_sx, (size_t)max_sTp * s_K)); CK(cudaMemcpy(d_sx, h_sx.data(), (size_t)max_sTp * s_K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_swg, (size_t)s_N * s_K));    CK(cudaMemcpy(d_swg, h_swg.data(), (size_t)s_N * s_K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_swu, (size_t)s_N * s_K));    CK(cudaMemcpy(d_swu, h_swu.data(), (size_t)s_N * s_K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sxsc, max_sTp * sizeof(float))); CK(cudaMemcpy(d_sxsc, h_sxsc.data(), max_sTp * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sgsc, s_N * sizeof(float)));     CK(cudaMemcpy(d_sgsc, h_sgsc.data(), s_N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_susc, s_N * sizeof(float)));     CK(cudaMemcpy(d_susc, h_susc.data(), s_N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_so_ref, (size_t)max_sTp * s_N)); CK(cudaMalloc(&d_so_got, (size_t)max_sTp * s_N));
    CK(cudaMalloc(&d_sosc_ref, max_sTp * sizeof(float))); CK(cudaMalloc(&d_sosc_got, max_sTp * sizeof(float)));

    for (int ci = 0; ci < n_s; ++ci) {
        const uint32_t M = s_Ms[ci], Tp = s_Tps[ci];
        if (!launch_fp8_shared_gate_up_swiglu_quant_tc(d_so_ref, d_sosc_ref, d_sx, d_sxsc, d_swg, d_sgsc, d_swu, d_susc, M, Tp, s_N, s_K, stream, 3u)) return false;
        CK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> h_oref((size_t)Tp * s_N), h_ogot((size_t)Tp * s_N);
        std::vector<float> h_scref(Tp), h_scgot(Tp);
        CK(cudaMemcpy(h_oref.data(), d_so_ref, (size_t)Tp * s_N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_scref.data(), d_sosc_ref, Tp * sizeof(float), cudaMemcpyDeviceToHost));
        std::vector<uint8_t> h_om5((size_t)Tp * s_N);
        std::vector<float> h_scm5(Tp);
        if (!launch_fp8_shared_gate_up_swiglu_quant_tc(d_so_got, d_sosc_got, d_sx, d_sxsc, d_swg, d_sgsc, d_swu, d_susc, M, Tp, s_N, s_K, stream, 5u)) return false;
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_om5.data(), d_so_got, (size_t)Tp * s_N, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_scm5.data(), d_sosc_got, Tp * sizeof(float), cudaMemcpyDeviceToHost));
        for (uint32_t m : {6u, 7u, 8u}) {
            CK(cudaMemsetAsync(d_so_got, 0xaa, (size_t)Tp * s_N, stream));
            CK(cudaMemsetAsync(d_sosc_got, 0, Tp * sizeof(float), stream));
            if (!launch_fp8_shared_gate_up_swiglu_quant_tc(d_so_got, d_sosc_got, d_sx, d_sxsc, d_swg, d_sgsc, d_swu, d_susc, M, Tp, s_N, s_K, stream, m)) return false;
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_ogot.data(), d_so_got, (size_t)Tp * s_N, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_scgot.data(), d_sosc_got, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            const bool cmp_m5 = (m == 7u);
            Parity p = cmp_fp8(h_ogot.data(), h_scgot.data(),
                               cmp_m5 ? h_om5.data() : h_oref.data(),
                               cmp_m5 ? h_scm5.data() : h_scref.data(), Tp, s_N);
            const bool pass = (p.nans == 0 && p.exact_diff == 0 && p.rel_l2 == 0.0);
            if (!pass) ok = false;
            std::printf("  SwiGLU M=%4u Tp=%4u mode=%u vs mode=%u: rel_l2=%.3e exact_diff=%zu [%s]\n",
                        M, Tp, m, cmp_m5 ? 5u : 3u, p.rel_l2, p.exact_diff, pass ? "PASS" : "FAIL");
        }
    }
    cudaFree(d_sx); cudaFree(d_swg); cudaFree(d_swu); cudaFree(d_sxsc); cudaFree(d_sgsc); cudaFree(d_susc);
    cudaFree(d_so_ref); cudaFree(d_so_got); cudaFree(d_sosc_ref); cudaFree(d_sosc_got);

    /* C. HC-Up TMA (up_mode=5 & up_mode=8 [UP=9]) vs baseline v4b + CUDA Graph capture */
    std::printf("\n=== VERIFY 3: HC-UP TMA (up_mode=5, 8) vs V4B + CUDA GRAPH ===\n");
    const uint32_t h_Ts[]  = {300u, 512u};
    const uint32_t h_Tps[] = {320u, 512u};
    const uint32_t h_E = 2048u, h_rank = 256u, h_hc = 4u;
    const uint32_t max_hTp = 512u;
    std::vector<uint8_t> h_lo((size_t)max_hTp * h_rank), h_uw(8192u * h_rank), h_xn((size_t)max_hTp * 8192u);
    std::vector<float> h_losc(max_hTp), h_usc(8192u), h_xnsc(max_hTp);
    std::vector<__nv_bfloat16> h_shw(h_E);
    fill_fp8_host(h_lo, 4231u, 1.0f); fill_fp8_host(h_uw, 4232u, 0.25f); fill_fp8_host(h_xn, 4233u, 1.0f);
    fill_f32_host(h_losc, 4234u, 0.5f, 1.5f); fill_f32_host(h_usc, 4235u, 0.05f, 0.2f); fill_f32_host(h_xnsc, 4236u, 0.5f, 1.5f);
    fill_bf16_host(h_shw, 4237u, 0.1f);

    uint8_t *d_lo = nullptr, *d_uw = nullptr, *d_xn = nullptr, *d_fp8_ref = nullptr, *d_fp8_got = nullptr;
    float *d_losc = nullptr, *d_usc = nullptr, *d_xnsc = nullptr, *d_fsc_ref = nullptr, *d_fsc_got = nullptr;
    float *d_sh_ref = nullptr, *d_sh_got = nullptr;
    __nv_bfloat16 *d_shw = nullptr, *d_bf_ref = nullptr, *d_bf_got = nullptr, *d_tmp = nullptr;
    CK(cudaMalloc(&d_lo, (size_t)max_hTp * h_rank)); CK(cudaMemcpy(d_lo, h_lo.data(), (size_t)max_hTp * h_rank, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_uw, 8192u * h_rank));           CK(cudaMemcpy(d_uw, h_uw.data(), 8192u * h_rank, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xn, (size_t)max_hTp * 8192u));  CK(cudaMemcpy(d_xn, h_xn.data(), (size_t)max_hTp * 8192u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_losc, max_hTp * sizeof(float))); CK(cudaMemcpy(d_losc, h_losc.data(), max_hTp * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_usc, 8192u * sizeof(float)));    CK(cudaMemcpy(d_usc, h_usc.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_xnsc, max_hTp * sizeof(float))); CK(cudaMemcpy(d_xnsc, h_xnsc.data(), max_hTp * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shw, h_E * sizeof(__nv_bfloat16))); CK(cudaMemcpy(d_shw, h_shw.data(), h_E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_bf_ref, (size_t)max_hTp * h_E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_bf_got, (size_t)max_hTp * h_E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_tmp,    (size_t)max_hTp * h_E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_fp8_ref, (size_t)max_hTp * h_E)); CK(cudaMalloc(&d_fp8_got, (size_t)max_hTp * h_E));
    CK(cudaMalloc(&d_fsc_ref, max_hTp * sizeof(float))); CK(cudaMalloc(&d_fsc_got, max_hTp * sizeof(float)));
    CK(cudaMalloc(&d_sh_ref,  max_hTp * sizeof(float))); CK(cudaMalloc(&d_sh_got,  max_hTp * sizeof(float)));

    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t T = h_Ts[ci], Tp = h_Tps[ci];
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                d_lo, d_losc, d_uw, d_usc, d_xn, d_xnsc,
                d_bf_ref, d_fp8_ref, d_fsc_ref, d_shw, d_sh_ref, d_tmp,
                T, Tp, h_E, h_rank, h_hc, stream, 96u, 192u, false, true)) return false;
        CK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_bref((size_t)T * h_E), h_bgot((size_t)T * h_E);
        CK(cudaMemcpy(h_bref.data(), d_bf_ref, (size_t)T * h_E * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (uint32_t um : {5u, 8u}) {
            CK(cudaMemsetAsync(d_bf_got, 0, (size_t)T * h_E * sizeof(__nv_bfloat16), stream));
            if (!launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_losc, d_uw, d_usc, d_xn, d_xnsc,
                    d_bf_got, d_fp8_got, d_fsc_got, d_shw, d_sh_got, d_tmp,
                    T, Tp, h_E, h_rank, h_hc, stream, 96u, um, false, true)) return false;
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_bgot.data(), d_bf_got, (size_t)T * h_E * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            Parity bp = cmp_bf16(h_bgot.data(), h_bref.data(), (size_t)T * h_E);
            const bool pass = (bp.nans == 0 && bp.exact_diff == 0 && bp.rel_l2 == 0.0);
            if (!pass) ok = false;
            std::printf("  HC-Up T=%3u Tp=%3u up_mode=%u vs v4b: exact_diff=%zu rel_l2=%.3e [%s]\n",
                        T, Tp, um, bp.exact_diff, bp.rel_l2, pass ? "PASS" : "FAIL");
        }
    }

    /* CUDA Graph capture & replay test for all 3 new paths */
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    bool gok = launch_fp8_hc_up_tma_post_fused_gs(
                   d_lo, d_losc, d_uw, d_usc, d_xn, d_xnsc,
                   d_bf_got, d_fp8_got, d_fsc_got, d_shw, d_sh_got, d_tmp,
                   512u, 512u, h_E, h_rank, h_hc, stream, 96u, 5u, false, true) &&
               launch_fp8_hc_up_tma_post_fused_gs(
                   d_lo, d_losc, d_uw, d_usc, d_xn, d_xnsc,
                   d_bf_got, d_fp8_got, d_fsc_got, d_shw, d_sh_got, d_tmp,
                   512u, 512u, h_E, h_rank, h_hc, stream, 96u, 8u, false, true);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    cudaGraphExecDestroy(exec);
    cudaGraphDestroy(graph);
    if (!gok) ok = false;
    std::printf("  CUDA Graph capture/replay: [%s]\n", gok ? "PASS" : "FAIL");

    cudaFree(d_lo); cudaFree(d_uw); cudaFree(d_xn); cudaFree(d_losc); cudaFree(d_usc); cudaFree(d_xnsc);
    cudaFree(d_shw); cudaFree(d_bf_ref); cudaFree(d_bf_got); cudaFree(d_tmp);
    cudaFree(d_fp8_ref); cudaFree(d_fp8_got); cudaFree(d_fsc_ref); cudaFree(d_fsc_got);
    cudaFree(d_sh_ref); cudaFree(d_sh_got);
    cudaStreamDestroy(stream);
    std::printf("\nOVERALL VERIFY: %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

/* ============================================================================
 * 1. Router TC Benchmark (Baseline vs 5 TMA modes)
 * ============================================================================ */
static void run_router(bool do_power) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t T = 8192u, NE = 256u, NS = 8u, E = 2048u;
    const int kRing = 4;

    std::vector<__nv_bfloat16> h_x((size_t)T * E), h_w((size_t)NE * E);
    fill_bf16_host(h_x, 4201u, 1.0f);
    fill_bf16_host(h_w, 4202u, 0.25f);

    __nv_bfloat16 *d_x[kRing], *d_w = nullptr;
    int32_t* d_sel = nullptr;
    float* d_wt = nullptr;
    for (int r = 0; r < kRing; ++r) {
        CK(cudaMalloc(&d_x[r], (size_t)T * E * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_x[r], h_x.data(), (size_t)T * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_w, (size_t)NE * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_w, h_w.data(), (size_t)NE * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sel, (size_t)T * NS * sizeof(int32_t)));
    CK(cudaMalloc(&d_wt,  (size_t)T * NS * sizeof(float)));

    if (do_power) warmup_gpu_clocks(stream, 600u);
    const int iters = do_power ? 2400 : 64;
    std::printf("\n=== ROUTER TC BENCHMARK (T=%u, NE=%u, NS=%u, E=%u, 160 calls/32K) ===\n", T, NE, NS, E);
    bench_power("baseline_moe_router_bf16_tc (cold X)",
                [&](int i) {
                    launch_moe_router_bf16_topk_prefill_tc(
                        d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream);
                },
                stream, 16, iters, 160.0, do_power);

    const char* names[12] = {
        "tma_router m1  (BM64_BK32_2CTA, 48K)",
        "tma_router m2  (BM64_BK64_1CTA, 96K)",
        "tma_router m3  (BM128_BK32_512T, 64K)",
        "tma_router m4  (BM32_BK32_2CTA, 40K)",
        "tma_router m5  (BM96_BK32_384T, 56K)",
        "tma_router m6  (BM32_BK64_512T, 80K)",
        "tma_router m7  (BM64_BK64_512T 2x8, 96K)",
        "tma_router m8  (BM96_BK64_768T 3x8, 88K)",
        "tma_router m9  (BM128_BK64_512T 2x8, 96K)",
        "tma_router m10 (BM64_BK64_512T 4x4, 96K)",
        "tma_router m11 (BM96_BK64_384T 3x4, 88K)",
        "tma_router m12 (BM64_BK64_512T 4x4 1W, 88K)",
    };
    for (uint32_t m = 1u; m <= 12u; ++m) {
        bench_power(names[m - 1],
                    [&](int i) {
                        launch_moe_router_bf16_topk_prefill_tma_tc(
                            d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream, m);
                    },
                    stream, 16, iters, 160.0, do_power);
    }

    /* cuBLASLt BF16 GEMM-only reference (no softmax/top-k!) to measure true GB10 BF16 TC roof */
    cublasLtHandle_t lt{};
    cublasLtCreate(&lt);
    cublasLtMatmulDesc_t desc{};
    cublasLtMatrixLayout_t lA{}, lB{}, lC{};
    cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatrixLayoutCreate(&lA, CUDA_R_16BF, E, NE, E);
    cublasLtMatrixLayoutCreate(&lB, CUDA_R_16BF, E, T,  E);
    cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F,  NE, T, NE);
    float* d_logits = nullptr;
    void* d_lt_ws = nullptr;
    CK(cudaMalloc(&d_logits, (size_t)T * NE * sizeof(float)));
    CK(cudaMalloc(&d_lt_ws, 32ull << 20));
    cublasLtMatmulPreference_t pref{};
    cublasLtMatmulPreferenceCreate(&pref);
    size_t ws_sz = 32ull << 20;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz));
    cublasLtMatmulHeuristicResult_t hres{};
    int n_res = 0;
    cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &hres, &n_res);
    float alpha = 1.0f, beta = 0.0f;
    if (n_res > 0) {
        bench_power("cuBLASLt BF16 GEMM-ONLY (cold X, no TopK)",
                    [&](int i) {
                        cublasLtMatmul(lt, desc, &alpha, d_w, lA, d_x[i & (kRing - 1)], lB, &beta,
                                       d_logits, lC, d_logits, lC, &hres.algo, d_lt_ws, ws_sz, stream);
                    },
                    stream, 16, iters, 160.0, do_power);
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA); cublasLtMatrixLayoutDestroy(lB); cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc); cublasLtDestroy(lt);
    cudaFree(d_logits); cudaFree(d_lt_ws);

    for (int r = 0; r < kRing; ++r) cudaFree(d_x[r]);
    cudaFree(d_w); cudaFree(d_sel); cudaFree(d_wt);
    cudaStreamDestroy(stream);
}

/* ============================================================================
 * 2. Shared Gate+Up+SwiGLU+Quant Benchmark (Cold X + Concurrent w/ Router)
 * ============================================================================ */
static void run_swiglu(bool do_power) {
    cudaStream_t stream, aux_stream;
    CK(cudaStreamCreate(&stream));
    CK(cudaStreamCreate(&aux_stream));

    const uint32_t M = 8192u, Tp = 8192u, N = 512u, K = 2048u;
    const int kRing = 4;

    std::vector<uint8_t> h_x((size_t)M * K), h_wg((size_t)N * K), h_wu((size_t)N * K);
    std::vector<float> h_xsc(M), h_gsc(N), h_usc(N);
    fill_fp8_host(h_x, 4211u, 1.0f); fill_fp8_host(h_wg, 4212u, 0.25f); fill_fp8_host(h_wu, 4213u, 0.25f);
    fill_f32_host(h_xsc, 4214u, 0.5f, 1.5f); fill_f32_host(h_gsc, 4215u, 0.05f, 0.2f); fill_f32_host(h_usc, 4216u, 0.05f, 0.2f);

    uint8_t *d_x[kRing], *d_wg = nullptr, *d_wu = nullptr, *d_out = nullptr;
    float *d_xsc = nullptr, *d_gsc = nullptr, *d_usc = nullptr, *d_osc = nullptr;
    for (int r = 0; r < kRing; ++r) {
        CK(cudaMalloc(&d_x[r], (size_t)M * K));
        CK(cudaMemcpy(d_x[r], h_x.data(), (size_t)M * K, cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_wg, (size_t)N * K)); CK(cudaMemcpy(d_wg, h_wg.data(), (size_t)N * K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_wu, (size_t)N * K)); CK(cudaMemcpy(d_wu, h_wu.data(), (size_t)N * K, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out, (size_t)Tp * N));
    CK(cudaMalloc(&d_xsc, M * sizeof(float))); CK(cudaMemcpy(d_xsc, h_xsc.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gsc, N * sizeof(float))); CK(cudaMemcpy(d_gsc, h_gsc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_usc, N * sizeof(float))); CK(cudaMemcpy(d_usc, h_usc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_osc, Tp * sizeof(float)));

    if (do_power) warmup_gpu_clocks(stream, 600u);
    const int iters = do_power ? 1600 : 48;
    std::printf("\n=== SHARED GATE+UP+SWIGLU+QUANT BENCHMARK (M=%u, N=%u, K=%u, 160 calls/32K) ===\n", M, N, K);
    const uint32_t modes[] = {3u, 5u, 6u, 7u, 8u};
    const char* mdesc[] = {
        "m3 (BM48 256T 1-pass)",
        "m5 (BM96 384T 2-pass, cur def)",
        "m6 (BM48 384T 1-pass, 12w/SM)",
        "m7 (BM64 512T 2-pass 3sW, 16w/SM)",
        "m8 (BM32 512T 1-pass, 16w/SM)",
    };
    for (int k = 0; k < 5; ++k) {
        bench_power(mdesc[k],
                    [&](int i) {
                        launch_fp8_shared_gate_up_swiglu_quant_tc(
                            d_out, d_osc, d_x[i & (kRing - 1)], d_xsc, d_wg, d_gsc, d_wu, d_usc,
                            M, Tp, N, K, stream, modes[k]);
                    },
                    stream, 12, iters, 160.0, do_power);
    }

    for (int r = 0; r < kRing; ++r) cudaFree(d_x[r]);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_out);
    cudaFree(d_xsc); cudaFree(d_gsc); cudaFree(d_usc); cudaFree(d_osc);
    cudaStreamDestroy(stream);
    cudaStreamDestroy(aux_stream);
}

/* ============================================================================
 * 3. HC Diagnostic & E2E Benchmark (BF16-R + INT8-R + Solo HC-Up)
 * ============================================================================ */
static void run_hc_diag(bool do_power) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t T = 8192u, E = 2048u, rank = 256u, hc = 4u;
    const size_t sc_bytes = 64ull << 20;

    std::vector<__nv_bfloat16> h_R((size_t)T * 4u * E), h_blk((size_t)T * E);
    std::vector<__nv_bfloat16> h_injw(4u * 8192u), h_shw(E);
    std::vector<float> h_gamma(8192u), h_inj((size_t)T * 4u), h_dsc(rank), h_usc(8192u);
    std::vector<uint8_t> h_dw((size_t)rank * 8192u), h_uw(8192u * rank);
    fill_bf16_host(h_R, 4221u, 1.0f); fill_bf16_host(h_blk, 4222u, 0.5f);
    fill_bf16_host(h_injw, 4223u, 0.1f); fill_bf16_host(h_shw, 4224u, 0.1f);
    fill_f32_host(h_gamma, 4225u, 0.8f, 1.2f); fill_f32_host(h_inj, 4226u, -0.5f, 0.5f);
    fill_fp8_host(h_dw, 4227u, 0.25f); fill_fp8_host(h_uw, 4228u, 0.25f);
    fill_f32_host(h_dsc, 4229u, 0.05f, 0.2f); fill_f32_host(h_usc, 4230u, 0.05f, 0.2f);

    __nv_bfloat16 *d_R = nullptr, *d_blk = nullptr, *d_injw = nullptr, *d_shw = nullptr, *d_out_bf16 = nullptr;
    int8_t* d_Rq = nullptr;
    __half* d_Rsc = nullptr;
    float *d_gamma = nullptr, *d_inj = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_out_sc = nullptr, *d_sh_logit = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_out_fp8 = nullptr;
    void* d_scratch = nullptr;

    CK(cudaMalloc(&d_R, (size_t)T * 4u * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_R, h_R.data(), (size_t)T * 4u * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_Rq, (size_t)T * 4u * E));
    CK(cudaMalloc(&d_Rsc, (size_t)T * 4u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_blk, (size_t)T * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_blk, h_blk.data(), (size_t)T * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_injw, 4u * 8192u * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_injw, h_injw.data(), 4u * 8192u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shw, E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_shw, h_shw.data(), E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gamma, 8192u * sizeof(float)));
    CK(cudaMemcpy(d_gamma, h_gamma.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_inj, (size_t)T * 4u * sizeof(float)));
    CK(cudaMemcpy(d_inj, h_inj.data(), (size_t)T * 4u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dw, (size_t)rank * 8192u)); CK(cudaMemcpy(d_dw, h_dw.data(), (size_t)rank * 8192u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_uw, 8192u * rank));         CK(cudaMemcpy(d_uw, h_uw.data(), 8192u * rank, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dsc, rank * sizeof(float))); CK(cudaMemcpy(d_dsc, h_dsc.data(), rank * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_usc, 8192u * sizeof(float))); CK(cudaMemcpy(d_usc, h_usc.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_out_bf16, (size_t)T * E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_out_fp8, (size_t)T * E));
    CK(cudaMalloc(&d_out_sc, T * sizeof(float)));
    CK(cudaMalloc(&d_sh_logit, T * sizeof(float)));
    CK(cudaMalloc(&d_scratch, sc_bytes));

    launch_hc_r_bf16_to_i8(d_Rq, d_Rsc, d_R, T, stream);
    CK(cudaStreamSynchronize(stream));

    if (do_power) warmup_gpu_clocks(stream, 600u);
    const char* env_up   = std::getenv("SPARKLES_HC_UP_POST_FUSED");
    const char* env_dn   = std::getenv("SPARKLES_HC_DOWN_TMA_FUSED");
    const char* env_bd   = std::getenv("SPARKLES_HC_DRAM_CTAS");
    const char* env_bt   = std::getenv("SPARKLES_HC_TC_CTAS");
    const char* env_id   = std::getenv("SPARKLES_HC_RI8_DRAM_CTAS");
    const char* env_it   = std::getenv("SPARKLES_HC_RI8_TC_CTAS");
    const char* env_v3   = std::getenv("SPARKLES_HC_NQI_V3");
    const char* env_rv4  = std::getenv("SPARKLES_HC_RI8_NQI_V4");
    std::printf("\n=== HC DIAG [UP=%s DN=%s V3=%s RV4=%s BF16=(%s/%s) RI8=(%s/%s)] ===\n",
                env_up ? env_up : "def", env_dn ? env_dn : "def", env_v3 ? env_v3 : "def",
                env_rv4 ? env_rv4 : "def",
                env_bd ? env_bd : "def", env_bt ? env_bt : "def",
                env_id ? env_id : "def", env_it ? env_it : "def");

    bench_power("HC BF16-R (T=8192, x56=7L*2*4ch)",
                [&](int) {
                    launch_hc_mix_l2_fused_prefill(
                        d_R, d_inj, d_blk, nullptr, nullptr, d_gamma, d_injw,
                        d_dw, d_dsc, d_uw, d_usc,
                        d_out_bf16, d_out_fp8, d_out_sc, d_shw, d_sh_logit,
                        d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, stream, T);
                },
                stream, 8, do_power ? 350 : 24, 56.0, do_power);

    bench_power("HC INT8-R (T=8192, x264=33L*2*4ch)",
                [&](int) {
                    launch_hc_mix_l2_fused_prefill_ri8(
                        d_Rq, d_Rsc, d_inj, d_blk, nullptr, nullptr, d_gamma, d_injw,
                        d_dw, d_dsc, d_uw, d_usc,
                        d_out_bf16, d_out_fp8, d_out_sc, d_shw, d_sh_logit,
                        d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, stream, T);
                },
                stream, 8, do_power ? 450 : 24, 264.0, do_power);

    const uint32_t st = 512u;
    uint8_t *d_lo = nullptr, *d_xn = nullptr;
    float *d_losc = nullptr, *d_xnsc = nullptr;
    __nv_bfloat16* d_tmp = nullptr;
    CK(cudaMalloc(&d_lo, (size_t)st * rank));
    CK(cudaMalloc(&d_xn, (size_t)st * 8192u));
    CK(cudaMalloc(&d_losc, st * sizeof(float)));
    CK(cudaMalloc(&d_xnsc, st * sizeof(float)));
    CK(cudaMalloc(&d_tmp, (size_t)st * E * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_lo, 0x38, (size_t)st * rank));
    CK(cudaMemset(d_xn, 0x38, (size_t)st * 8192u));
    CK(cudaMemcpy(d_losc, h_dsc.data(), rank * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xnsc, h_usc.data(), st * sizeof(float), cudaMemcpyHostToDevice));

    bench_power("Solo HC-Up+Post (st=512, ctas=96, x4928)",
                [&](int) {
                    launch_hc_up_post_prefill_fp8_tc_gs(
                        d_lo, d_losc, d_uw, d_usc, d_xn, d_xnsc,
                        d_out_bf16, d_out_fp8, d_out_sc, d_shw, d_sh_logit, d_tmp,
                        st, st, E, rank, hc, stream, 96u, 192u, true, true);
                },
                stream, 20, do_power ? 240 : 80, 4928.0, do_power);

    cudaFree(d_lo); cudaFree(d_xn); cudaFree(d_losc); cudaFree(d_xnsc); cudaFree(d_tmp);
    cudaFree(d_R); cudaFree(d_Rq); cudaFree(d_Rsc); cudaFree(d_blk); cudaFree(d_injw);
    cudaFree(d_shw); cudaFree(d_gamma); cudaFree(d_inj); cudaFree(d_dw); cudaFree(d_uw);
    cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_out_bf16); cudaFree(d_out_fp8);
    cudaFree(d_out_sc); cudaFree(d_sh_logit); cudaFree(d_scratch);
    cudaStreamDestroy(stream);
}

static void run_diag_roof() {
    cudaStream_t stream, aux;
    CK(cudaStreamCreate(&stream));
    CK(cudaStreamCreate(&aux));
    const uint32_t T = 8192u, NE = 256u, NS = 8u, E = 2048u;
    const int kRing = 4;
    __nv_bfloat16 *d_x[kRing], *d_w = nullptr;
    int32_t* d_sel = nullptr;
    float* d_wt = nullptr;
    uint32_t* d_sink = nullptr;
    for (int r = 0; r < kRing; ++r) {
        CK(cudaMalloc(&d_x[r], (size_t)T * E * sizeof(__nv_bfloat16)));
        CK(cudaMemset(d_x[r], 0x3c, (size_t)T * E * sizeof(__nv_bfloat16)));
    }
    CK(cudaMalloc(&d_w, (size_t)NE * E * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_w, 0x3c, (size_t)NE * E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sel, (size_t)T * NS * sizeof(int32_t)));
    CK(cudaMalloc(&d_wt,  (size_t)T * NS * sizeof(float)));
    CK(cudaMalloc(&d_sink, sizeof(uint32_t)));

    std::printf("\n=== ROUTER ROOFLINE DIAGNOSTIC (X_L2P=%s) ===\n",
                std::getenv("SPARKLES_ROUTER_X_L2P") ? std::getenv("SPARKLES_ROUTER_X_L2P") : "0(NONE)");
    bench_power("pure 32 MiB DRAM stream read (roof)",
                [&](int i) {
                    k_stream_read_32m<<<192, 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(d_x[i & (kRing - 1)]), d_sink, ((size_t)T * E * 2u) / 16u);
                },
                stream, 16, 64, 160.0, false);
    bench_power("baseline router (WARM X, kRing=1)",
                [&](int) {
                    launch_moe_router_bf16_topk_prefill_tc(d_sel, d_wt, d_w, d_x[0], T, NE, NS, E, 0, stream);
                },
                stream, 16, 64, 160.0, false);
    for (uint32_t m : {1u, 2u, 3u, 4u, 5u}) {
        char lbl[64];
        std::snprintf(lbl, sizeof(lbl), "tma_router m%u (WARM X)", m);
        bench_power(lbl,
                    [&](int) {
                        launch_moe_router_bf16_topk_prefill_tma_tc(d_sel, d_wt, d_w, d_x[0], T, NE, NS, E, 0, stream, m);
                    },
                    stream, 16, 64, 160.0, false);
        std::snprintf(lbl, sizeof(lbl), "tma_router m%u (COLD X)", m);
        bench_power(lbl,
                    [&](int i) {
                        launch_moe_router_bf16_topk_prefill_tma_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream, m);
                    },
                    stream, 16, 64, 160.0, false);
    }

    /* Concurrent Router + Shared SwiGLU (live fork_aux_before_router pattern!) */
    uint8_t *d_xf[kRing], *d_wg = nullptr, *d_wu = nullptr, *d_so = nullptr;
    float *d_xsc = nullptr, *d_gsc = nullptr, *d_usc = nullptr, *d_osc = nullptr;
    for (int r = 0; r < kRing; ++r) {
        CK(cudaMalloc(&d_xf[r], (size_t)T * E));
        CK(cudaMemset(d_xf[r], 0x38, (size_t)T * E));
    }
    CK(cudaMalloc(&d_wg, 512u * E)); CK(cudaMemset(d_wg, 0x38, 512u * E));
    CK(cudaMalloc(&d_wu, 512u * E)); CK(cudaMemset(d_wu, 0x38, 512u * E));
    CK(cudaMalloc(&d_so, (size_t)T * 512u));
    CK(cudaMalloc(&d_xsc, T * sizeof(float))); CK(cudaMalloc(&d_gsc, 512u * sizeof(float)));
    CK(cudaMalloc(&d_usc, 512u * sizeof(float))); CK(cudaMalloc(&d_osc, T * sizeof(float)));
    cudaEvent_t ev_f, ev_j;
    CK(cudaEventCreateWithFlags(&ev_f, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_j, cudaEventDisableTiming));

    std::printf("\n=== CONCURRENT (ROUTER + SHARED SWIGLU) 2-STREAM ===\n");
    warmup_gpu_clocks(stream, 600u);
    const uint32_t r_modes[] = {0u, 4u, 7u, 10u, 12u};
    for (uint32_t sm : {5u, 6u}) {
        for (uint32_t rm : r_modes) {
            char lbl[64];
            if (rm == 0u) std::snprintf(lbl, sizeof(lbl), "Router(base)    || SwiGLU(m%u)", sm);
            else          std::snprintf(lbl, sizeof(lbl), "Router(TMA-m%2u) || SwiGLU(m%u)", rm, sm);
            bench_power(lbl,
                        [&](int i) {
                            CK(cudaEventRecord(ev_f, stream));
                            CK(cudaStreamWaitEvent(aux, ev_f, 0));
                            launch_fp8_shared_gate_up_swiglu_quant_tc(
                                d_so, d_osc, d_xf[i & (kRing - 1)], d_xsc, d_wg, d_gsc, d_wu, d_usc,
                                T, T, 512u, E, aux, sm);
                            if (rm > 0u)
                                launch_moe_router_bf16_topk_prefill_tma_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream, rm);
                            else
                                launch_moe_router_bf16_topk_prefill_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream);
                            CK(cudaEventRecord(ev_j, aux));
                            CK(cudaStreamWaitEvent(stream, ev_j, 0));
                        },
                        stream, 16, 400, 160.0, true);
        }
    }
    cudaEventDestroy(ev_f); cudaEventDestroy(ev_j);
    for (int r = 0; r < kRing; ++r) { cudaFree(d_x[r]); cudaFree(d_xf[r]); }
    cudaFree(d_w); cudaFree(d_sel); cudaFree(d_wt); cudaFree(d_sink);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_so);
    cudaFree(d_xsc); cudaFree(d_gsc); cudaFree(d_usc); cudaFree(d_osc);
    cudaStreamDestroy(stream); cudaStreamDestroy(aux);
}

static bool run_hc_parity_io(const char* path, bool is_dump) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    const uint32_t T = 1024u, Tp = 1024u, E = 2048u, rank = 256u, hc = 4u;
    const size_t sc_bytes = 64ull << 20;

    std::vector<__nv_bfloat16> h_R((size_t)T * 4u * E), h_blk((size_t)T * E);
    std::vector<__nv_bfloat16> h_injw(4u * 8192u), h_shw(E);
    std::vector<float> h_gamma(8192u), h_inj((size_t)T * 4u), h_dsc(rank), h_usc(8192u);
    std::vector<uint8_t> h_dw((size_t)rank * 8192u), h_uw(8192u * rank);
    fill_bf16_host(h_R, 4241u, 1.0f); fill_bf16_host(h_blk, 4242u, 0.5f);
    fill_bf16_host(h_injw, 4243u, 0.1f); fill_bf16_host(h_shw, 4244u, 0.1f);
    fill_f32_host(h_gamma, 4245u, 0.8f, 1.2f); fill_f32_host(h_inj, 4246u, -0.5f, 0.5f);
    fill_fp8_host(h_dw, 4247u, 0.25f); fill_fp8_host(h_uw, 4248u, 0.25f);
    fill_f32_host(h_dsc, 4249u, 0.05f, 0.2f); fill_f32_host(h_usc, 4250u, 0.05f, 0.2f);

    __nv_bfloat16 *d_R = nullptr, *d_blk = nullptr, *d_injw = nullptr, *d_shw = nullptr, *d_obf = nullptr;
    int8_t* d_Rq = nullptr; __half* d_Rsc = nullptr;
    float *d_gamma = nullptr, *d_inj = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_osc = nullptr, *d_sh = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_ofp8 = nullptr;
    void* d_scratch = nullptr;
    CK(cudaMalloc(&d_R, (size_t)T * 4u * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_R, h_R.data(), (size_t)T * 4u * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_Rq, (size_t)T * 4u * E));
    CK(cudaMalloc(&d_Rsc, (size_t)T * 4u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_blk, (size_t)T * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_blk, h_blk.data(), (size_t)T * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_injw, 4u * 8192u * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_injw, h_injw.data(), 4u * 8192u * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_shw, E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_shw, h_shw.data(), E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_gamma, 8192u * sizeof(float)));
    CK(cudaMemcpy(d_gamma, h_gamma.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_inj, (size_t)T * 4u * sizeof(float)));
    CK(cudaMemcpy(d_inj, h_inj.data(), (size_t)T * 4u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dw, (size_t)rank * 8192u)); CK(cudaMemcpy(d_dw, h_dw.data(), (size_t)rank * 8192u, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_uw, 8192u * rank));         CK(cudaMemcpy(d_uw, h_uw.data(), 8192u * rank, cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_dsc, rank * sizeof(float))); CK(cudaMemcpy(d_dsc, h_dsc.data(), rank * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_usc, 8192u * sizeof(float))); CK(cudaMemcpy(d_usc, h_usc.data(), 8192u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_obf, (size_t)Tp * E * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ofp8, (size_t)Tp * E));
    CK(cudaMalloc(&d_osc, Tp * sizeof(float)));
    CK(cudaMalloc(&d_sh, Tp * sizeof(float)));
    CK(cudaMalloc(&d_scratch, sc_bytes));

    launch_hc_r_bf16_to_i8(d_Rq, d_Rsc, d_R, T, stream);

    /* Run BF16-R HC */
    if (!launch_hc_mix_l2_fused_prefill(
            d_R, d_inj, d_blk, nullptr, nullptr, d_gamma, d_injw,
            d_dw, d_dsc, d_uw, d_usc,
            d_obf, d_ofp8, d_osc, d_shw, d_sh,
            d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, stream, Tp)) return false;
    CK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> o_bf1((size_t)T * E), o_R1((size_t)T * 4u * E);
    std::vector<uint8_t> o_fp1((size_t)T * E);
    std::vector<float> o_sc1(T), o_sh1(T), o_inj1((size_t)T * 4u);
    CK(cudaMemcpy(o_bf1.data(), d_obf, o_bf1.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_R1.data(),  d_R,   o_R1.size() * 2,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_fp1.data(), d_ofp8, o_fp1.size(),    cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_sc1.data(), d_osc, o_sc1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_sh1.data(), d_sh,  o_sh1.size() * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_inj1.data(), d_inj, o_inj1.size() * 4, cudaMemcpyDeviceToHost));

    /* Reset d_inj AND re-upload d_blk (BF16-R NQI validly discards d_blk from L2!) before INT8-R HC */
    CK(cudaMemcpy(d_inj, h_inj.data(), (size_t)T * 4u * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blk, h_blk.data(), (size_t)T * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    if (!launch_hc_mix_l2_fused_prefill_ri8(
            d_Rq, d_Rsc, d_inj, d_blk, nullptr, nullptr, d_gamma, d_injw,
            d_dw, d_dsc, d_uw, d_usc,
            d_obf, d_ofp8, d_osc, d_shw, d_sh,
            d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, stream, Tp)) return false;
    CK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> o_bf2((size_t)T * E);
    std::vector<int8_t> o_Rq2((size_t)T * 4u * E);
    std::vector<uint16_t> o_Rsc2((size_t)T * 4u * 64u);
    std::vector<uint8_t> o_fp2((size_t)T * E);
    std::vector<float> o_sc2(T), o_sh2(T), o_inj2((size_t)T * 4u);
    CK(cudaMemcpy(o_bf2.data(),  d_obf,  o_bf2.size() * 2,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_Rq2.data(),  d_Rq,   o_Rq2.size(),      cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_Rsc2.data(), d_Rsc,  o_Rsc2.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_fp2.data(),  d_ofp8, o_fp2.size(),      cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_sc2.data(),  d_osc,  o_sc2.size() * 4,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_sh2.data(),  d_sh,   o_sh2.size() * 4,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(o_inj2.data(), d_inj,  o_inj2.size() * 4, cudaMemcpyDeviceToHost));

    bool ok = true;
    if (is_dump) {
        FILE* f = std::fopen(path, "wb");
        if (!f) return false;
        std::fwrite(o_bf1.data(), 2, o_bf1.size(), f); std::fwrite(o_R1.data(), 2, o_R1.size(), f);
        std::fwrite(o_fp1.data(), 1, o_fp1.size(), f); std::fwrite(o_sc1.data(), 4, o_sc1.size(), f);
        std::fwrite(o_sh1.data(), 4, o_sh1.size(), f); std::fwrite(o_inj1.data(), 4, o_inj1.size(), f);
        std::fwrite(o_bf2.data(), 2, o_bf2.size(), f); std::fwrite(o_Rq2.data(), 1, o_Rq2.size(), f);
        std::fwrite(o_Rsc2.data(), 2, o_Rsc2.size(), f); std::fwrite(o_fp2.data(), 1, o_fp2.size(), f);
        std::fwrite(o_sc2.data(), 4, o_sc2.size(), f); std::fwrite(o_sh2.data(), 4, o_sh2.size(), f);
        std::fwrite(o_inj2.data(), 4, o_inj2.size(), f);
        std::fclose(f);
        std::printf("Dumped HC reference -> %s\n", path);
    } else {
        FILE* f = std::fopen(path, "rb");
        if (!f) return false;
        std::vector<__nv_bfloat16> r_bf1(o_bf1.size()), r_R1(o_R1.size()), r_bf2(o_bf2.size());
        std::vector<int8_t> r_Rq2(o_Rq2.size());
        std::vector<uint16_t> r_Rsc2(o_Rsc2.size());
        std::vector<uint8_t> r_fp1(o_fp1.size()), r_fp2(o_fp2.size());
        std::vector<float> r_sc1(o_sc1.size()), r_sh1(o_sh1.size()), r_inj1(o_inj1.size());
        std::vector<float> r_sc2(o_sc2.size()), r_sh2(o_sh2.size()), r_inj2(o_inj2.size());
        auto rd = [&](void* p, size_t sz, size_t n) { return std::fread(p, sz, n, f) == n; };
        ok = rd(r_bf1.data(), 2, r_bf1.size()) && rd(r_R1.data(), 2, r_R1.size()) &&
             rd(r_fp1.data(), 1, r_fp1.size()) && rd(r_sc1.data(), 4, r_sc1.size()) &&
             rd(r_sh1.data(), 4, r_sh1.size()) && rd(r_inj1.data(), 4, r_inj1.size()) &&
             rd(r_bf2.data(), 2, r_bf2.size()) && rd(r_Rq2.data(), 1, r_Rq2.size()) &&
             rd(r_Rsc2.data(), 2, r_Rsc2.size()) && rd(r_fp2.data(), 1, r_fp2.size()) &&
             rd(r_sc2.data(), 4, r_sc2.size()) && rd(r_sh2.data(), 4, r_sh2.size()) &&
             rd(r_inj2.data(), 4, r_inj2.size());
        std::fclose(f);
        size_t d_bf1 = cmp_bf16(o_bf1.data(), r_bf1.data(), o_bf1.size()).exact_diff;
        size_t d_R1  = cmp_bf16(o_R1.data(),  r_R1.data(),  o_R1.size()).exact_diff;
        size_t d_fp1 = cmp_fp8(o_fp1.data(), o_sc1.data(), r_fp1.data(), r_sc1.data(), T, E).exact_diff;
        size_t d_sh1 = cmp_f32(o_sh1.data(), r_sh1.data(), o_sh1.size()).exact_diff;
        size_t d_in1 = cmp_f32(o_inj1.data(), r_inj1.data(), o_inj1.size()).exact_diff;
        size_t d_bf2 = cmp_bf16(o_bf2.data(), r_bf2.data(), o_bf2.size()).exact_diff;
        size_t d_Rq2 = 0, d_Rs2 = 0;
        for (size_t i = 0; i < o_Rq2.size(); ++i) if (o_Rq2[i] != r_Rq2[i]) ++d_Rq2;
        for (size_t i = 0; i < o_Rsc2.size(); ++i) if (o_Rsc2[i] != r_Rsc2[i]) ++d_Rs2;
        size_t d_fp2 = cmp_fp8(o_fp2.data(), o_sc2.data(), r_fp2.data(), r_sc2.data(), T, E).exact_diff;
        size_t d_sh2 = cmp_f32(o_sh2.data(), r_sh2.data(), o_sh2.size()).exact_diff;
        size_t d_in2 = cmp_f32(o_inj2.data(), r_inj2.data(), o_inj2.size()).exact_diff;
        const bool pass = ok && (d_bf1 == 0 && d_R1 == 0 && d_fp1 == 0 && d_sh1 == 0 && d_in1 == 0 &&
                                 d_bf2 == 0 && d_Rq2 == 0 && d_Rs2 == 0 && d_fp2 == 0 && d_sh2 == 0 && d_in2 == 0);
        ok = pass;
        std::printf("HC E2E BIT-EXACT CHECK: BF16-R(bf=%zu R=%zu fp8=%zu sh=%zu inj=%zu) INT8-R(bf=%zu Rq=%zu Rsc=%zu fp8=%zu sh=%zu inj=%zu) [%s]\n",
                    d_bf1, d_R1, d_fp1, d_sh1, d_in1, d_bf2, d_Rq2, d_Rs2, d_fp2, d_sh2, d_in2, pass ? "PASS" : "FAIL");
    }

    cudaFree(d_R); cudaFree(d_Rq); cudaFree(d_Rsc); cudaFree(d_blk); cudaFree(d_injw);
    cudaFree(d_shw); cudaFree(d_gamma); cudaFree(d_inj); cudaFree(d_dw); cudaFree(d_uw);
    cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_obf); cudaFree(d_ofp8); cudaFree(d_osc);
    cudaFree(d_sh); cudaFree(d_scratch);
    cudaStreamDestroy(stream);
    return ok;
}

static void run_router_abba(bool do_power) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    const uint32_t T = 8192u, NE = 256u, NS = 8u, E = 2048u;
    const int kRing = 4;
    std::vector<__nv_bfloat16> h_x((size_t)T * E), h_w((size_t)NE * E);
    fill_bf16_host(h_x, 4201u, 1.0f); fill_bf16_host(h_w, 4202u, 0.25f);
    __nv_bfloat16 *d_x[kRing], *d_w = nullptr;
    int32_t* d_sel = nullptr; float* d_wt = nullptr;
    for (int r = 0; r < kRing; ++r) {
        CK(cudaMalloc(&d_x[r], (size_t)T * E * sizeof(__nv_bfloat16)));
        CK(cudaMemcpy(d_x[r], h_x.data(), (size_t)T * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_w, (size_t)NE * E * sizeof(__nv_bfloat16)));
    CK(cudaMemcpy(d_w, h_w.data(), (size_t)NE * E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMalloc(&d_sel, (size_t)T * NS * sizeof(int32_t)));
    CK(cudaMalloc(&d_wt,  (size_t)T * NS * sizeof(float)));

    /* Heavy TC warmup (~1.0s) so GB10 clocks & NVML moving average are 100% steady-state before A! */
    for (int i = 0; i < 4000; ++i) {
        launch_moe_router_bf16_topk_prefill_tma_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream, 10u);
    }
    CK(cudaStreamSynchronize(stream));

    const int iters = do_power ? 4000 : 80;
    std::printf("\n=== ROUTER TC STEADY-STATE A-B-C-C-B-A (T=%u, NE=%u, NS=%u, E=%u, x160=32K) ===\n", T, NE, NS, E);
    const uint32_t seq[] = {0u, 10u, 7u, 7u, 10u, 0u};
    for (uint32_t m : seq) {
        char lbl[64];
        if (m == 0u) std::snprintf(lbl, sizeof(lbl), "baseline_moe_router_bf16_tc");
        else         std::snprintf(lbl, sizeof(lbl), "tma_router_m%u (BM64_BK64_512T)", m);
        bench_power(lbl,
                    [&](int i) {
                        if (m == 0u)
                            launch_moe_router_bf16_topk_prefill_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream);
                        else
                            launch_moe_router_bf16_topk_prefill_tma_tc(d_sel, d_wt, d_w, d_x[i & (kRing - 1)], T, NE, NS, E, 0, stream, m);
                    },
                    stream, 32, iters, 160.0, do_power);
    }

    for (int r = 0; r < kRing; ++r) cudaFree(d_x[r]);
    cudaFree(d_w); cudaFree(d_sel); cudaFree(d_wt);
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    std::string mode = "all";
    std::string hc_dump, hc_check;
    bool do_power = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
        else if (std::strcmp(argv[i], "--power") == 0) do_power = true;
        else if (std::strncmp(argv[i], "--dump-hc=", 10) == 0) hc_dump = argv[i] + 10;
        else if (std::strncmp(argv[i], "--check-hc=", 11) == 0) hc_check = argv[i] + 11;
    }
    if (!hc_dump.empty())  return run_hc_parity_io(hc_dump.c_str(), true)   ? 0 : 1;
    if (!hc_check.empty()) return run_hc_parity_io(hc_check.c_str(), false) ? 0 : 1;
    if (mode == "verify")    return run_verify(false) ? 0 : 1;
    if (mode == "sanitize")  return run_verify(true)  ? 0 : 1;
    if (mode == "diag_roof")   { run_diag_roof(); return 0; }
    if (mode == "router_abba") { run_router_abba(do_power); return 0; }
    if (mode == "router" || mode == "all") run_router(do_power);
    if (mode == "swiglu" || mode == "all") run_swiglu(do_power);
    if (mode == "hc_diag" || mode == "all") run_hc_diag(do_power);
    return 0;
}
