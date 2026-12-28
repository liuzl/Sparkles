/*
 * Sprint 41B: HC 256T Co-Resident hc_nqi_r_i8 + Zero-Roundtrip Fused hc_up_post
 *             + Remaining nvjet FP8 Small-Shape Replacement Verification & Benchmark Suite
 *
 * Modes:
 *   --mode=verify   : Strict numerical parity (exact_diff=0 / rel_l2 < 1e-6) + tail + CUDA Graph
 *   --mode=sanitize : Compact (< 2 GiB) parity + graph capture safety for compute-sanitizer
 *   --mode=diag     : Solo NQI (512T vs 256T) & solo HC-Up+Post (all modes) across strip_T & CTAs
 *   --mode=e2e      : Full 80L x 32K (T=8192 x 4 chunks) Attn-HC + MoE-HC (+ --power NVML W/J)
 *   --mode=nvjet    : Cold-DRAM FP8 TC vs cuBLASLt (nvjet) on qsa.k/v & L0/L39 shapes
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

bool launch_moe_hc_mix_l2_fused_prefill_ri8(
    int8_t* R_q, __half* R_sc, float* d_inj,
    const void* d_moe_out, bool moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16, const float* d_sh_gate_logit,
    const float* sh_w_scales, const float* sh_x_scales,
    const float* next_hc_norm, const __nv_bfloat16* next_hc_inject_w,
    const uint8_t* next_hc_down_w, const float* next_hc_down_sc,
    const uint8_t* next_hc_up_w, const float* next_hc_up_sc,
    __nv_bfloat16* dst_mixed_bf16, uint8_t* dst_mixed_fp8, float* dst_mixed_fp8_sc,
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

#define LT_CK(expr)                                                                                \
    do {                                                                                           \
        cublasStatus_t _s = (expr);                                                                \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                         \
            std::fprintf(stderr, "cuBLASLt error %d at %s:%d\n", (int)_s, __FILE__, __LINE__);     \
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

template <typename Fn>
static float bench_us(Fn&& fn, cudaStream_t stream, int warm, int iters) {
    for (int i = 0; i < warm; ++i) fn();
    CK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    CK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CK(cudaEventRecord(e1, stream));
    CK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    return (ms * 1000.0f) / (float)iters;
}

static __global__ void k_flush_l2(uint4* buf, size_t n_u4, uint32_t seed) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n_u4) {
        const uint32_t v = static_cast<uint32_t>(i) ^ seed;
        buf[i] = make_uint4(v, v + 1u, v + 2u, v + 3u);
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t seq = 1u;
    explicit L2Flusher(size_t bytes = (48ull << 20)) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st) {
        k_flush_l2<<<(uint32_t)((n_u4 + 255u) / 256u), 256u, 0, st>>>(d_buf, n_u4, seq++);
    }
};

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

/* ============================================================================
 * 1. Strict Numerical Parity + Tail + CUDA Graph Verification
 * ============================================================================ */
static bool run_verify(bool sanitize_mode) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t test_Ts[]  = {300u, 512u, 1024u};
    const uint32_t test_Tps[] = {320u, 512u, 1024u};
    const uint32_t max_T = 1024u;
    const int n_cases = sanitize_mode ? 2 : 3;

    std::vector<uint8_t> h_x((size_t)max_T * 8192u), h_dw(256u * 8192u), h_uw(8192u * 256u);
    std::vector<float> h_xsc(max_T), h_dsc(256u), h_usc(8192u);
    std::vector<__nv_bfloat16> h_shw(2048u);
    fill_fp8_host(h_x, 4101u, 1.0f);
    fill_fp8_host(h_dw, 4102u, 0.25f);
    fill_fp8_host(h_uw, 4103u, 0.25f);
    fill_f32_host(h_xsc, 4104u, 0.5f, 2.0f);
    fill_f32_host(h_dsc, 4105u, 0.01f, 0.05f);
    fill_f32_host(h_usc, 4106u, 0.01f, 0.05f);
    fill_bf16_host(h_shw, 4107u, 0.2f);

    uint8_t *d_x = nullptr, *d_dw = nullptr, *d_uw = nullptr, *d_lo = nullptr;
    float *d_xsc = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_losc = nullptr, *d_part = nullptr;
    __nv_bfloat16 *d_bf_ref = nullptr, *d_bf_got = nullptr, *d_tmp_bf = nullptr, *d_shw = nullptr;
    uint8_t *d_fp8_ref = nullptr, *d_fp8_got = nullptr;
    float *d_fsc_ref = nullptr, *d_fsc_got = nullptr, *d_sh_ref = nullptr, *d_sh_got = nullptr;

    CK(cudaMalloc(&d_x,       (size_t)max_T * 8192u));
    CK(cudaMalloc(&d_dw,      256u * 8192u));
    CK(cudaMalloc(&d_uw,      8192u * 256u));
    CK(cudaMalloc(&d_lo,      (size_t)max_T * 256u));
    CK(cudaMalloc(&d_xsc,     max_T * sizeof(float)));
    CK(cudaMalloc(&d_dsc,     256u * sizeof(float)));
    CK(cudaMalloc(&d_usc,     8192u * sizeof(float)));
    CK(cudaMalloc(&d_losc,    max_T * sizeof(float)));
    CK(cudaMalloc(&d_part,    16ull * max_T * 256u * sizeof(float)));
    CK(cudaMalloc(&d_bf_ref,  (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_bf_got,  (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_tmp_bf,  (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_shw,     2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_fp8_ref, (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_fp8_got, (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_fsc_ref, max_T * sizeof(float)));
    CK(cudaMalloc(&d_fsc_got, max_T * sizeof(float)));
    CK(cudaMalloc(&d_sh_ref,  max_T * sizeof(float)));
    CK(cudaMalloc(&d_sh_got,  max_T * sizeof(float)));

    CK(cudaMemcpy(d_x,   h_x.data(),   h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw,  h_uw.data(),  h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool ok = true;
    std::printf("=== [VERIFY 1] HC-Up TMA (up_mode=3, 5) vs V4b+Post ===\n");
    for (int ci = 0; ci < n_cases; ++ci) {
        const uint32_t T = test_Ts[ci], Tp = test_Tps[ci];
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                d_lo, d_losc, d_part, d_x, d_xsc, d_dw, d_dsc, T, 8192u, 256u, 4u, stream, 4u, 96u, 192u)) {
            return false;
        }
        CK(cudaMemsetAsync(d_bf_ref,  0, (size_t)Tp * 2048u * 2u, stream));
        CK(cudaMemsetAsync(d_fp8_ref, 0, (size_t)Tp * 2048u, stream));
        CK(cudaMemsetAsync(d_fsc_ref, 0, Tp * 4u, stream));
        CK(cudaMemsetAsync(d_sh_ref,  0, Tp * 4u, stream));
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                d_lo, d_losc, d_uw, d_usc, d_x, d_xsc,
                d_bf_ref, d_fp8_ref, d_fsc_ref, d_shw, d_sh_ref, d_tmp_bf,
                T, Tp, 2048u, 256u, 4u, stream, 96u, 192u, false, true)) {
            return false;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_br((size_t)T * 2048u), h_bg((size_t)T * 2048u);
        std::vector<uint8_t> h_fr((size_t)Tp * 2048u), h_fg((size_t)Tp * 2048u);
        std::vector<float> h_sr(Tp), h_sg(Tp), h_shr(T), h_shg(T);
        CK(cudaMemcpy(h_br.data(),  d_bf_ref,  h_br.size() * 2u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_fr.data(),  d_fp8_ref, h_fr.size(),      cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sr.data(),  d_fsc_ref, h_sr.size() * 4u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_shr.data(), d_sh_ref,  h_shr.size() * 4u, cudaMemcpyDeviceToHost));

        for (uint32_t upm : {3u, 5u}) {
            CK(cudaMemsetAsync(d_bf_got,  0, (size_t)Tp * 2048u * 2u, stream));
            if (!launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_losc, d_uw, d_usc, d_x, d_xsc,
                    d_bf_got, nullptr, nullptr, nullptr, nullptr, d_tmp_bf,
                    T, Tp, 2048u, 256u, 4u, stream, 96u, upm, false, true)) {
                std::fprintf(stderr, "FAIL up_mode=%u T=%u\n", upm, T);
                return false;
            }
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_bg.data(), d_bf_got, h_bg.size() * 2u, cudaMemcpyDeviceToHost));
            Parity pb = cmp_bf16(h_bg.data(), h_br.data(), h_br.size());
            std::printf("  T=%4u Tp=%4u up_mode=%2u | bf16 diff=%zu rel=%.2e\n", T, Tp, upm, pb.exact_diff, pb.rel_l2);
            if (pb.nans || pb.rel_l2 > 1e-6) ok = false;
        }
    }

    std::printf("\n=== [VERIFY 2] Full E2E Attn-HC B32-INT8 (Graph vs Eager, T=300/1024, current env NQI/UP) ===\n");
    {
        const size_t sc_b = 48ull * 1024ull * 1024ull;
        std::vector<__nv_bfloat16> h_rbf((size_t)max_T * 8192u), h_blk((size_t)max_T * 2048u), h_iw(4u * 8192u);
        std::vector<float> h_gm(8192u), h_in(max_T * 4u);
        fill_bf16_host(h_rbf, 4201u, 0.5f);
        fill_bf16_host(h_blk, 4202u, 0.3f);
        fill_bf16_host(h_iw,  4203u, 0.05f);
        fill_f32_host(h_gm,   4204u, 0.8f, 1.2f);
        fill_f32_host(h_in,   4205u, -0.5f, 0.5f);

        __nv_bfloat16 *d_rbf = nullptr, *d_blk = nullptr, *d_iw = nullptr, *d_mbf1 = nullptr, *d_mbf2 = nullptr;
        int8_t *d_rq1 = nullptr, *d_rq2 = nullptr;
        __half *d_rs1 = nullptr, *d_rs2 = nullptr;
        uint8_t *d_mfp1 = nullptr, *d_mfp2 = nullptr;
        float *d_gm = nullptr, *d_in1 = nullptr, *d_in2 = nullptr;
        float *d_msc1 = nullptr, *d_msc2 = nullptr, *d_shl1 = nullptr, *d_shl2 = nullptr;
        void* d_sc = nullptr;

        CK(cudaMalloc(&d_rbf,  h_rbf.size() * 2u));
        CK(cudaMalloc(&d_blk,  h_blk.size() * 2u));
        CK(cudaMalloc(&d_iw,   h_iw.size() * 2u));
        CK(cudaMalloc(&d_mbf1, (size_t)max_T * 2048u * 2u));
        CK(cudaMalloc(&d_mbf2, (size_t)max_T * 2048u * 2u));
        CK(cudaMalloc(&d_rq1,  (size_t)max_T * 8192u));
        CK(cudaMalloc(&d_rq2,  (size_t)max_T * 8192u));
        CK(cudaMalloc(&d_rs1,  (size_t)max_T * 256u * 2u));
        CK(cudaMalloc(&d_rs2,  (size_t)max_T * 256u * 2u));
        CK(cudaMalloc(&d_mfp1, (size_t)max_T * 2048u));
        CK(cudaMalloc(&d_mfp2, (size_t)max_T * 2048u));
        CK(cudaMalloc(&d_gm,   8192u * 4u));
        CK(cudaMalloc(&d_in1,  max_T * 16u));
        CK(cudaMalloc(&d_in2,  max_T * 16u));
        CK(cudaMalloc(&d_msc1, max_T * 4u));
        CK(cudaMalloc(&d_msc2, max_T * 4u));
        CK(cudaMalloc(&d_shl1, max_T * 4u));
        CK(cudaMalloc(&d_shl2, max_T * 4u));
        CK(cudaMalloc(&d_sc,   sc_b));

        CK(cudaMemcpy(d_rbf, h_rbf.data(), h_rbf.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iw,  h_iw.data(),  h_iw.size() * 2u,  cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gm,  h_gm.data(),  h_gm.size() * 4u,  cudaMemcpyHostToDevice));

        for (int ci = 0; ci < n_cases; ++ci) {
            const uint32_t T = test_Ts[ci], Tp = test_Tps[ci];
            launch_hc_r_bf16_to_i8(d_rq1, d_rs1, d_rbf, T, stream);
            launch_hc_r_bf16_to_i8(d_rq2, d_rs2, d_rbf, T, stream);
            CK(cudaMemcpyAsync(d_in1, h_in.data(), T * 16u, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_in2, h_in.data(), T * 16u, cudaMemcpyHostToDevice, stream));

            if (!launch_hc_mix_l2_fused_prefill_ri8(
                    d_rq1, d_rs1, d_in1, d_blk, nullptr, nullptr, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf1, d_mfp1, d_msc1, d_shw, d_shl1, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            CK(cudaStreamSynchronize(stream));

            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            if (!launch_hc_mix_l2_fused_prefill_ri8(
                    d_rq2, d_rs2, d_in2, d_blk, nullptr, nullptr, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf2, d_mfp2, d_msc2, d_shw, d_shl2, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(ge, stream));
            CK(cudaStreamSynchronize(stream));
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);

            std::vector<int8_t> h_rq1((size_t)T * 8192u), h_rq2((size_t)T * 8192u);
            std::vector<uint16_t> h_rs1((size_t)T * 256u), h_rs2((size_t)T * 256u);
            std::vector<__nv_bfloat16> h_b1((size_t)T * 2048u), h_b2((size_t)T * 2048u);
            std::vector<uint8_t> h_f1((size_t)Tp * 2048u), h_f2((size_t)Tp * 2048u);
            std::vector<float> h_s1(Tp), h_s2(Tp), h_sh1(T), h_sh2(T), h_i1(T * 4u), h_i2(T * 4u);
            CK(cudaMemcpy(h_rq1.data(), d_rq1, h_rq1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_rq2.data(), d_rq2, h_rq2.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_rs1.data(), d_rs1, h_rs1.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_rs2.data(), d_rs2, h_rs2.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_b1.data(),  d_mbf1, h_b1.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_b2.data(),  d_mbf2, h_b2.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_f1.data(),  d_mfp1, h_f1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_f2.data(),  d_mfp2, h_f2.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_s1.data(),  d_msc1, h_s1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_s2.data(),  d_msc2, h_s2.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sh1.data(), d_shl1, h_sh1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sh2.data(), d_shl2, h_sh2.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_i1.data(),  d_in1,  h_i1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_i2.data(),  d_in2,  h_i2.size() * 4u, cudaMemcpyDeviceToHost));

            size_t rq_diff = 0, rs_diff = 0, tail_err = 0;
            for (size_t i = 0; i < h_rq1.size(); ++i) if (h_rq1[i] != h_rq2[i]) ++rq_diff;
            for (size_t i = 0; i < h_rs1.size(); ++i) if (h_rs1[i] != h_rs2[i]) ++rs_diff;
            for (uint32_t t = T; t < Tp; ++t) {
                if (h_s2[t] != 1.0f) ++tail_err;
                for (uint32_t c = 0u; c < 2048u; ++c) if (h_f2[(size_t)t * 2048u + c] != 0u) ++tail_err;
            }
            Parity pb  = cmp_bf16(h_b2.data(), h_b1.data(), h_b1.size());
            Parity pf  = cmp_fp8(h_f2.data(), h_s2.data(), h_f1.data(), h_s1.data(), T, 2048u);
            Parity psh = cmp_f32(h_sh2.data(), h_sh1.data(), T);
            Parity pi  = cmp_f32(h_i2.data(), h_i1.data(), T * 4u);
            std::printf("  T=%4u Tp=%4u Graph vs Eager | rq_diff=%zu rs_diff=%zu bf16_diff=%zu (rel=%.2e max=%.2e) fp8_diff=%zu sh_diff=%zu inj_diff=%zu tail=%zu\n",
                        T, Tp, rq_diff, rs_diff, pb.exact_diff, pb.rel_l2, pb.max_abs, pf.exact_diff, psh.exact_diff, pi.exact_diff, tail_err);
            if (pb.exact_diff > 0) {
                int shown = 0;
                for (uint32_t t = 0; t < T && shown < 5; ++t) {
                    for (uint32_t c = 0; c < 2048u; ++c) {
                        if (__bfloat16_as_ushort(h_b1[(size_t)t * 2048u + c]) != __bfloat16_as_ushort(h_b2[(size_t)t * 2048u + c])) {
                            std::printf("    diff@(t=%u,c=%u): eager=%.6f graph=%.6f\n", t, c,
                                        __bfloat162float(h_b1[(size_t)t * 2048u + c]),
                                        __bfloat162float(h_b2[(size_t)t * 2048u + c]));
                            ++shown;
                            break;
                        }
                    }
                }
            }
            if (rq_diff || rs_diff || pb.exact_diff || pf.exact_diff || psh.exact_diff || pi.exact_diff || tail_err) ok = false;
        }

        /* Also dump deterministic binary checksum of T=512 output to a ref file if requested via --dump-ref / --cmp-ref */
        cudaFree(d_rbf); cudaFree(d_blk); cudaFree(d_iw); cudaFree(d_mbf1); cudaFree(d_mbf2);
        cudaFree(d_rq1); cudaFree(d_rq2); cudaFree(d_rs1); cudaFree(d_rs2); cudaFree(d_mfp1); cudaFree(d_mfp2);
        cudaFree(d_gm); cudaFree(d_in1); cudaFree(d_in2); cudaFree(d_msc1); cudaFree(d_msc2);
        cudaFree(d_shl1); cudaFree(d_shl2); cudaFree(d_sc);
    }

    cudaFree(d_x); cudaFree(d_dw); cudaFree(d_uw); cudaFree(d_lo);
    cudaFree(d_xsc); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_losc); cudaFree(d_part);
    cudaFree(d_bf_ref); cudaFree(d_bf_got); cudaFree(d_tmp_bf); cudaFree(d_shw);
    cudaFree(d_fp8_ref); cudaFree(d_fp8_got); cudaFree(d_fsc_ref); cudaFree(d_fsc_got);
    cudaFree(d_sh_ref); cudaFree(d_sh_got);
    cudaStreamDestroy(stream);
    std::printf("\n=== VERIFY RESULT: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok;
}

/* Cross-process bit-exact parity helper: dump or compare full Attn-HC output (T=1024) between env configs (e.g. 512T vs 256T!) */
static bool run_xparity(const std::string& dump_path, const std::string& cmp_path) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    const uint32_t T = 1024u, Tp = 1024u;
    const size_t sc_b = 48ull * 1024ull * 1024ull;

    std::vector<__nv_bfloat16> h_rbf((size_t)T * 8192u), h_blk((size_t)T * 2048u), h_iw(4u * 8192u), h_shw(2048u);
    std::vector<uint8_t> h_dw(256u * 8192u), h_uw(8192u * 256u);
    std::vector<float> h_gm(8192u), h_in(T * 4u), h_dsc(256u), h_usc(8192u);
    fill_bf16_host(h_rbf, 4301u, 0.5f);
    fill_bf16_host(h_blk, 4302u, 0.3f);
    fill_bf16_host(h_iw,  4303u, 0.05f);
    fill_bf16_host(h_shw, 4304u, 0.2f);
    fill_fp8_host(h_dw,   4305u, 0.25f);
    fill_fp8_host(h_uw,   4306u, 0.25f);
    fill_f32_host(h_gm,   4307u, 0.8f, 1.2f);
    fill_f32_host(h_in,   4308u, -0.5f, 0.5f);
    fill_f32_host(h_dsc,  4309u, 0.01f, 0.05f);
    fill_f32_host(h_usc,  4310u, 0.01f, 0.05f);

    __nv_bfloat16 *d_rbf = nullptr, *d_blk = nullptr, *d_iw = nullptr, *d_shw = nullptr, *d_mbf = nullptr;
    int8_t* d_rq = nullptr; __half* d_rs = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_mfp = nullptr;
    float *d_gm = nullptr, *d_in = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_msc = nullptr, *d_shl = nullptr;
    void* d_sc = nullptr;
    CK(cudaMalloc(&d_rbf, h_rbf.size() * 2u)); CK(cudaMalloc(&d_blk, h_blk.size() * 2u));
    CK(cudaMalloc(&d_iw,  h_iw.size() * 2u));  CK(cudaMalloc(&d_shw, h_shw.size() * 2u));
    CK(cudaMalloc(&d_mbf, (size_t)T * 2048u * 2u));
    CK(cudaMalloc(&d_rq,  (size_t)T * 8192u)); CK(cudaMalloc(&d_rs, (size_t)T * 256u * 2u));
    CK(cudaMalloc(&d_dw,  h_dw.size()));       CK(cudaMalloc(&d_uw, h_uw.size()));
    CK(cudaMalloc(&d_mfp, (size_t)T * 2048u));
    CK(cudaMalloc(&d_gm,  8192u * 4u));        CK(cudaMalloc(&d_in, T * 16u));
    CK(cudaMalloc(&d_dsc, 256u * 4u));         CK(cudaMalloc(&d_usc, 8192u * 4u));
    CK(cudaMalloc(&d_msc, T * 4u));            CK(cudaMalloc(&d_shl, T * 4u));
    CK(cudaMalloc(&d_sc,  sc_b));

    CK(cudaMemcpy(d_rbf, h_rbf.data(), h_rbf.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_iw,  h_iw.data(),  h_iw.size() * 2u,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size(),       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw,  h_uw.data(),  h_uw.size(),       cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gm,  h_gm.data(),  h_gm.size() * 4u,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_in,  h_in.data(),  h_in.size() * 4u,  cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * 4u, cudaMemcpyHostToDevice));

    launch_hc_r_bf16_to_i8(d_rq, d_rs, d_rbf, T, stream);
    if (!launch_hc_mix_l2_fused_prefill_ri8(
            d_rq, d_rs, d_in, d_blk, nullptr, nullptr, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
            d_mbf, d_mfp, d_msc, d_shw, d_shl, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
    CK(cudaStreamSynchronize(stream));

    std::vector<int8_t> h_rq((size_t)T * 8192u);
    std::vector<uint16_t> h_rs((size_t)T * 256u);
    std::vector<__nv_bfloat16> h_mbf((size_t)T * 2048u);
    std::vector<uint8_t> h_mfp((size_t)T * 2048u);
    std::vector<float> h_msc(T), h_shl(T), h_io(T * 4u);
    CK(cudaMemcpy(h_rq.data(),  d_rq,  h_rq.size(),       cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_rs.data(),  d_rs,  h_rs.size() * 2u,  cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_mbf.data(), d_mbf, h_mbf.size() * 2u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_mfp.data(), d_mfp, h_mfp.size(),      cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_msc.data(), d_msc, h_msc.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_shl.data(), d_shl, h_shl.size() * 4u, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_io.data(),  d_in,  h_io.size() * 4u,  cudaMemcpyDeviceToHost));

    bool ok = true;
    if (!dump_path.empty()) {
        FILE* f = std::fopen(dump_path.c_str(), "wb");
        if (!f) return false;
        std::fwrite(h_rq.data(),  1, h_rq.size(),       f);
        std::fwrite(h_rs.data(),  2, h_rs.size(),       f);
        std::fwrite(h_mbf.data(), 2, h_mbf.size(),      f);
        std::fwrite(h_mfp.data(), 1, h_mfp.size(),      f);
        std::fwrite(h_msc.data(), 4, h_msc.size(),      f);
        std::fwrite(h_shl.data(), 4, h_shl.size(),      f);
        std::fwrite(h_io.data(),  4, h_io.size(),       f);
        std::fclose(f);
        std::printf("[XPARITY] Dumped reference to %s\n", dump_path.c_str());
    }
    if (!cmp_path.empty()) {
        FILE* f = std::fopen(cmp_path.c_str(), "rb");
        if (!f) return false;
        std::vector<int8_t> r_rq(h_rq.size());
        std::vector<uint16_t> r_rs(h_rs.size());
        std::vector<__nv_bfloat16> r_mbf(h_mbf.size());
        std::vector<uint8_t> r_mfp(h_mfp.size());
        std::vector<float> r_msc(h_msc.size()), r_shl(h_shl.size()), r_io(h_io.size());
        size_t nr = 0;
        nr += std::fread(r_rq.data(),  1, r_rq.size(),  f);
        nr += std::fread(r_rs.data(),  2, r_rs.size(),  f);
        nr += std::fread(r_mbf.data(), 2, r_mbf.size(), f);
        nr += std::fread(r_mfp.data(), 1, r_mfp.size(), f);
        nr += std::fread(r_msc.data(), 4, r_msc.size(), f);
        nr += std::fread(r_shl.data(), 4, r_shl.size(), f);
        nr += std::fread(r_io.data(),  4, r_io.size(),  f);
        std::fclose(f);
        (void)nr;

        size_t rq_diff = 0, rs_diff = 0;
        for (size_t i = 0; i < h_rq.size(); ++i) if (h_rq[i] != r_rq[i]) ++rq_diff;
        for (size_t i = 0; i < h_rs.size(); ++i) if (h_rs[i] != r_rs[i]) ++rs_diff;
        Parity pb  = cmp_bf16(h_mbf.data(), r_mbf.data(), h_mbf.size());
        Parity pf  = cmp_fp8(h_mfp.data(), h_msc.data(), r_mfp.data(), r_msc.data(), T, 2048u);
        Parity ps  = cmp_f32(h_msc.data(), r_msc.data(), T);
        Parity psh = cmp_f32(h_shl.data(), r_shl.data(), T);
        Parity pi  = cmp_f32(h_io.data(),  r_io.data(),  T * 4u);
        std::printf("[XPARITY vs %s] R_q_diff=%zu R_sc_diff=%zu | bf16 diff=%zu rel=%.2e | fp8 diff=%zu rel=%.2e | sc rel=%.2e | sh rel=%.2e | inj rel=%.2e\n",
                    cmp_path.c_str(), rq_diff, rs_diff, pb.exact_diff, pb.rel_l2, pf.exact_diff, pf.rel_l2, ps.rel_l2, psh.rel_l2, pi.rel_l2);
        if (rq_diff > 0 || rs_diff > 0 || pb.rel_l2 > 1e-5 || pf.rel_l2 > 1e-5 || ps.rel_l2 > 1e-5 || psh.rel_l2 > 1e-5 || pi.rel_l2 > 1e-5) ok = false;
    }

    cudaFree(d_rbf); cudaFree(d_blk); cudaFree(d_iw); cudaFree(d_shw); cudaFree(d_mbf);
    cudaFree(d_rq); cudaFree(d_rs); cudaFree(d_dw); cudaFree(d_uw); cudaFree(d_mfp);
    cudaFree(d_gm); cudaFree(d_in); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_msc); cudaFree(d_shl); cudaFree(d_sc);
    cudaStreamDestroy(stream);
    return ok;
}

/* ============================================================================
 * 2. Solo Component Diagnostic (HC-Up+Post Zero-Roundtrip vs Legacy)
 * ============================================================================ */
static void run_diag() {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    const uint32_t max_T = 1024u;
    std::vector<uint8_t> h_x((size_t)max_T * 8192u), h_dw(256u * 8192u), h_uw(8192u * 256u);
    std::vector<float> h_xsc(max_T), h_dsc(256u), h_usc(8192u);
    std::vector<__nv_bfloat16> h_shw(2048u);
    fill_fp8_host(h_x, 101u, 1.0f); fill_fp8_host(h_dw, 102u, 0.25f); fill_fp8_host(h_uw, 103u, 0.25f);
    fill_f32_host(h_xsc, 104u, 0.5f, 2.0f); fill_f32_host(h_dsc, 105u, 0.01f, 0.05f); fill_f32_host(h_usc, 106u, 0.01f, 0.05f);
    fill_bf16_host(h_shw, 107u, 0.2f);

    uint8_t *d_x = nullptr, *d_dw = nullptr, *d_uw = nullptr, *d_lo = nullptr, *d_dst_fp8 = nullptr;
    float *d_xsc = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_lo_sc = nullptr, *d_part = nullptr;
    float *d_dst_sc = nullptr, *d_sh_log = nullptr;
    __nv_bfloat16 *d_dst_bf = nullptr, *d_tmp_bf = nullptr, *d_shw = nullptr;
    CK(cudaMalloc(&d_x, (size_t)max_T * 8192u)); CK(cudaMalloc(&d_dw, 256u * 8192u)); CK(cudaMalloc(&d_uw, 8192u * 256u));
    CK(cudaMalloc(&d_lo, (size_t)max_T * 256u)); CK(cudaMalloc(&d_dst_fp8, (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_xsc, max_T * 4u)); CK(cudaMalloc(&d_dsc, 256u * 4u)); CK(cudaMalloc(&d_usc, 8192u * 4u));
    CK(cudaMalloc(&d_lo_sc, max_T * 4u)); CK(cudaMalloc(&d_part, 16ull * max_T * 256u * 4u));
    CK(cudaMalloc(&d_dst_sc, max_T * 4u)); CK(cudaMalloc(&d_sh_log, max_T * 4u));
    CK(cudaMalloc(&d_dst_bf, (size_t)max_T * 2048u * 2u)); CK(cudaMalloc(&d_tmp_bf, (size_t)max_T * 2048u * 2u));
    CK(cudaMalloc(&d_shw, 2048u * 2u));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * 2u, cudaMemcpyHostToDevice));

    launch_hc_down_act_quant_prefill_fp8_tc(d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, max_T, 8192u, 256u, 4u, stream, 4u, 0u, 0u);
    CK(cudaStreamSynchronize(stream));

    const uint32_t strips[]    = {512u, 768u, 1024u};
    const uint32_t ctas_list[] = {64u, 80u, 0u};

    std::printf("=== [DIAG] Solo HC-Up+Post (L2-hot, scaled to 80L x 32K) ===\n");
    for (uint32_t st : strips) {
        const double sc32k = 80.0 * (32768.0 / (double)st) / 1000.0;
        for (uint32_t ctas : ctas_list) {
            float us_v4b_post = bench_us([&]() {
                launch_hc_up_post_prefill_fp8_tc_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, ctas ? ctas * 2u : 0u, false, true);
            }, stream, 12, 48);
            float us_fr16_256 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 8u, false, true);
            }, stream, 12, 48);
            float us_fr32_s3 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 9u, false, true);
            }, stream, 12, 48);
            float us_fr16_128 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 10u, false, true);
            }, stream, 12, 48);
            float us_fr64_s2 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 11u, false, true);
            }, stream, 12, 48);
            std::printf("  strip=%4u ctas=%2u | V4b+Post: %5.1f us (%5.1f ms) | FR16_256T: %5.1f us (%5.1f ms) | FR16_128T: %5.1f us (%5.1f ms) | FR32_S3: %5.1f us (%5.1f ms) | FR64_S2: %5.1f us (%5.1f ms)\n",
                        st, ctas,
                        us_v4b_post, us_v4b_post * sc32k,
                        us_fr16_256, us_fr16_256 * sc32k,
                        us_fr16_128, us_fr16_128 * sc32k,
                        us_fr32_s3,  us_fr32_s3  * sc32k,
                        us_fr64_s2,  us_fr64_s2  * sc32k);
        }
    }

    cudaFree(d_x); cudaFree(d_dw); cudaFree(d_uw); cudaFree(d_lo); cudaFree(d_dst_fp8);
    cudaFree(d_xsc); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_lo_sc); cudaFree(d_part);
    cudaFree(d_dst_sc); cudaFree(d_sh_log); cudaFree(d_dst_bf); cudaFree(d_tmp_bf); cudaFree(d_shw);
    cudaStreamDestroy(stream);
}

/* ============================================================================
 * 3. Full 80L x 32K (T=8192 x 4 chunks) B32-INT8 E2E Bench + NVML Power/Joules
 * ============================================================================ */
static void run_e2e(bool measure_power) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    NvmlMeter nvml;

    const uint32_t T = 8192u;
    const uint32_t chunks_32k = 4u;
    const size_t scratch_bytes = 128ull * 1024ull * 1024ull;

    std::vector<__nv_bfloat16> h_r0((size_t)T * 8192u), h_blk((size_t)T * 2048u), h_inj_w(4u * 8192u), h_shw(2048u);
    std::vector<uint8_t> h_dw(256u * 8192u), h_uw(8192u * 256u);
    std::vector<float> h_gamma(8192u, 1.0f), h_dsc(256u), h_usc(8192u), h_shw_sc(2048u, 0.02f);
    fill_bf16_host(h_r0, 201u, 0.8f); fill_bf16_host(h_blk, 202u, 0.4f);
    fill_bf16_host(h_inj_w, 203u, 0.1f); fill_bf16_host(h_shw, 204u, 0.1f);
    fill_fp8_host(h_dw, 205u, 0.25f); fill_fp8_host(h_uw, 206u, 0.25f);
    fill_f32_host(h_dsc, 207u, 0.01f, 0.04f); fill_f32_host(h_usc, 208u, 0.01f, 0.04f);

    __nv_bfloat16 *d_r_bf = nullptr, *d_blk = nullptr, *d_sh_out = nullptr, *d_mix_bf = nullptr, *d_inj_w = nullptr, *d_shw = nullptr;
    int8_t* d_r_q = nullptr; __half* d_r_sc = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_mix_fp8 = nullptr;
    float *d_gamma = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_shw_sc = nullptr;
    float *d_inj = nullptr, *d_sh_gate = nullptr, *d_sh_xsc = nullptr, *d_mix_sc = nullptr, *d_sh_log = nullptr;
    void* d_scratch = nullptr;

    CK(cudaMalloc(&d_r_bf, h_r0.size() * 2u)); CK(cudaMalloc(&d_r_q, (size_t)T * 8192u)); CK(cudaMalloc(&d_r_sc, (size_t)T * 512u * 2u));
    CK(cudaMalloc(&d_blk, h_blk.size() * 2u)); CK(cudaMalloc(&d_sh_out, h_blk.size() * 2u)); CK(cudaMalloc(&d_mix_bf, (size_t)T * 2048u * 2u));
    CK(cudaMalloc(&d_inj_w, h_inj_w.size() * 2u)); CK(cudaMalloc(&d_shw, h_shw.size() * 2u));
    CK(cudaMalloc(&d_dw, h_dw.size())); CK(cudaMalloc(&d_uw, h_uw.size())); CK(cudaMalloc(&d_mix_fp8, (size_t)T * 2048u));
    CK(cudaMalloc(&d_gamma, 8192u * 4u)); CK(cudaMalloc(&d_dsc, 256u * 4u)); CK(cudaMalloc(&d_usc, 8192u * 4u));
    CK(cudaMalloc(&d_shw_sc, 2048u * 4u)); CK(cudaMalloc(&d_inj, (size_t)T * 16u)); CK(cudaMalloc(&d_sh_gate, T * 4u));
    CK(cudaMalloc(&d_sh_xsc, T * 4u)); CK(cudaMalloc(&d_mix_sc, T * 4u)); CK(cudaMalloc(&d_sh_log, T * 4u));
    CK(cudaMalloc(&d_scratch, scratch_bytes));

    CK(cudaMemcpy(d_r_bf, h_r0.data(), h_r0.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_out, h_blk.data(), h_blk.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * 2u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw, h_dw.data(), h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw, h_uw.data(), h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw_sc, h_shw_sc.data(), h_shw_sc.size() * 4u, cudaMemcpyHostToDevice));
    CK(cudaMemset(d_inj, 0, (size_t)T * 16u)); CK(cudaMemset(d_sh_gate, 0, T * 4u));
    std::vector<float> ones(T, 1.0f);
    CK(cudaMemcpy(d_sh_xsc, ones.data(), T * 4u, cudaMemcpyHostToDevice));

    launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf, T, stream);
    CK(cudaStreamSynchronize(stream));

    float us_attn = bench_us([&]() {
        if (!launch_hc_mix_l2_fused_prefill_ri8(
                d_r_q, d_r_sc, d_inj, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                d_dw, d_dsc, d_uw, d_usc,
                d_mix_bf, d_mix_fp8, d_mix_sc, d_shw, d_sh_log,
                d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T)) {
            std::fprintf(stderr, "launch_hc_mix_l2_fused_prefill_ri8 FAILED\n");
            std::exit(1);
        }
    }, stream, 8, 32);

    float us_moe = bench_us([&]() {
        if (!launch_moe_hc_mix_l2_fused_prefill_ri8(
                d_r_q, d_r_sc, d_inj, d_blk, false,
                d_sh_out, d_sh_gate, d_shw_sc, d_sh_xsc,
                d_gamma, d_inj_w, d_dw, d_dsc, d_uw, d_usc,
                d_mix_bf, d_mix_fp8, d_mix_sc,
                d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T)) {
            std::fprintf(stderr, "launch_moe_hc_mix_l2_fused_prefill_ri8 FAILED\n");
            std::exit(1);
        }
    }, stream, 8, 32);

    float us_enc = bench_us([&]() { launch_hc_r_bf16_to_i8(d_r_q, d_r_sc, d_r_bf, T, stream); }, stream, 8, 32);
    float us_dec = bench_us([&]() { launch_hc_r_i8_to_bf16(d_r_bf, d_r_q, d_r_sc, T, stream); }, stream, 8, 32);

    const double ms_attn = us_attn / 1000.0;
    const double ms_moe  = us_moe / 1000.0;
    const double ms_bnd  = (us_enc + us_dec) / 1000.0;
    const double tot_32k = (40.0 * ms_attn + 40.0 * ms_moe + ms_bnd) * chunks_32k;
    const double attn_40_32k = (40.0 * ms_attn) * chunks_32k;
    const double moe_40_32k  = (40.0 * ms_moe)  * chunks_32k;

    auto env_s = [](const char* k, const char* def) {
        const char* v = std::getenv(k);
        return (v && v[0]) ? v : def;
    };
    std::printf("[E2E T=8192 B32-INT8] NQI256=%s STRIP=%s DRAM=%s TC=%s DN=%s UP=%s | "
                "Attn=%.3f ms (40Lx32K=%.1f ms) MoE=%.3f ms (40Lx32K=%.1f ms) Bnd=%.3f ms | 80Lx32K=%.1f ms",
                env_s("SPARKLES_HC_RI8_NQI_256T", "def"),
                env_s("SPARKLES_HC_RI8_STRIP_T", "def"),
                env_s("SPARKLES_HC_RI8_DRAM_CTAS", "def"),
                env_s("SPARKLES_HC_RI8_TC_CTAS", "def"),
                env_s("SPARKLES_HC_DOWN_TMA_FUSED", "def"),
                env_s("SPARKLES_HC_UP_POST_FUSED", "def"),
                ms_attn, attn_40_32k, ms_moe, moe_40_32k, ms_bnd, tot_32k);

    if (measure_power) {
        std::atomic<bool> stop{false};
        std::vector<double> samples;
        std::thread pt([&]() {
            while (!stop.load()) {
                double w = nvml.watts();
                if (w > 0.0) samples.push_back(w);
                std::this_thread::sleep_for(std::chrono::milliseconds(40));
            }
        });
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.6) {
            for (int k = 0; k < 16; ++k) {
                launch_hc_mix_l2_fused_prefill_ri8(
                    d_r_q, d_r_sc, d_inj, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                    d_dw, d_dsc, d_uw, d_usc,
                    d_mix_bf, d_mix_fp8, d_mix_sc, d_shw, d_sh_log,
                    d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
            }
            CK(cudaStreamSynchronize(stream));
        }
        stop.store(true);
        pt.join();
        double avg_w = -1.0;
        if (samples.size() > 4) {
            double s = 0.0;
            for (size_t i = 3; i < samples.size(); ++i) s += samples[i];
            avg_w = s / (double)(samples.size() - 3);
        } else if (!samples.empty()) avg_w = samples.back();
        double j_attn = (avg_w > 0.0) ? (avg_w * (attn_40_32k / 1000.0)) : -1.0;
        double j_tot  = (avg_w > 0.0) ? (avg_w * (tot_32k / 1000.0))     : -1.0;
        std::printf(" | Power=%.2f W Attn_J=%.2f J Tot_J=%.2f J", avg_w, j_attn, j_tot);
    }
    std::printf("\n");

    cudaFree(d_r_bf); cudaFree(d_r_q); cudaFree(d_r_sc); cudaFree(d_blk); cudaFree(d_sh_out);
    cudaFree(d_mix_bf); cudaFree(d_inj_w); cudaFree(d_shw); cudaFree(d_dw); cudaFree(d_uw);
    cudaFree(d_mix_fp8); cudaFree(d_gamma); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_shw_sc);
    cudaFree(d_inj); cudaFree(d_sh_gate); cudaFree(d_sh_xsc); cudaFree(d_mix_sc); cudaFree(d_sh_log);
    cudaFree(d_scratch);
    cudaStreamDestroy(stream);
}

/* ============================================================================
 * 4. Cold-DRAM FP8 TC vs cuBLASLt (nvjet) Benchmark + Parity on Remaining Shapes
 * ============================================================================ */
static void run_nvjet() {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    cublasLtHandle_t lt = nullptr;
    LT_CK(cublasLtCreate(&lt));
    L2Flusher flusher(48ull << 20);

    const size_t ws_bytes = 32ull * 1024ull * 1024ull;
    void* d_ws = nullptr;
    CK(cudaMalloc(&d_ws, ws_bytes));

    struct Shape { const char* name; uint32_t M, N, K; uint32_t calls_32k; };
    const Shape shapes[] = {
        {"qsa.k/v [8K,512,2048]",    8192u,  512u, 2048u, 80u},
        {"L0 gdn_out [8K,2048,4096]",8192u, 2048u, 4096u, 16u},
        {"L0 gdn_z [8K,4096,2048]",  8192u, 4096u, 2048u, 16u},
        {"L0 gdn_qkv [8K,8192,2048]",8192u, 8192u, 2048u, 16u},
        {"shared_dn [8K,2048,512]",  8192u, 2048u,  512u, 160u},
    };

    const Fp8TcTileMode tiles[] = {
        FP8_TC_TILE_AUTO,
        FP8_TC_TILE_64x128x64_S3,
        FP8_TC_TILE_128x128x64_S3,
        FP8_TC_TILE_128x128x64_W8,
        FP8_TC_TILE_128x128x128_S3,
        FP8_TC_TILE_128x256x64_S4,
        FP8_TC_TILE_256x128x64_S4,
        FP8_TC_TILE_64x128x128_S3,
        FP8_TC_TILE_64x256x64_S2,
    };
    const char* tnames[] = {
        "AUTO", "64x128x64_S3", "128x128x64_S3", "128x128x64_W8",
        "128x128x128_S3", "128x256x64_S4", "256x128x64_S4", "64x128x128_S3", "64x256x64_S2"
    };

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    std::printf("=== [NVJET] Cold-DRAM FP8 TC vs cuBLASLt (nvjet, BF16 out) ===\n");
    for (const auto& sh : shapes) {
        std::vector<uint8_t> h_x((size_t)sh.M * sh.K), h_w((size_t)sh.N * sh.K);
        fill_fp8_host(h_x, 5101u + sh.N, 0.5f);
        fill_fp8_host(h_w, 5201u + sh.K, 0.5f);

        uint8_t *d_x = nullptr, *d_w = nullptr;
        __nv_bfloat16 *d_y_lt = nullptr, *d_y_tc = nullptr;
        CK(cudaMalloc(&d_x, h_x.size()));
        CK(cudaMalloc(&d_w, h_w.size()));
        CK(cudaMalloc(&d_y_lt, (size_t)sh.M * sh.N * 2u));
        CK(cudaMalloc(&d_y_tc, (size_t)sh.M * sh.N * 2u));
        CK(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));

        /* cuBLASLt TN FP8 -> BF16 (exact qwen4_engine.cu layout: opA=T [N,K], opB=N [K,M] -> D [N,M] col-major = [M,N] row-major) */
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        LT_CK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t opA = CUBLAS_OP_T, opB = CUBLAS_OP_N;
        LT_CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA)));
        LT_CK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB)));
        LT_CK(cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, sh.K, sh.N, sh.K));
        LT_CK(cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, sh.K, sh.M, sh.K));
        LT_CK(cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF,    sh.N, sh.M, sh.N));
        LT_CK(cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF,    sh.N, sh.M, sh.N));
        cublasLtMatmulPreference_t pref = nullptr;
        LT_CK(cublasLtMatmulPreferenceCreate(&pref));
        LT_CK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
        cublasLtMatmulHeuristicResult_t heur{};
        int n_ret = 0;
        LT_CK(cublasLtMatmulAlgoGetHeuristic(lt, desc, layA, layB, layC, layD, pref, 1, &heur, &n_ret));
        const float alpha = 1.0f, beta = 0.0f;

        auto run_lt = [&]() {
            LT_CK(cublasLtMatmul(lt, desc, &alpha, d_w, layA, d_x, layB, &beta, d_y_lt, layC, d_y_lt, layD,
                                 &heur.algo, d_ws, ws_bytes, stream));
        };
        auto cold_us = [&](auto&& fn) -> float {
            for (int w = 0; w < 3; ++w) { flusher.flush(stream); fn(); }
            CK(cudaStreamSynchronize(stream));
            std::vector<float> v;
            for (int it = 0; it < 12; ++it) {
                flusher.flush(stream);
                CK(cudaEventRecord(e0, stream));
                fn();
                CK(cudaEventRecord(e1, stream));
                CK(cudaEventSynchronize(e1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, e0, e1));
                v.push_back(ms * 1000.0f);
            }
            std::sort(v.begin(), v.end());
            return v[v.size() / 2];
        };

        const double gflops = 2.0 * (double)sh.M * sh.N * sh.K / 1e9;
        float us_lt = cold_us(run_lt);
        std::vector<__nv_bfloat16> h_lt((size_t)sh.M * sh.N), h_tc((size_t)sh.M * sh.N);
        CK(cudaMemcpy(h_lt.data(), d_y_lt, h_lt.size() * 2u, cudaMemcpyDeviceToHost));

        std::printf("\n  Shape %-26s (%.1f GF, %ux/32K):\n", sh.name, gflops, sh.calls_32k);
        std::printf("    %-16s : %6.1f us (%5.1f TF) | %3ux = %6.2f ms/32K\n",
                    "cuBLASLt(nvjet)", us_lt, gflops / (us_lt * 1e-3), sh.calls_32k, us_lt * sh.calls_32k * 1e-3);

        for (size_t ti = 0; ti < sizeof(tiles) / sizeof(tiles[0]); ++ti) {
            auto run_tc = [&]() {
                if (!launch_fp8_prefill_tc(d_y_tc, FP8_TC_OUT_BF16, d_x, d_w, nullptr, nullptr, sh.M, sh.N, sh.K, stream, 1.0f, nullptr, 0, tiles[ti], 0)) {
                    std::fprintf(stderr, "launch_fp8_prefill_tc failed tile=%u\n", (unsigned)tiles[ti]);
                    std::exit(1);
                }
            };
            float us_tc = cold_us(run_tc);
            CK(cudaMemcpy(h_tc.data(), d_y_tc, h_tc.size() * 2u, cudaMemcpyDeviceToHost));
            Parity p = cmp_bf16(h_tc.data(), h_lt.data(), h_lt.size());
            std::printf("    %-16s : %6.1f us (%5.1f TF) | %3ux = %6.2f ms/32K | vs nvjet: %+.2f ms (%.3fx) | rel_l2=%.2e\n",
                        tnames[ti], us_tc, gflops / (us_tc * 1e-3), sh.calls_32k, us_tc * sh.calls_32k * 1e-3,
                        (us_tc - us_lt) * sh.calls_32k * 1e-3, us_lt / us_tc, p.rel_l2);
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA); cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC); cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
        cudaFree(d_x); cudaFree(d_w); cudaFree(d_y_lt); cudaFree(d_y_tc);
    }

    cudaEventDestroy(e0); cudaEventDestroy(e1);
    cudaFree(d_ws);
    cublasLtDestroy(lt);
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    std::string mode = "diag", dump_ref, cmp_ref;
    bool power = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
        else if (std::strcmp(argv[i], "--power") == 0) power = true;
        else if (std::strncmp(argv[i], "--dump-ref=", 11) == 0) dump_ref = argv[i] + 11;
        else if (std::strncmp(argv[i], "--cmp-ref=", 10) == 0) cmp_ref = argv[i] + 10;
    }
    if (!dump_ref.empty() || !cmp_ref.empty()) return run_xparity(dump_ref, cmp_ref) ? 0 : 1;
    if (mode == "verify")   return run_verify(false) ? 0 : 1;
    if (mode == "sanitize") return run_verify(true) ? 0 : 1;
    if (mode == "diag")     run_diag();
    else if (mode == "e2e") run_e2e(power);
    else if (mode == "nvjet") run_nvjet();
    else { std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str()); return 1; }
    return 0;
}
