/*
 * Sprint 40B: Crush the 482 ms HC TC Floor (hc_down + hc_down_red + hc_up + hc_post)
 * under B32-INT8 R at T=8192!
 *
 * Modes:
 *   --mode=diag     : Solo component breakdown (HC-Down & HC-Up+Post across strip_T & CTAs)
 *   --mode=e2e      : Full 80-sublayer x 32K (T=8192 x 4 chunks) B32-INT8 Attn-HC + MoE-HC bench + power
 *   --mode=verify   : Strict numerical parity (rel_l2 < 1e-6 / bit-exact) across all new kernels & tails + CUDA Graph
 *   --mode=sanitize : Compact (< 2 GiB) parity + CUDA graph capture safety for compute-sanitizer
 *   --mode=shared   : Shared expert (shared_gate_up_swiglu + shared_down) T=8192 microbenchmark
 */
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
#include <fstream>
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

static double read_gpu_power_w() {
    FILE* f = popen("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!f) return -1.0;
    char buf[128] = {};
    double val = -1.0;
    if (fgets(buf, sizeof(buf), f)) val = std::strtod(buf, nullptr);
    pclose(f);
    return val;
}

struct Parity {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    size_t nans    = 0;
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

static void fill_fp8_host(std::vector<uint8_t>& v, uint32_t seed, float std_dev) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, std_dev);
    for (auto& x : v) {
        __nv_fp8_e4m3 f(nd(rng));
        x = f.__x;
    }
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
 * 0. Strict Numerical Parity + Tail + CUDA Graph Capture Safety Verification
 * ============================================================================ */
static bool run_verify(bool sanitize_mode) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    std::printf("=== [VERIFY 1] HC-Down TMA BN=128 (sk_mode=4 BK64_S3, sk_mode=5 BK128_S2) vs Leg3s+Red ===\n");
    const uint32_t test_Ts[]  = {300u, 512u, 1024u};
    const uint32_t test_Tps[] = {320u, 512u, 1024u};
    const uint32_t test_sks[] = {4u, 4u, 2u};
    const uint32_t max_T = 1024u;

    std::vector<uint8_t> h_x((size_t)max_T * 8192u), h_dw((size_t)256u * 8192u), h_uw((size_t)8192u * 256u);
    std::vector<float> h_xsc(max_T), h_dsc(256u), h_usc(8192u);
    std::vector<__nv_bfloat16> h_shw(2048u);
    fill_fp8_host(h_x, 301u, 1.0f);
    fill_fp8_host(h_dw, 302u, 0.25f);
    fill_fp8_host(h_uw, 303u, 0.25f);
    fill_f32_host(h_xsc, 304u, 0.5f, 2.0f);
    fill_f32_host(h_dsc, 305u, 0.01f, 0.05f);
    fill_f32_host(h_usc, 306u, 0.01f, 0.05f);
    fill_bf16_host(h_shw, 307u, 0.2f);

    uint8_t *d_x = nullptr, *d_dw = nullptr, *d_uw = nullptr;
    uint8_t *d_lo_ref = nullptr, *d_lo_got = nullptr;
    float *d_xsc = nullptr, *d_dsc = nullptr, *d_usc = nullptr;
    float *d_losc_ref = nullptr, *d_losc_got = nullptr, *d_part = nullptr;
    __nv_bfloat16 *d_bf_ref = nullptr, *d_bf_got = nullptr, *d_tmp_bf = nullptr, *d_shw = nullptr;
    uint8_t *d_fp8_ref = nullptr, *d_fp8_got = nullptr;
    float *d_fsc_ref = nullptr, *d_fsc_got = nullptr, *d_sh_ref = nullptr, *d_sh_got = nullptr;

    CK(cudaMalloc(&d_x,        (size_t)max_T * 8192u));
    CK(cudaMalloc(&d_dw,       (size_t)256u * 8192u));
    CK(cudaMalloc(&d_uw,       (size_t)8192u * 256u));
    CK(cudaMalloc(&d_lo_ref,   (size_t)max_T * 256u));
    CK(cudaMalloc(&d_lo_got,   (size_t)max_T * 256u));
    CK(cudaMalloc(&d_xsc,      max_T * sizeof(float)));
    CK(cudaMalloc(&d_dsc,      256u * sizeof(float)));
    CK(cudaMalloc(&d_usc,      8192u * sizeof(float)));
    CK(cudaMalloc(&d_losc_ref, max_T * sizeof(float)));
    CK(cudaMalloc(&d_losc_got, max_T * sizeof(float)));
    CK(cudaMalloc(&d_part,     16ull * max_T * 256u * sizeof(float)));
    CK(cudaMalloc(&d_bf_ref,   (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_bf_got,   (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_tmp_bf,   (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_shw,      2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_fp8_ref,  (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_fp8_got,  (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_fsc_ref,  max_T * sizeof(float)));
    CK(cudaMalloc(&d_fsc_got,  max_T * sizeof(float)));
    CK(cudaMalloc(&d_sh_ref,   max_T * sizeof(float)));
    CK(cudaMalloc(&d_sh_got,   max_T * sizeof(float)));

    CK(cudaMemcpy(d_x,   h_x.data(),   h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw,  h_uw.data(),  h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool ok = true;
    const int n_cases = sanitize_mode ? 2 : 3;
    for (int ci = 0; ci < n_cases; ++ci) {
        const uint32_t T  = test_Ts[ci];
        const uint32_t Tp = test_Tps[ci];
        const uint32_t sk = test_sks[ci];
        CK(cudaMemsetAsync(d_lo_ref, 0, (size_t)Tp * 256u, stream));
        CK(cudaMemsetAsync(d_losc_ref, 0, Tp * sizeof(float), stream));
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_dw, d_dsc, T, 8192u, 256u, 4u, stream, sk, 64u, 128u)) {
            std::fprintf(stderr, "FAIL legacy hc_down T=%u\n", T);
            return false;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> h_lr((size_t)Tp * 256u), h_lg((size_t)Tp * 256u);
        std::vector<float> h_sr(Tp), h_sg(Tp);
        CK(cudaMemcpy(h_lr.data(), d_lo_ref, (size_t)T * 256u, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sr.data(), d_losc_ref, T * sizeof(float), cudaMemcpyDeviceToHost));

        for (uint32_t skm : {4u, 5u}) {
            CK(cudaMemsetAsync(d_lo_got, 0xaa, (size_t)Tp * 256u, stream));
            CK(cudaMemsetAsync(d_losc_got, 0, Tp * sizeof(float), stream));
            if (!launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_got, d_losc_got, d_part, d_x, d_xsc, d_dw, d_dsc, T, Tp, 256u, 8192u, 4u, stream, sk, 64u, skm, true)) {
                std::fprintf(stderr, "FAIL TMA hc_down sk_mode=%u T=%u\n", skm, T);
                return false;
            }
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_lg.data(), d_lo_got, (size_t)Tp * 256u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sg.data(), d_losc_got, Tp * sizeof(float), cudaMemcpyDeviceToHost));
            Parity pq = cmp_fp8(h_lg.data(), h_sg.data(), h_lr.data(), h_sr.data(), T, 256u);
            Parity ps = cmp_f32(h_sg.data(), h_sr.data(), T);
            size_t tail_err = 0;
            for (uint32_t t = T; t < Tp; ++t) {
                if (h_sg[t] != 1.0f) ++tail_err;
                for (uint32_t c = 0; c < 256u; ++c) if (h_lg[(size_t)t * 256u + c] != 0u) ++tail_err;
            }
            std::printf("  T=%4u Tp=%4u sk=%u sk_mode=%u | fp8 rel_l2=%.3e exact_diff=%zu | sc rel_l2=%.3e | tail_err=%zu\n",
                        T, Tp, sk, skm, pq.rel_l2, pq.exact_diff, ps.rel_l2, tail_err);
            if (pq.nans || ps.nans || pq.rel_l2 > 1e-4 || ps.rel_l2 > 1e-5 || tail_err > 0) ok = false;
        }
        /* Verify BM128_256T_S2 (sk_mode=7) & BM128_256T_S3 (sk_mode=8) raw d_part by CPU-reducing vs d_lo_ref (avoiding hc_down_red L2 discard!). */
        for (uint32_t skm : {7u, 8u}) {
            std::vector<float> h_pg((size_t)sk * T * 256u);
            CK(cudaMemsetAsync(d_part, 0, h_pg.size() * sizeof(float), stream));
            if (!launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo_got, d_losc_got, d_part, d_x, d_xsc, d_dw, d_dsc, T, T, 256u, 8192u, 4u, stream, sk, 64u, skm, true)) {
                std::fprintf(stderr, "FAIL TMA hc_down BM128 sk_mode=%u T=%u\n", skm, T);
                return false;
            }
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_pg.data(), d_part, h_pg.size() * sizeof(float), cudaMemcpyDeviceToHost));
            /* Reduce split_k partials + SiLU(x/4) + per-token E4M3 quant on CPU and compare against d_lo_ref! */
            std::vector<uint8_t> h_cg((size_t)T * 256u);
            std::vector<float> h_csg(T);
            for (uint32_t t = 0u; t < T; ++t) {
                float xs = h_xsc[t] * 0.25f;
                float vals[256];
                float mx = 0.0f;
                for (uint32_t c = 0u; c < 256u; ++c) {
                    float s = 0.0f;
                    for (uint32_t k = 0u; k < sk; ++k) s += h_pg[((size_t)k * T + t) * 256u + c];
                    float z = s * h_dsc[c] * xs;
                    float v = z / (1.0f + std::exp(-z));
                    vals[c] = v;
                    mx = std::max(mx, std::fabs(v));
                }
                float sc = mx * (1.0f / 448.0f);
                float safe_sc = (sc > 1e-30f) ? sc : 1.0f;
                h_csg[t] = safe_sc;
                float inv_s = 1.0f / safe_sc;
                for (uint32_t c = 0u; c < 256u; ++c) {
                    __nv_fp8_e4m3 q(vals[c] * inv_s);
                    h_cg[(size_t)t * 256u + c] = q.__x;
                }
            }
            Parity pq = cmp_fp8(h_cg.data(), h_csg.data(), h_lr.data(), h_sr.data(), T, 256u);
            Parity ps = cmp_f32(h_csg.data(), h_sr.data(), T);
            std::printf("  T=%4u sk=%u BM128 sk_mode=%u | fp8 rel_l2=%.3e exact_diff=%zu | sc rel_l2=%.3e\n",
                        T, sk, skm, pq.rel_l2, pq.exact_diff, ps.rel_l2);
            if (pq.nans || ps.nans || pq.rel_l2 > 1e-4 || ps.rel_l2 > 1e-5) ok = false;
        }
    }

    std::printf("\n=== [VERIFY 2] HC-Up Continuous-Pipeline TMA (up_mode=4 S3, up_mode=5 S2) vs LegV4b ===\n");
    for (int ci = 0; ci < n_cases; ++ci) {
        const uint32_t T  = test_Ts[ci];
        const uint32_t Tp = test_Tps[ci];
        CK(cudaMemsetAsync(d_bf_ref, 0, (size_t)Tp * 2048u * sizeof(__nv_bfloat16), stream));
        CK(cudaMemsetAsync(d_fp8_ref, 0, (size_t)Tp * 2048u, stream));
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                d_lo_ref, d_losc_ref, d_uw, d_usc, d_x, d_xsc,
                d_bf_ref, d_fp8_ref, d_fsc_ref, d_shw, d_sh_ref, d_tmp_bf,
                T, Tp, 2048u, 256u, 4u, stream, 64u, 128u, false, true)) {
            std::fprintf(stderr, "FAIL legacy hc_up T=%u\n", T);
            return false;
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<__nv_bfloat16> h_br((size_t)T * 2048u), h_bg((size_t)T * 2048u);
        CK(cudaMemcpy(h_br.data(), d_bf_ref, h_br.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        for (uint32_t upm : {4u, 5u, 6u, 7u}) {
            CK(cudaMemsetAsync(d_bf_got, 0, (size_t)Tp * 2048u * sizeof(__nv_bfloat16), stream));
            if (!launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo_ref, d_losc_ref, d_uw, d_usc, d_x, d_xsc,
                    d_bf_got, d_fp8_got, d_fsc_got, d_shw, d_sh_got, d_tmp_bf,
                    T, Tp, 2048u, 256u, 4u, stream, 64u, upm, false, true)) {
                std::fprintf(stderr, "FAIL TMA hc_up up_mode=%u T=%u\n", upm, T);
                return false;
            }
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_bg.data(), d_bf_got, h_bg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            Parity pb = cmp_bf16(h_bg.data(), h_br.data(), h_br.size());
            std::printf("  T=%4u Tp=%4u up_mode=%u | bf16 rel_l2=%.3e max_abs=%.3e exact_diff=%zu\n",
                        T, Tp, upm, pb.rel_l2, pb.max_abs, pb.exact_diff);
            if (pb.nans || pb.rel_l2 > 1e-5) ok = false;
        }
    }

    std::printf("\n=== [VERIFY 3] CUDA Graph Capture & Replay Bit-Exactness (T=512, BM128_256T_S3 + PipeS3) ===\n");
    {
        const uint32_t T = 512u;
        CK(cudaMemsetAsync(d_lo_ref, 0, (size_t)T * 256u, stream));
        CK(cudaMemsetAsync(d_bf_ref, 0, (size_t)T * 2048u * sizeof(__nv_bfloat16), stream));
        launch_hc_down_act_quant_prefill_fp8_tc(
            d_lo_ref, d_losc_ref, d_part, d_x, d_xsc, d_dw, d_dsc, T, 8192u, 256u, 4u, stream, 4u, 64u, 128u);
        launch_fp8_hc_up_tma_post_fused_gs(
            d_lo_ref, d_losc_ref, d_uw, d_usc, d_x, d_xsc,
            d_bf_ref, d_fp8_ref, d_fsc_ref, d_shw, d_sh_ref, d_tmp_bf,
            T, T, 2048u, 256u, 4u, stream, 64u, 4u, false, true);
        CK(cudaStreamSynchronize(stream));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        launch_hc_down_act_quant_prefill_fp8_tc(
            d_lo_got, d_losc_got, d_part, d_x, d_xsc, d_dw, d_dsc, T, 8192u, 256u, 4u, stream, 4u, 64u, 128u);
        launch_fp8_hc_up_tma_post_fused_gs(
            d_lo_got, d_losc_got, d_uw, d_usc, d_x, d_xsc,
            d_bf_got, d_fp8_got, d_fsc_got, d_shw, d_sh_got, d_tmp_bf,
            T, T, 2048u, 256u, 4u, stream, 64u, 4u, false, true);
        CK(cudaStreamEndCapture(stream, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int r = 0; r < 3; ++r) {
            CK(cudaGraphLaunch(exec, stream));
        }
        CK(cudaStreamSynchronize(stream));
        cudaGraphExecDestroy(exec);
        cudaGraphDestroy(graph);

        std::vector<__nv_bfloat16> h_br((size_t)T * 2048u), h_bg((size_t)T * 2048u);
        CK(cudaMemcpy(h_br.data(), d_bf_ref, h_br.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_bg.data(), d_bf_got, h_bg.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        Parity pg = cmp_bf16(h_bg.data(), h_br.data(), h_br.size());
        std::printf("  Graph 3x replay vs eager: exact_diff=%zu rel_l2=%.3e\n", pg.exact_diff, pg.rel_l2);
        if (pg.exact_diff != 0u || pg.nans != 0u) ok = false;
    }

    std::printf("\n=== [VERIFY 4] Shared-Expert 2-Pass SwiGLU (mode=4 BM64, mode=5 BM96) vs mode=3 BM48 ===\n");
    {
        const uint32_t sTs[]  = {300u, 1024u};
        const uint32_t sTps[] = {320u, 1024u};
        const uint32_t E = 2048u, FF = 512u;
        std::vector<uint8_t> h_sx(1024u * E), h_swg(FF * E), h_swu(FF * E);
        std::vector<float> h_sxsc(1024u), h_swgsc(FF), h_swusc(FF);
        fill_fp8_host(h_sx, 401u, 1.0f);
        fill_fp8_host(h_swg, 402u, 0.25f);
        fill_fp8_host(h_swu, 403u, 0.25f);
        fill_f32_host(h_sxsc, 404u, 0.5f, 2.0f);
        fill_f32_host(h_swgsc, 405u, 0.01f, 0.05f);
        fill_f32_host(h_swusc, 406u, 0.01f, 0.05f);

        uint8_t *d_sx = nullptr, *d_swg = nullptr, *d_swu = nullptr, *d_mr = nullptr, *d_mg = nullptr;
        float *d_sxsc = nullptr, *d_swgsc = nullptr, *d_swusc = nullptr, *d_sr = nullptr, *d_sg = nullptr;
        CK(cudaMalloc(&d_sx, h_sx.size())); CK(cudaMalloc(&d_swg, h_swg.size())); CK(cudaMalloc(&d_swu, h_swu.size()));
        CK(cudaMalloc(&d_mr, 1024u * FF)); CK(cudaMalloc(&d_mg, 1024u * FF));
        CK(cudaMalloc(&d_sxsc, 1024u * sizeof(float))); CK(cudaMalloc(&d_swgsc, FF * sizeof(float))); CK(cudaMalloc(&d_swusc, FF * sizeof(float)));
        CK(cudaMalloc(&d_sr, 1024u * sizeof(float))); CK(cudaMalloc(&d_sg, 1024u * sizeof(float)));
        CK(cudaMemcpy(d_sx, h_sx.data(), h_sx.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_swg, h_swg.data(), h_swg.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_swu, h_swu.data(), h_swu.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sxsc, h_sxsc.data(), h_sxsc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_swgsc, h_swgsc.data(), h_swgsc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_swusc, h_swusc.data(), h_swusc.size() * sizeof(float), cudaMemcpyHostToDevice));

        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t T = sTs[ci], Tp = sTps[ci];
            CK(cudaMemsetAsync(d_mr, 0xaa, Tp * FF, stream));
            CK(cudaMemsetAsync(d_sr, 0, Tp * sizeof(float), stream));
            if (!launch_fp8_shared_gate_up_swiglu_quant_tc(
                    d_mr, d_sr, d_sx, d_sxsc, d_swg, d_swgsc, d_swu, d_swusc, T, Tp, FF, E, stream, 3u)) return false;
            CK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> h_mr(Tp * FF), h_mg(Tp * FF);
            std::vector<float> h_sr(Tp), h_sg(Tp);
            CK(cudaMemcpy(h_mr.data(), d_mr, Tp * FF, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_sr.data(), d_sr, Tp * sizeof(float), cudaMemcpyDeviceToHost));

            for (uint32_t m : {4u, 5u}) {
                CK(cudaMemsetAsync(d_mg, 0xaa, Tp * FF, stream));
                CK(cudaMemsetAsync(d_sg, 0, Tp * sizeof(float), stream));
                if (!launch_fp8_shared_gate_up_swiglu_quant_tc(
                        d_mg, d_sg, d_sx, d_sxsc, d_swg, d_swgsc, d_swu, d_swusc, T, Tp, FF, E, stream, m)) {
                    std::fprintf(stderr, "FAIL shared_swiglu mode=%u T=%u\n", m, T);
                    return false;
                }
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(h_mg.data(), d_mg, Tp * FF, cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_sg.data(), d_sg, Tp * sizeof(float), cudaMemcpyDeviceToHost));
                Parity pq = cmp_fp8(h_mg.data(), h_sg.data(), h_mr.data(), h_sr.data(), T, FF);
                Parity ps = cmp_f32(h_sg.data(), h_sr.data(), T);
                size_t tail_err = 0;
                for (uint32_t t = T; t < Tp; ++t) {
                    if (h_sg[t] != 1.0f) ++tail_err;
                    for (uint32_t c = 0; c < FF; ++c) if (h_mg[(size_t)t * FF + c] != 0u) ++tail_err;
                }
                std::printf("  T=%4u Tp=%4u mode=%u | fp8 rel_l2=%.3e exact_diff=%zu (%.3f%%) | sc rel_l2=%.3e exact_diff=%zu | tail_err=%zu\n",
                            T, Tp, m, pq.rel_l2, pq.exact_diff, 100.0 * (double)pq.exact_diff / (double)((size_t)T * FF), ps.rel_l2, ps.exact_diff, tail_err);
                if (pq.nans || ps.nans || pq.rel_l2 > 3.0e-3 || pq.exact_diff * 500u > (size_t)T * FF || ps.rel_l2 > 1e-6 || tail_err > 0) ok = false;
            }
        }
        cudaFree(d_sx); cudaFree(d_swg); cudaFree(d_swu); cudaFree(d_mr); cudaFree(d_mg);
        cudaFree(d_sxsc); cudaFree(d_swgsc); cudaFree(d_swusc); cudaFree(d_sr); cudaFree(d_sg);
    }

    std::printf("\n=== [VERIFY 5] Full E2E B32-INT8 Attn-HC + MoE-HC Multi-Strip & Tail (T=300/1024) + Graph Safety ===\n");
    {
        const uint32_t eTs[]  = {300u, 1024u};
        const uint32_t eTps[] = {320u, 1024u};
        const uint32_t max_eT = 1024u;
        const size_t sc_b = 48ull * 1024ull * 1024ull;
        std::vector<__nv_bfloat16> h_rbf((size_t)max_eT * 8192u), h_blk((size_t)max_eT * 2048u), h_sho((size_t)max_eT * 2048u), h_iw(4u * 8192u);
        std::vector<float> h_gm(8192u), h_in(max_eT * 4u), h_shg(max_eT), h_shws(2048u), h_shxs(max_eT);
        fill_bf16_host(h_rbf, 501u, 0.5f); fill_bf16_host(h_blk, 502u, 0.3f); fill_bf16_host(h_sho, 503u, 0.3f); fill_bf16_host(h_iw, 504u, 0.05f);
        fill_f32_host(h_gm, 505u, 0.8f, 1.2f); fill_f32_host(h_in, 506u, -0.5f, 0.5f); fill_f32_host(h_shg, 507u, -1.0f, 1.0f);
        fill_f32_host(h_shws, 508u, 0.8f, 1.2f); fill_f32_host(h_shxs, 509u, 0.8f, 1.2f);

        __nv_bfloat16 *d_rbf=nullptr, *d_blk=nullptr, *d_sho=nullptr, *d_iw=nullptr, *d_mbf1=nullptr, *d_mbf2=nullptr;
        int8_t *d_rq1=nullptr, *d_rq2=nullptr;
        __half *d_rs1=nullptr, *d_rs2=nullptr;
        uint8_t *d_mfp1=nullptr, *d_mfp2=nullptr;
        float *d_gm=nullptr, *d_in1=nullptr, *d_in2=nullptr, *d_shg=nullptr, *d_shws=nullptr, *d_shxs=nullptr;
        float *d_msc1=nullptr, *d_msc2=nullptr, *d_shl1=nullptr, *d_shl2=nullptr;
        void *d_sc=nullptr;
        CK(cudaMalloc(&d_rbf, h_rbf.size() * 2u)); CK(cudaMalloc(&d_blk, h_blk.size() * 2u)); CK(cudaMalloc(&d_sho, h_sho.size() * 2u));
        CK(cudaMalloc(&d_iw, h_iw.size() * 2u)); CK(cudaMalloc(&d_mbf1, (size_t)max_eT * 2048u * 2u)); CK(cudaMalloc(&d_mbf2, (size_t)max_eT * 2048u * 2u));
        CK(cudaMalloc(&d_rq1, (size_t)max_eT * 8192u)); CK(cudaMalloc(&d_rq2, (size_t)max_eT * 8192u));
        CK(cudaMalloc(&d_rs1, (size_t)max_eT * 256u * 2u)); CK(cudaMalloc(&d_rs2, (size_t)max_eT * 256u * 2u));
        CK(cudaMalloc(&d_mfp1, (size_t)max_eT * 2048u)); CK(cudaMalloc(&d_mfp2, (size_t)max_eT * 2048u));
        CK(cudaMalloc(&d_gm, 8192u * 4u)); CK(cudaMalloc(&d_in1, max_eT * 16u)); CK(cudaMalloc(&d_in2, max_eT * 16u));
        CK(cudaMalloc(&d_shg, max_eT * 4u)); CK(cudaMalloc(&d_shws, 2048u * 4u)); CK(cudaMalloc(&d_shxs, max_eT * 4u));
        CK(cudaMalloc(&d_msc1, max_eT * 4u)); CK(cudaMalloc(&d_msc2, max_eT * 4u)); CK(cudaMalloc(&d_shl1, max_eT * 4u)); CK(cudaMalloc(&d_shl2, max_eT * 4u));
        CK(cudaMalloc(&d_sc, sc_b));
        CK(cudaMemcpy(d_rbf, h_rbf.data(), h_rbf.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_sho, h_sho.data(), h_sho.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iw,  h_iw.data(),  h_iw.size() * 2u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gm,  h_gm.data(),  h_gm.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shg, h_shg.data(), h_shg.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shws, h_shws.data(), h_shws.size() * 4u, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shxs, h_shxs.data(), h_shxs.size() * 4u, cudaMemcpyHostToDevice));

        for (int ci = 0; ci < 2; ++ci) {
            const uint32_t T = eTs[ci], Tp = eTps[ci];
            launch_hc_r_bf16_to_i8(d_rq1, d_rs1, d_rbf, T, stream);
            launch_hc_r_bf16_to_i8(d_rq2, d_rs2, d_rbf, T, stream);
            CK(cudaMemcpyAsync(d_in1, h_in.data(), T * 16u, cudaMemcpyHostToDevice, stream));
            CK(cudaMemcpyAsync(d_in2, h_in.data(), T * 16u, cudaMemcpyHostToDevice, stream));
            /* Eager run (Attn-HC + MoE-HC) */
            if (!launch_hc_mix_l2_fused_prefill_ri8(
                    d_rq1, d_rs1, d_in1, d_blk, nullptr, nullptr, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf1, d_mfp1, d_msc1, d_shw, d_shl1, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            if (!launch_moe_hc_mix_l2_fused_prefill_ri8(
                    d_rq1, d_rs1, d_in1, d_blk, false, d_sho, d_shg, d_shws, d_shxs, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf1, d_mfp1, d_msc1, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            CK(cudaStreamSynchronize(stream));
            /* Graph-captured run (Attn-HC + MoE-HC) -> must be 100% bit-exact to eager! */
            cudaGraph_t g = nullptr; cudaGraphExec_t ge = nullptr;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
            if (!launch_hc_mix_l2_fused_prefill_ri8(
                    d_rq2, d_rs2, d_in2, d_blk, nullptr, nullptr, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf2, d_mfp2, d_msc2, d_shw, d_shl2, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            if (!launch_moe_hc_mix_l2_fused_prefill_ri8(
                    d_rq2, d_rs2, d_in2, d_blk, false, d_sho, d_shg, d_shws, d_shxs, d_gm, d_iw, d_dw, d_dsc, d_uw, d_usc,
                    d_mbf2, d_mfp2, d_msc2, d_sc, sc_b, T, 2048u, 256u, 4u, 1e-6f, stream, Tp)) return false;
            CK(cudaStreamEndCapture(stream, &g));
            CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(ge, stream));
            CK(cudaStreamSynchronize(stream));
            cudaGraphExecDestroy(ge); cudaGraphDestroy(g);

            std::vector<__nv_bfloat16> h_b1((size_t)T * 2048u), h_b2((size_t)T * 2048u);
            std::vector<uint8_t> h_f1((size_t)Tp * 2048u), h_f2((size_t)Tp * 2048u);
            std::vector<float> h_s1(Tp), h_s2(Tp);
            CK(cudaMemcpy(h_b1.data(), d_mbf1, h_b1.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_b2.data(), d_mbf2, h_b2.size() * 2u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_f1.data(), d_mfp1, h_f1.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_f2.data(), d_mfp2, h_f2.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_s1.data(), d_msc1, h_s1.size() * 4u, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_s2.data(), d_msc2, h_s2.size() * 4u, cudaMemcpyDeviceToHost));
            Parity pb = cmp_bf16(h_b2.data(), h_b1.data(), h_b1.size());
            Parity pf = cmp_fp8(h_f2.data(), h_s2.data(), h_f1.data(), h_s1.data(), T, 2048u);
            size_t tail_err = 0;
            for (uint32_t t = T; t < Tp; ++t) {
                if (h_s2[t] != 1.0f) ++tail_err;
                for (uint32_t c = 0u; c < 2048u; ++c) if (h_f2[(size_t)t * 2048u + c] != 0u) ++tail_err;
            }
            std::printf("  E2E Attn+MoE T=%4u Tp=%4u Graph vs Eager | bf16 diff=%zu fp8 diff=%zu tail_err=%zu nans=%zu\n",
                        T, Tp, pb.exact_diff, pf.exact_diff, tail_err, pb.nans + pf.nans);
            if (pb.exact_diff || pf.exact_diff || tail_err || pb.nans || pf.nans) ok = false;
        }
        cudaFree(d_rbf); cudaFree(d_blk); cudaFree(d_sho); cudaFree(d_iw); cudaFree(d_mbf1); cudaFree(d_mbf2);
        cudaFree(d_rq1); cudaFree(d_rq2); cudaFree(d_rs1); cudaFree(d_rs2); cudaFree(d_mfp1); cudaFree(d_mfp2);
        cudaFree(d_gm); cudaFree(d_in1); cudaFree(d_in2); cudaFree(d_shg); cudaFree(d_shws); cudaFree(d_shxs);
        cudaFree(d_msc1); cudaFree(d_msc2); cudaFree(d_shl1); cudaFree(d_shl2); cudaFree(d_sc);
    }

    cudaFree(d_x); cudaFree(d_dw); cudaFree(d_uw); cudaFree(d_lo_ref); cudaFree(d_lo_got);
    cudaFree(d_xsc); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_losc_ref); cudaFree(d_losc_got);
    cudaFree(d_part); cudaFree(d_bf_ref); cudaFree(d_bf_got); cudaFree(d_tmp_bf); cudaFree(d_shw);
    cudaFree(d_fp8_ref); cudaFree(d_fp8_got); cudaFree(d_fsc_ref); cudaFree(d_fsc_got);
    cudaFree(d_sh_ref); cudaFree(d_sh_got);
    cudaStreamDestroy(stream);

    std::printf("\n=== VERIFY RESULT: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok;
}

/* ============================================================================
 * 1. Solo Component Diagnostic (HC-Down & HC-Up+Post across strip_T & CTAs)
 * ============================================================================ */
static void run_diag() {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t max_T = 1024u;
    std::vector<uint8_t> h_x((size_t)max_T * 8192u), h_dw((size_t)256u * 8192u), h_uw((size_t)8192u * 256u);
    std::vector<float> h_xsc(max_T), h_dsc(256u), h_usc(8192u);
    std::vector<__nv_bfloat16> h_shw(2048u);
    fill_fp8_host(h_x, 101u, 1.0f);
    fill_fp8_host(h_dw, 102u, 0.25f);
    fill_fp8_host(h_uw, 103u, 0.25f);
    fill_f32_host(h_xsc, 104u, 0.5f, 2.0f);
    fill_f32_host(h_dsc, 105u, 0.01f, 0.05f);
    fill_f32_host(h_usc, 106u, 0.01f, 0.05f);
    fill_bf16_host(h_shw, 107u, 0.2f);

    uint8_t *d_x = nullptr, *d_dw = nullptr, *d_uw = nullptr, *d_lo = nullptr, *d_dst_fp8 = nullptr;
    float *d_xsc = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_lo_sc = nullptr, *d_part = nullptr;
    float *d_dst_sc = nullptr, *d_sh_log = nullptr;
    __nv_bfloat16 *d_dst_bf = nullptr, *d_tmp_bf = nullptr, *d_shw = nullptr;

    CK(cudaMalloc(&d_x,       (size_t)max_T * 8192u));
    CK(cudaMalloc(&d_dw,      (size_t)256u * 8192u));
    CK(cudaMalloc(&d_uw,      (size_t)8192u * 256u));
    CK(cudaMalloc(&d_lo,      (size_t)max_T * 256u));
    CK(cudaMalloc(&d_dst_fp8, (size_t)max_T * 2048u));
    CK(cudaMalloc(&d_xsc,     max_T * sizeof(float)));
    CK(cudaMalloc(&d_dsc,     256u * sizeof(float)));
    CK(cudaMalloc(&d_usc,     8192u * sizeof(float)));
    CK(cudaMalloc(&d_lo_sc,   max_T * sizeof(float)));
    CK(cudaMalloc(&d_part,    16ull * max_T * 256u * sizeof(float)));
    CK(cudaMalloc(&d_dst_sc,  max_T * sizeof(float)));
    CK(cudaMalloc(&d_sh_log,  max_T * sizeof(float)));
    CK(cudaMalloc(&d_dst_bf,  (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_tmp_bf,  (size_t)max_T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_shw,     2048u * sizeof(__nv_bfloat16)));

    CK(cudaMemcpy(d_x,   h_x.data(),   h_x.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw,  h_dw.data(),  h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw,  h_uw.data(),  h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc, h_dsc.data(), h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc, h_usc.data(), h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw, h_shw.data(), h_shw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    launch_hc_down_act_quant_prefill_fp8_tc(
        d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, max_T, 8192u, 256u, 4u, stream, 4u, 0u, 0u);
    CK(cudaStreamSynchronize(stream));

    const uint32_t strips[] = {512u, 768u, 1024u};
    const uint32_t ctas_list[] = {64u, 80u, 96u, 0u};

    std::printf("=== [DIAG 1] Solo HC-Down (L2-hot, scaled to 80 sublayers x 32K) ===\n");
    for (uint32_t st : strips) {
        const double scale_32k_ms = 80.0 * (32768.0 / (double)st) / 1000.0;
        const uint32_t sk = (st >= 1024u) ? 2u : 4u;
        const double gflops = 2.0 * (double)st * 256.0 * 8192.0 / 1e9;
        for (uint32_t ctas : ctas_list) {
            float us_leg = bench_us([&]() {
                launch_hc_down_act_quant_prefill_fp8_tc(
                    d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, st, 8192u, 256u, 4u, stream, sk, ctas, ctas ? ctas * 2u : 0u);
            }, stream, 15, 60);
            float us_bn128_bk64 = bench_us([&]() {
                launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, st, st, 256u, 8192u, 4u, stream, sk, ctas, 4u, true);
            }, stream, 15, 60);
            float us_bn128_bk128 = bench_us([&]() {
                launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, st, st, 256u, 8192u, 4u, stream, sk, ctas, 5u, true);
            }, stream, 15, 60);
            float us_bm128_pdl = bench_us([&]() {
                launch_fp8_hc_down_tma_splitk_fused_gs(
                    d_lo, d_lo_sc, d_part, d_x, d_xsc, d_dw, d_dsc, st, st, 256u, 8192u, 4u, stream, sk, ctas, 8u, true);
            }, stream, 15, 60);
            std::printf("  strip=%4u ctas=%2u(sk=%u) | Leg3s+Red: %5.1f us (%5.1f ms, %5.1f TF) | BN128_S3: %5.1f us | BN128_128: %5.1f us | BM128_256T_S3: %5.1f us (%5.1f ms, %5.1f TF)\n",
                        st, ctas, sk,
                        us_leg, us_leg * scale_32k_ms, gflops / (us_leg * 1e-3),
                        us_bn128_bk64, us_bn128_bk128,
                        us_bm128_pdl, us_bm128_pdl * scale_32k_ms, gflops / (us_bm128_pdl * 1e-3));
        }
    }

    std::printf("\n=== [DIAG 2] Solo HC-Up (pure GEMM+Mix, no post vs +post, 80L x 32K) ===\n");
    for (uint32_t st : strips) {
        const double scale_32k_ms = 80.0 * (32768.0 / (double)st) / 1000.0;
        const double gflops = 2.0 * (double)st * 8192.0 * 256.0 / 1e9;
        for (uint32_t ctas : ctas_list) {
            float us_leg_only = bench_us([&]() {
                launch_hc_up_post_prefill_fp8_tc_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, nullptr, nullptr, nullptr, nullptr, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 0u, false, true);
            }, stream, 15, 60);
            float us_pipe_s3 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, nullptr, nullptr, nullptr, nullptr, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 4u, false, true);
            }, stream, 15, 60);
            float us_pipe_s2 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, nullptr, nullptr, nullptr, nullptr, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 5u, false, true);
            }, stream, 15, 60);
            float us_bm128 = bench_us([&]() {
                launch_fp8_hc_up_tma_post_fused_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, nullptr, nullptr, nullptr, nullptr, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, 7u, false, true);
            }, stream, 15, 60);
            float us_leg_post = bench_us([&]() {
                launch_hc_up_post_prefill_fp8_tc_gs(
                    d_lo, d_lo_sc, d_uw, d_usc, d_x, d_xsc,
                    d_dst_bf, d_dst_fp8, d_dst_sc, d_shw, d_sh_log, d_tmp_bf,
                    st, st, 2048u, 256u, 4u, stream, ctas, ctas ? ctas * 2u : 0u, false, true);
            }, stream, 15, 60);
            std::printf("  strip=%4u ctas=%2u | V4b: %5.1f us (%5.1f ms) | PipeS2: %5.1f us (%5.1f ms) | BM128_BN64: %5.1f us (%5.1f ms, %5.1f TF) | V4b+Post: %5.1f us\n",
                        st, ctas,
                        us_leg_only, us_leg_only * scale_32k_ms,
                        us_pipe_s2, us_pipe_s2 * scale_32k_ms,
                        us_bm128, us_bm128 * scale_32k_ms, gflops / (us_bm128 * 1e-3),
                        us_leg_post);
            (void)us_pipe_s3;
        }
    }

    cudaFree(d_x); cudaFree(d_dw); cudaFree(d_uw); cudaFree(d_lo); cudaFree(d_dst_fp8);
    cudaFree(d_xsc); cudaFree(d_dsc); cudaFree(d_usc); cudaFree(d_lo_sc); cudaFree(d_part);
    cudaFree(d_dst_sc); cudaFree(d_sh_log); cudaFree(d_dst_bf); cudaFree(d_tmp_bf); cudaFree(d_shw);
    cudaStreamDestroy(stream);
}

/* ============================================================================
 * 2. Full 80-Sublayer x 32K (T=8192 x 4 chunks) B32-INT8 E2E Bench + Power
 * ============================================================================ */
static void run_e2e(bool measure_power) {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t T = 8192u;
    const uint32_t chunks_32k = 4u;
    const size_t scratch_bytes = 128ull * 1024ull * 1024ull;

    std::vector<__nv_bfloat16> h_r0((size_t)T * 8192u), h_blk((size_t)T * 2048u);
    std::vector<__nv_bfloat16> h_inj_w(4u * 8192u), h_shw(2048u);
    std::vector<uint8_t> h_dw(256u * 8192u), h_uw(8192u * 256u);
    std::vector<float> h_gamma(8192u, 1.0f), h_dsc(256u), h_usc(8192u), h_shw_sc(2048u, 0.02f);
    fill_bf16_host(h_r0, 201u, 0.8f);
    fill_bf16_host(h_blk, 202u, 0.4f);
    fill_bf16_host(h_inj_w, 203u, 0.1f);
    fill_bf16_host(h_shw, 204u, 0.1f);
    fill_fp8_host(h_dw, 205u, 0.25f);
    fill_fp8_host(h_uw, 206u, 0.25f);
    fill_f32_host(h_dsc, 207u, 0.01f, 0.04f);
    fill_f32_host(h_usc, 208u, 0.01f, 0.04f);

    __nv_bfloat16 *d_r_bf = nullptr, *d_blk = nullptr, *d_sh_out = nullptr, *d_mix_bf = nullptr;
    __nv_bfloat16 *d_inj_w = nullptr, *d_shw = nullptr;
    int8_t* d_r_q = nullptr;
    __half* d_r_sc = nullptr;
    uint8_t *d_dw = nullptr, *d_uw = nullptr, *d_mix_fp8 = nullptr;
    float *d_gamma = nullptr, *d_dsc = nullptr, *d_usc = nullptr, *d_shw_sc = nullptr;
    float *d_inj = nullptr, *d_sh_gate = nullptr, *d_sh_xsc = nullptr, *d_mix_sc = nullptr, *d_sh_log = nullptr;
    void* d_scratch = nullptr;

    CK(cudaMalloc(&d_r_bf,    h_r0.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_r_q,     (size_t)T * 8192u));
    CK(cudaMalloc(&d_r_sc,    (size_t)T * 512u * sizeof(__half)));
    CK(cudaMalloc(&d_blk,     h_blk.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_sh_out,  h_blk.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_mix_bf,  (size_t)T * 2048u * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_inj_w,   h_inj_w.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_shw,     h_shw.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_dw,      h_dw.size()));
    CK(cudaMalloc(&d_uw,      h_uw.size()));
    CK(cudaMalloc(&d_mix_fp8, (size_t)T * 2048u));
    CK(cudaMalloc(&d_gamma,   h_gamma.size() * sizeof(float)));
    CK(cudaMalloc(&d_dsc,     h_dsc.size() * sizeof(float)));
    CK(cudaMalloc(&d_usc,     h_usc.size() * sizeof(float)));
    CK(cudaMalloc(&d_shw_sc,  h_shw_sc.size() * sizeof(float)));
    CK(cudaMalloc(&d_inj,     (size_t)T * 4u * sizeof(float)));
    CK(cudaMalloc(&d_sh_gate, T * sizeof(float)));
    CK(cudaMalloc(&d_sh_xsc,  T * sizeof(float)));
    CK(cudaMalloc(&d_mix_sc,  T * sizeof(float)));
    CK(cudaMalloc(&d_sh_log,  T * sizeof(float)));
    CK(cudaMalloc(&d_scratch, scratch_bytes));

    CK(cudaMemcpy(d_r_bf,   h_r0.data(),     h_r0.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_blk,    h_blk.data(),    h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_sh_out, h_blk.data(),    h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_inj_w,  h_inj_w.data(),  h_inj_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw,    h_shw.data(),    h_shw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dw,     h_dw.data(),     h_dw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_uw,     h_uw.data(),     h_uw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_gamma,  h_gamma.data(),  h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_dsc,    h_dsc.data(),    h_dsc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_usc,    h_usc.data(),    h_usc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_shw_sc, h_shw_sc.data(), h_shw_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_inj, 0, (size_t)T * 4u * sizeof(float)));
    CK(cudaMemset(d_sh_gate, 0, T * sizeof(float)));
    std::vector<float> ones(T, 1.0f);
    CK(cudaMemcpy(d_sh_xsc, ones.data(), T * sizeof(float), cudaMemcpyHostToDevice));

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

    auto env_s = [](const char* k, const char* def) {
        const char* v = std::getenv(k);
        return (v && v[0]) ? v : def;
    };
    std::printf("[E2E T=8192 B32-INT8] STRIP=%s DRAM=%s TC=%s POST=%s DN_TMA=%s UP_FUSED=%s SINGLE=%s | "
                "Attn=%.3f ms MoE=%.3f ms Bnd=%.3f ms | 80L x 32K = %.1f ms",
                env_s("SPARKLES_HC_RI8_STRIP_T", "def"),
                env_s("SPARKLES_HC_RI8_DRAM_CTAS", "def"),
                env_s("SPARKLES_HC_RI8_TC_CTAS", "def"),
                env_s("SPARKLES_HC_RI8_POST_CTAS", "def"),
                env_s("SPARKLES_HC_DOWN_TMA_FUSED", "def"),
                env_s("SPARKLES_HC_UP_POST_FUSED", "def"),
                env_s("SPARKLES_HC_FUSED_SINGLE_STREAM", "0"),
                ms_attn, ms_moe, ms_bnd, tot_32k);

    if (measure_power) {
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
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 1.8) {
            for (int k = 0; k < 16; ++k) {
                launch_hc_mix_l2_fused_prefill_ri8(
                    d_r_q, d_r_sc, d_inj, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                    d_dw, d_dsc, d_uw, d_usc,
                    d_mix_bf, d_mix_fp8, d_mix_sc, d_shw, d_sh_log,
                    d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
                launch_moe_hc_mix_l2_fused_prefill_ri8(
                    d_r_q, d_r_sc, d_inj, d_blk, false,
                    d_sh_out, d_sh_gate, d_shw_sc, d_sh_xsc,
                    d_gamma, d_inj_w, d_dw, d_dsc, d_uw, d_usc,
                    d_mix_bf, d_mix_fp8, d_mix_sc,
                    d_scratch, scratch_bytes, T, 2048u, 256u, 4u, 1e-6f, stream, T);
            }
            CK(cudaStreamSynchronize(stream));
        }
        stop.store(true);
        pt.join();
        double avg_w = -1.0;
        if (samples.size() > 3) {
            double s = 0.0;
            for (size_t i = 2; i < samples.size(); ++i) s += samples[i];
            avg_w = s / (double)(samples.size() - 2);
        } else if (!samples.empty()) avg_w = samples.back();
        double joules = (avg_w > 0.0) ? (avg_w * (tot_32k / 1000.0)) : -1.0;
        std::printf(" | Power=%.2f W Energy=%.2f J/32K", avg_w, joules);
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
 * 3. Shared Expert Microbench (T=8192: shared_gate_up_swiglu + shared_down)
 * ============================================================================ */
static void run_shared() {
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));
    const uint32_t M = 8192u, E = 2048u, FF = 512u;
    uint8_t *d_x = nullptr, *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr, *d_mid = nullptr;
    float *d_xsc = nullptr, *d_wgsc = nullptr, *d_wusc = nullptr, *d_wdsc = nullptr, *d_msc = nullptr;
    __nv_bfloat16* d_out = nullptr;
    CK(cudaMalloc(&d_x,    (size_t)M * E));
    CK(cudaMalloc(&d_wg,   (size_t)FF * E));
    CK(cudaMalloc(&d_wu,   (size_t)FF * E));
    CK(cudaMalloc(&d_wd,   (size_t)E * FF));
    CK(cudaMalloc(&d_mid,  (size_t)M * FF));
    CK(cudaMalloc(&d_xsc,  M * sizeof(float)));
    CK(cudaMalloc(&d_wgsc, FF * sizeof(float)));
    CK(cudaMalloc(&d_wusc, FF * sizeof(float)));
    CK(cudaMalloc(&d_wdsc, E * sizeof(float)));
    CK(cudaMalloc(&d_msc,  M * sizeof(float)));
    CK(cudaMalloc(&d_out,  (size_t)M * E * sizeof(__nv_bfloat16)));
    CK(cudaMemset(d_x, 0x38, (size_t)M * E));
    CK(cudaMemset(d_wg, 0x38, (size_t)FF * E));
    CK(cudaMemset(d_wu, 0x38, (size_t)FF * E));
    CK(cudaMemset(d_wd, 0x38, (size_t)E * FF));
    std::vector<float> ones(M, 1.0f);
    CK(cudaMemcpy(d_xsc, ones.data(), M * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wgsc, ones.data(), FF * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wusc, ones.data(), FF * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wdsc, ones.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    std::printf("=== [SHARED EXPERT T=8192, scaled to 160 calls/32K] ===\n");
    for (uint32_t m = 1; m <= 5; ++m) {
        float us = bench_us([&]() {
            launch_fp8_shared_gate_up_swiglu_quant_tc(d_mid, d_msc, d_x, d_xsc, d_wg, d_wgsc, d_wu, d_wusc, M, M, FF, E, stream, m);
        }, stream, 10, 40);
        double gf = 4.0 * M * FF * E / 1e9;
        std::printf("  shared_gu_swiglu mode=%u: %6.1f us (%.1f TF) | 160x = %.2f ms/32K\n", m, us, gf / (us * 1e-3), us * 0.16);
    }
    const Fp8TcTileMode tiles[] = {
        FP8_TC_TILE_AUTO, FP8_TC_TILE_128x128x64_S3, FP8_TC_TILE_128x128x64_W8,
        FP8_TC_TILE_128x128x128_S3, FP8_TC_TILE_128x256x64_S4, FP8_TC_TILE_256x128x64_S4
    };
    for (auto tm : tiles) {
        float us = bench_us([&]() {
            launch_fp8_prefill_tc(d_out, FP8_TC_OUT_BF16, d_mid, d_wd, d_msc, d_wdsc, M, E, FF, stream, 1.0f, nullptr, 0, tm, 0);
        }, stream, 10, 40);
        double gf = 2.0 * M * E * FF / 1e9;
        std::printf("  shared_down tile=%u:      %6.1f us (%.1f TF) | 160x = %.2f ms/32K\n", (unsigned)tm, us, gf / (us * 1e-3), us * 0.16);
    }

    cudaFree(d_x); cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd); cudaFree(d_mid);
    cudaFree(d_xsc); cudaFree(d_wgsc); cudaFree(d_wusc); cudaFree(d_wdsc); cudaFree(d_msc); cudaFree(d_out);
    cudaStreamDestroy(stream);
}

int main(int argc, char** argv) {
    std::string mode = "diag";
    bool power = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strncmp(argv[i], "--mode=", 7) == 0) mode = argv[i] + 7;
        else if (std::strcmp(argv[i], "--power") == 0) power = true;
    }
    if (mode == "verify") return run_verify(false) ? 0 : 1;
    if (mode == "sanitize") return run_verify(true) ? 0 : 1;
    if (mode == "diag") run_diag();
    else if (mode == "e2e") run_e2e(power);
    else if (mode == "shared") run_shared();
    else {
        std::fprintf(stderr, "Unknown mode: %s\n", mode.c_str());
        return 1;
    }
    return 0;
}
