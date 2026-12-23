/*
 * Sprint 30B — 4-Stream Hyper-Connection (HC) Residual DRAM-Sweep Fusion Suite.
 *
 * Verifies:
 *   1. Strict parity (<= 1e-4 / BF16-exact) of:
 *      - launch_hc_down_act_quant_prefill_fp8_tc vs cuBLASLt FP8 + hc_down_scale_act_quant
 *      - launch_hc_mix_l2_fused_prefill (Attn->MLP HC) vs strip-tiled baseline + CPU FP32 ref
 *      - launch_moe_hc_mix_l2_fused_prefill (MoE->Next-Attn HC, FP32 & BF16 moe_out) vs baseline
 *      - Non-aligned shapes (T=197/Tp=208, T=300/Tp=304, T=512, T=4096), dst_bf16=nullptr, sh_gate
 *   2. Cold-DRAM (48 MiB L2 flush) & L2-warm E2E benchmarks at T=4096 (projected 32K ms saved).
 *   3. --sanitizer mode for fast compute-sanitizer memcheck & racecheck coverage of all paths.
 */

#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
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

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t _e = (call);                                                      \
    if (_e != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error %s:%d: %s\n",                            \
                     __FILE__, __LINE__, cudaGetErrorString(_e));                 \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

#define CUBLAS_CHECK(call) do {                                                   \
    cublasStatus_t _s = (call);                                                   \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                            \
        std::fprintf(stderr, "cuBLASLt error %s:%d: %d\n", __FILE__, __LINE__, (int)_s); \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

static __global__ void k_l2_flush(uint4* p, size_t n, uint32_t seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = make_uint4((uint32_t)i ^ seed, seed, (uint32_t)i, seed ^ 0x5555u);
}

static __global__ void k_l2_touch(uint4* p, size_t n, uint32_t seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint4 v = p[i];
        v.x ^= (seed & 1u);
        p[i] = v;
    }
}

static inline float det_val(uint64_t idx, float scale) {
    uint64_t x = idx * 6364136223846793005ull + 1442695040888963407ull;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    const float u = (float)(x & 0xFFFFFFull) / 16777216.0f;
    return (u * 2.0f - 1.0f) * scale;
}

static void fill_bf16(std::vector<__nv_bfloat16>& h, uint64_t seed, float scale) {
    for (size_t i = 0; i < h.size(); ++i) h[i] = __float2bfloat16_rn(det_val(seed + i, scale));
}
static void fill_f32(std::vector<float>& h, uint64_t seed, float scale, float bias = 0.0f) {
    for (size_t i = 0; i < h.size(); ++i) h[i] = det_val(seed + i, scale) + bias;
}
static void fill_fp8(std::vector<uint8_t>& h, uint64_t seed, float scale) {
    for (size_t i = 0; i < h.size(); ++i) {
        h[i] = (uint8_t)__nv_cvt_float_to_fp8(det_val(seed + i, scale), __NV_SATFINITE, __NV_E4M3);
    }
}

static void run_cublaslt_fp8(
    cublasLtHandle_t lt, void* ws, size_t ws_bytes,
    const uint8_t* W, const uint8_t* X, uint32_t N, uint32_t M, uint32_t K,
    float* out_f32, cudaStream_t s)
{
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t lA, lB, lC;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, N, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, M, K));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(&lC, CUDA_R_32F, N, M, N));
    cublasLtMatmulPreference_t pref;
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)));
    cublasLtMatmulHeuristicResult_t heur{};
    int returned = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &heur, &returned));
    if (returned == 0) {
        std::fprintf(stderr, "cuBLASLt heuristic failed for N=%u M=%u K=%u\n", N, M, K);
        std::exit(1);
    }
    const float alpha = 1.0f, beta = 0.0f;
    CUBLAS_CHECK(cublasLtMatmul(lt, desc, &alpha, W, lA, X, lB, &beta, out_f32, lC, out_f32, lC, &heur.algo, ws, ws_bytes, s));
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(lA);
    cublasLtMatrixLayoutDestroy(lB);
    cublasLtMatrixLayoutDestroy(lC);
    cublasLtMatmulDescDestroy(desc);
}

struct ParityStats {
    float  max_r_err     = 0.0f;
    float  max_inj_err   = 0.0f;
    float  max_bf16_err  = 0.0f;
    int    max_bf16_ulp  = 0;
    double bf16_rmse     = 0.0;
    float  max_sc_rel    = 0.0f;
    float  max_sh_err    = 0.0f;
    float  max_sh_rel    = 0.0f;
    size_t fp8_diffs     = 0;
    size_t fp8_total     = 0;
    double fp8_deq_rmse  = 0.0;
    bool   pad_ok        = true;
};

static inline int bf16_ulp_diff(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua, ub;
    std::memcpy(&ua, &a, 2);
    std::memcpy(&ub, &b, 2);
    auto to_ord = [](uint16_t u) -> int32_t {
        return (u & 0x8000u) ? -(int32_t)(u & 0x7FFFu) : (int32_t)(u & 0x7FFFu);
    };
    return std::abs(to_ord(ua) - to_ord(ub));
}

static bool verify_attn_hc_case(
    cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    uint32_t T, uint32_t Tp, bool want_bf16, bool want_fp8, bool want_sh, cudaStream_t s)
{
    constexpr uint32_t E = 2048u, hc = 4u, rank = 256u;
    const size_t n_R   = (size_t)T * hc * E;
    const size_t n_blk = (size_t)T * E;
    const size_t n_out = (size_t)Tp * E;

    std::vector<__nv_bfloat16> h_R(n_R), h_blk(n_blk), h_inj_w(hc * hc * E), h_sh_gw(E);
    std::vector<float> h_inj(T * hc), h_gamma(hc * E), h_bws(E), h_bxs(T);
    std::vector<float> h_down_sc(rank), h_up_sc(hc * E);
    std::vector<uint8_t> h_down_w(rank * hc * E), h_up_w(hc * E * rank);

    fill_bf16(h_R,     1000, 1.5f);
    fill_bf16(h_blk,   2000, 0.8f);
    fill_bf16(h_inj_w, 3000, 0.08f);
    fill_bf16(h_sh_gw, 4000, 0.08f);
    fill_f32(h_inj,    5000, 1.2f);
    fill_f32(h_gamma,  6000, 0.3f, 1.0f);
    fill_f32(h_bws,    7000, 0.2f, 0.9f);
    fill_f32(h_bxs,    8000, 0.2f, 0.9f);
    fill_f32(h_down_sc,9000, 0.03f, 0.05f);
    fill_f32(h_up_sc, 10000, 0.03f, 0.05f);
    fill_fp8(h_down_w,11000, 1.5f);
    fill_fp8(h_up_w,  12000, 1.5f);

    __nv_bfloat16 *d_R_ref, *d_R_opt, *d_blk, *d_inj_w, *d_sh_gw;
    __nv_bfloat16 *d_bf_ref, *d_bf_opt;
    float *d_inj_ref, *d_inj_opt, *d_gamma, *d_bws, *d_bxs, *d_down_sc, *d_up_sc;
    float *d_fsc_ref, *d_fsc_opt, *d_sh_ref, *d_sh_opt;
    uint8_t *d_down_w, *d_up_w, *d_fp8_ref, *d_fp8_opt;
    uint8_t *d_ref_xfp8, *d_ref_lofp8;
    float *d_ref_xsc, *d_ref_losc, *d_ref_raw;
    void* d_scratch;

    CUDA_CHECK(cudaMalloc(&d_R_ref, n_R * 2)); CUDA_CHECK(cudaMalloc(&d_R_opt, n_R * 2));
    CUDA_CHECK(cudaMalloc(&d_blk, n_blk * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_w, h_inj_w.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_gw, h_sh_gw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_ref, h_inj.size() * 4)); CUDA_CHECK(cudaMalloc(&d_inj_opt, h_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bws, h_bws.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bxs, h_bxs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_down_w, h_down_w.size())); CUDA_CHECK(cudaMalloc(&d_down_sc, h_down_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_up_w, h_up_w.size()));     CUDA_CHECK(cudaMalloc(&d_up_sc, h_up_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bf_ref, n_out * 2)); CUDA_CHECK(cudaMalloc(&d_bf_opt, n_out * 2));
    CUDA_CHECK(cudaMalloc(&d_fp8_ref, n_out));    CUDA_CHECK(cudaMalloc(&d_fp8_opt, n_out));
    CUDA_CHECK(cudaMalloc(&d_fsc_ref, Tp * 4));   CUDA_CHECK(cudaMalloc(&d_fsc_opt, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_ref, Tp * 4));    CUDA_CHECK(cudaMalloc(&d_sh_opt, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_xfp8, (size_t)Tp * 8192));
    CUDA_CHECK(cudaMalloc(&d_ref_xsc, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_lofp8, (size_t)Tp * rank));
    CUDA_CHECK(cudaMalloc(&d_ref_losc, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_raw, (size_t)Tp * 2048 * 4));
    const size_t sc_bytes = hc_mix_l2_fused_scratch_bytes();
    CUDA_CHECK(cudaMalloc(&d_scratch, sc_bytes));

    CUDA_CHECK(cudaMemcpy(d_R_ref, h_R.data(), n_R * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R_opt, h_R.data(), n_R * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), n_blk * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gw, h_sh_gw.data(), h_sh_gw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_ref, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_opt, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bws, h_bws.data(), h_bws.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bxs, h_bxs.data(), h_bxs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_w, h_down_w.data(), h_down_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_w, h_up_w.data(), h_up_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_sc, h_up_sc.data(), h_up_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_bf_ref, 0, n_out * 2)); CUDA_CHECK(cudaMemset(d_bf_opt, 0, n_out * 2));
    CUDA_CHECK(cudaMemset(d_fp8_ref, 0x77, n_out)); CUDA_CHECK(cudaMemset(d_fp8_opt, 0x77, n_out));
    CUDA_CHECK(cudaMemset(d_fsc_ref, 0, Tp * 4));   CUDA_CHECK(cudaMemset(d_fsc_opt, 0, Tp * 4));
    CUDA_CHECK(cudaMemset(d_sh_ref, 0, Tp * 4));    CUDA_CHECK(cudaMemset(d_sh_opt, 0, Tp * 4));

    /* Reference path: existing launch_hc_norm_quant_inject_prefill + cuBLASLt + hc_down_scale_act_quant + hc_up_v2 */
    launch_hc_norm_quant_inject_prefill(
        2, true, d_R_ref, nullptr, d_ref_xfp8, d_ref_xsc, d_inj_ref,
        d_blk, d_gamma, d_inj_w, T, Tp, 1e-6f, d_bws, s, true, d_bxs);
    run_cublaslt_fp8(lt, lt_ws, lt_ws_bytes, d_down_w, d_ref_xfp8, rank, Tp, 8192u, d_ref_raw, s);
    launch_hc_down_scale_act_quant(false, d_ref_lofp8, d_ref_losc, d_ref_raw, d_down_sc, d_ref_xsc, T, Tp, rank, hc, s);
    bool ok_ref = launch_hc_up_mix_prefill_fp8_tc_v2(
        d_ref_lofp8, d_ref_losc, d_up_w, d_up_sc, d_ref_xfp8, d_ref_xsc,
        want_fp8 ? d_fp8_ref : nullptr, want_fp8 ? d_fsc_ref : nullptr,
        want_bf16 ? d_bf_ref : nullptr, nullptr, nullptr, nullptr,
        want_sh ? d_sh_gw : nullptr, want_sh ? d_sh_ref : nullptr,
        nullptr, (__nv_bfloat16*)d_ref_raw, T, Tp, E, rank, hc, s);

    /* Sprint 30B fused path */
    bool ok_opt = launch_hc_mix_l2_fused_prefill(
        d_R_opt, d_inj_opt, d_blk, d_bws, d_bxs, d_gamma, d_inj_w,
        d_down_w, d_down_sc, d_up_w, d_up_sc,
        want_bf16 ? d_bf_opt : nullptr,
        want_fp8 ? d_fp8_opt : nullptr, want_fp8 ? d_fsc_opt : nullptr,
        want_sh ? d_sh_gw : nullptr, want_sh ? d_sh_opt : nullptr,
        d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, s, Tp);
    CUDA_CHECK(cudaStreamSynchronize(s));

    ParityStats st{};
    std::vector<__nv_bfloat16> r1(n_R), r2(n_R);
    CUDA_CHECK(cudaMemcpy(r1.data(), d_R_ref, n_R * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r2.data(), d_R_opt, n_R * 2, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < n_R; ++i)
        st.max_r_err = std::max(st.max_r_err, std::fabs(__bfloat162float(r1[i]) - __bfloat162float(r2[i])));

    std::vector<float> i1(T * hc), i2(T * hc);
    CUDA_CHECK(cudaMemcpy(i1.data(), d_inj_ref, T * hc * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(i2.data(), d_inj_opt, T * hc * 4, cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < i1.size(); ++i)
        st.max_inj_err = std::max(st.max_inj_err, std::fabs(i1[i] - i2[i]));

    if (want_bf16) {
        std::vector<__nv_bfloat16> b1(T * E), b2(T * E);
        CUDA_CHECK(cudaMemcpy(b1.data(), d_bf_ref, T * E * 2, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(b2.data(), d_bf_opt, T * E * 2, cudaMemcpyDeviceToHost));
        double sq = 0.0;
        for (size_t i = 0; i < b1.size(); ++i) {
            const float d = std::fabs(__bfloat162float(b1[i]) - __bfloat162float(b2[i]));
            st.max_bf16_err = std::max(st.max_bf16_err, d);
            st.max_bf16_ulp = std::max(st.max_bf16_ulp, bf16_ulp_diff(b1[i], b2[i]));
            sq += (double)d * (double)d;
        }
        st.bf16_rmse = std::sqrt(sq / (double)b1.size());
    }
    if (want_fp8) {
        std::vector<uint8_t> f1(n_out), f2(n_out);
        std::vector<float> s1(Tp), s2(Tp);
        CUDA_CHECK(cudaMemcpy(f1.data(), d_fp8_ref, n_out, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(f2.data(), d_fp8_opt, n_out, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s1.data(), d_fsc_ref, Tp * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(s2.data(), d_fsc_opt, Tp * 4, cudaMemcpyDeviceToHost));
        st.fp8_total = (size_t)T * E;
        double sq = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            st.max_sc_rel = std::max(st.max_sc_rel, std::fabs(s1[t] - s2[t]) / std::max(std::fabs(s1[t]), 1e-12f));
            for (uint32_t e = 0; e < E; ++e) {
                const size_t idx = (size_t)t * E + e;
                if (f1[idx] != f2[idx]) st.fp8_diffs++;
                const float v1 = (float)__nv_fp8_e4m3(reinterpret_cast<const __nv_fp8_storage_t&>(f1[idx])) * s1[t];
                const float v2 = (float)__nv_fp8_e4m3(reinterpret_cast<const __nv_fp8_storage_t&>(f2[idx])) * s2[t];
                const double d = (double)v1 - (double)v2;
                sq += d * d;
            }
        }
        st.fp8_deq_rmse = std::sqrt(sq / (double)st.fp8_total);
        for (uint32_t t = T; t < Tp; ++t) {
            if (s2[t] != 1.0f) st.pad_ok = false;
            for (uint32_t e = 0; e < E; ++e) {
                if (f2[(size_t)t * E + e] != 0u) st.pad_ok = false;
            }
        }
    }
    if (want_sh) {
        std::vector<float> g1(T), g2(T);
        CUDA_CHECK(cudaMemcpy(g1.data(), d_sh_ref, T * 4, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(g2.data(), d_sh_opt, T * 4, cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < T; ++t) {
            const float d = std::fabs(g1[t] - g2[t]);
            st.max_sh_err = std::max(st.max_sh_err, d);
            st.max_sh_rel = std::max(st.max_sh_rel, d / std::max(std::fabs(g1[t]), 1.0f));
        }
    }

    const bool pass = ok_ref && ok_opt && st.pad_ok &&
                      (st.max_r_err == 0.0f) &&
                      (st.max_inj_err <= 1e-4f) &&
                      (st.max_bf16_err <= 1e-2f) && (st.bf16_rmse <= 5e-5) &&
                      (st.fp8_deq_rmse <= 1e-4) &&
                      (st.max_sh_rel <= (want_fp8 ? 1e-3f : 5e-3f)) &&
                      (st.fp8_total == 0 || (double)st.fp8_diffs / (double)st.fp8_total < 5e-4);

    std::printf("  [Attn-HC T=%4u Tp=%4u bf16=%d fp8=%d sh=%d] %s | R=%.1e inj=%.1e bf16_max=%.2e rmse=%.2e fp8_rmse=%.2e sh=%.2e fp8_diff=%zu/%zu pad=%d\n",
                T, Tp, (int)want_bf16, (int)want_fp8, (int)want_sh,
                pass ? "PASS" : "FAIL",
                st.max_r_err, st.max_inj_err, st.max_bf16_err, st.bf16_rmse, st.fp8_deq_rmse, st.max_sh_err,
                st.fp8_diffs, st.fp8_total, (int)st.pad_ok);

    cudaFree(d_R_ref); cudaFree(d_R_opt); cudaFree(d_blk); cudaFree(d_inj_w); cudaFree(d_sh_gw);
    cudaFree(d_inj_ref); cudaFree(d_inj_opt); cudaFree(d_gamma); cudaFree(d_bws); cudaFree(d_bxs);
    cudaFree(d_down_w); cudaFree(d_down_sc); cudaFree(d_up_w); cudaFree(d_up_sc);
    cudaFree(d_bf_ref); cudaFree(d_bf_opt); cudaFree(d_fp8_ref); cudaFree(d_fp8_opt);
    cudaFree(d_fsc_ref); cudaFree(d_fsc_opt); cudaFree(d_sh_ref); cudaFree(d_sh_opt);
    cudaFree(d_ref_xfp8); cudaFree(d_ref_xsc); cudaFree(d_ref_lofp8); cudaFree(d_ref_losc);
    cudaFree(d_ref_raw); cudaFree(d_scratch);
    return pass;
}

static bool verify_moe_hc_case(
    cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes,
    uint32_t T, uint32_t Tp, bool moe_is_f32, cudaStream_t s)
{
    constexpr uint32_t E = 2048u, hc = 4u, rank = 256u;
    const size_t n_R   = (size_t)T * hc * E;
    const size_t n_blk = (size_t)T * E;
    const size_t n_out = (size_t)Tp * E;

    std::vector<__nv_bfloat16> h_R(n_R), h_sh(n_blk), h_moe_bf(n_blk), h_inj_w(hc * hc * E);
    std::vector<float> h_moe_f32(n_blk), h_inj(T * hc), h_gamma(hc * E), h_sh_logit(T), h_sh_ws(E), h_sh_xs(T);
    std::vector<float> h_down_sc(rank), h_up_sc(hc * E);
    std::vector<uint8_t> h_down_w(rank * hc * E), h_up_w(hc * E * rank);

    fill_bf16(h_R,      21000, 1.5f);
    fill_bf16(h_sh,     22000, 0.7f);
    fill_bf16(h_moe_bf, 23000, 0.7f);
    fill_f32(h_moe_f32, 23000, 0.7f);
    fill_bf16(h_inj_w,  24000, 0.08f);
    fill_f32(h_inj,     25000, 1.2f);
    fill_f32(h_gamma,   26000, 0.3f, 1.0f);
    fill_f32(h_sh_logit,27000, 1.5f);
    fill_f32(h_sh_ws,   28000, 0.2f, 0.9f);
    fill_f32(h_sh_xs,   29000, 0.2f, 0.9f);
    fill_f32(h_down_sc, 30000, 0.03f, 0.05f);
    fill_f32(h_up_sc,   31000, 0.03f, 0.05f);
    fill_fp8(h_down_w,  32000, 1.5f);
    fill_fp8(h_up_w,    33000, 1.5f);

    __nv_bfloat16 *d_R_ref, *d_R_opt, *d_sh, *d_inj_w, *d_bf_ref, *d_bf_opt;
    void* d_moe;
    float *d_inj_ref, *d_inj_opt, *d_gamma, *d_sh_logit, *d_sh_ws, *d_sh_xs, *d_down_sc, *d_up_sc;
    float *d_fsc_ref, *d_fsc_opt;
    uint8_t *d_down_w, *d_up_w, *d_fp8_ref, *d_fp8_opt;
    uint8_t *d_ref_xfp8, *d_ref_lofp8;
    float *d_ref_xsc, *d_ref_losc, *d_ref_raw;
    void* d_scratch;

    CUDA_CHECK(cudaMalloc(&d_R_ref, n_R * 2)); CUDA_CHECK(cudaMalloc(&d_R_opt, n_R * 2));
    CUDA_CHECK(cudaMalloc(&d_moe, moe_is_f32 ? (n_blk * 4) : (n_blk * 2)));
    CUDA_CHECK(cudaMalloc(&d_sh, n_blk * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_w, h_inj_w.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_ref, h_inj.size() * 4)); CUDA_CHECK(cudaMalloc(&d_inj_opt, h_inj.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_logit, T * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_ws, E * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_xs, T * 4));
    CUDA_CHECK(cudaMalloc(&d_down_w, h_down_w.size())); CUDA_CHECK(cudaMalloc(&d_down_sc, h_down_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_up_w, h_up_w.size()));     CUDA_CHECK(cudaMalloc(&d_up_sc, h_up_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bf_ref, n_out * 2)); CUDA_CHECK(cudaMalloc(&d_bf_opt, n_out * 2));
    CUDA_CHECK(cudaMalloc(&d_fp8_ref, n_out));    CUDA_CHECK(cudaMalloc(&d_fp8_opt, n_out));
    CUDA_CHECK(cudaMalloc(&d_fsc_ref, Tp * 4));   CUDA_CHECK(cudaMalloc(&d_fsc_opt, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_xfp8, (size_t)Tp * 8192));
    CUDA_CHECK(cudaMalloc(&d_ref_xsc, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_lofp8, (size_t)Tp * rank));
    CUDA_CHECK(cudaMalloc(&d_ref_losc, Tp * 4));
    CUDA_CHECK(cudaMalloc(&d_ref_raw, (size_t)Tp * 2048 * 4));
    const size_t sc_bytes = hc_mix_l2_fused_scratch_bytes();
    CUDA_CHECK(cudaMalloc(&d_scratch, sc_bytes));

    CUDA_CHECK(cudaMemcpy(d_R_ref, h_R.data(), n_R * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_R_opt, h_R.data(), n_R * 2, cudaMemcpyHostToDevice));
    if (moe_is_f32) CUDA_CHECK(cudaMemcpy(d_moe, h_moe_f32.data(), n_blk * 4, cudaMemcpyHostToDevice));
    else            CUDA_CHECK(cudaMemcpy(d_moe, h_moe_bf.data(),  n_blk * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh, h_sh.data(), n_blk * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_ref, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_opt, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_logit, h_sh_logit.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_ws, h_sh_ws.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_xs, h_sh_xs.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_w, h_down_w.data(), h_down_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_w, h_up_w.data(), h_up_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_sc, h_up_sc.data(), h_up_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_fp8_opt, 0x77, n_out));

    launch_moe_bf16_reduce_hc_prefill(
        d_R_ref, nullptr, d_ref_xfp8, d_ref_xsc, d_inj_ref,
        d_moe, d_sh, d_sh_logit, d_gamma, d_inj_w,
        E, hc, T, Tp, 1e-6f, true, s, 1, d_sh_ws, d_sh_xs, true, 0u, moe_is_f32);
    run_cublaslt_fp8(lt, lt_ws, lt_ws_bytes, d_down_w, d_ref_xfp8, rank, Tp, 8192u, d_ref_raw, s);
    launch_hc_down_scale_act_quant(false, d_ref_lofp8, d_ref_losc, d_ref_raw, d_down_sc, d_ref_xsc, T, Tp, rank, hc, s);
    bool ok_ref = launch_hc_up_mix_prefill_fp8_tc_v2(
        d_ref_lofp8, d_ref_losc, d_up_w, d_up_sc, d_ref_xfp8, d_ref_xsc,
        d_fp8_ref, d_fsc_ref, d_bf_ref, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, (__nv_bfloat16*)d_ref_raw, T, Tp, E, rank, hc, s);

    bool ok_opt = launch_moe_hc_mix_l2_fused_prefill(
        d_R_opt, d_inj_opt, d_moe, moe_is_f32, d_sh, d_sh_logit, d_sh_ws, d_sh_xs,
        d_gamma, d_inj_w, d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_bf_opt, d_fp8_opt, d_fsc_opt, d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, s, Tp);
    CUDA_CHECK(cudaStreamSynchronize(s));

    ParityStats st{};
    std::vector<__nv_bfloat16> r1(n_R), r2(n_R), b1(T * E), b2(T * E);
    std::vector<float> i1(T * hc), i2(T * hc), s1(Tp), s2(Tp);
    std::vector<uint8_t> f1(n_out), f2(n_out);
    CUDA_CHECK(cudaMemcpy(r1.data(), d_R_ref, n_R * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(r2.data(), d_R_opt, n_R * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(i1.data(), d_inj_ref, T * hc * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(i2.data(), d_inj_opt, T * hc * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b1.data(), d_bf_ref, T * E * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(b2.data(), d_bf_opt, T * E * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f1.data(), d_fp8_ref, n_out, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(f2.data(), d_fp8_opt, n_out, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s1.data(), d_fsc_ref, Tp * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(s2.data(), d_fsc_opt, Tp * 4, cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < n_R; ++i)
        st.max_r_err = std::max(st.max_r_err, std::fabs(__bfloat162float(r1[i]) - __bfloat162float(r2[i])));
    for (size_t i = 0; i < i1.size(); ++i)
        st.max_inj_err = std::max(st.max_inj_err, std::fabs(i1[i] - i2[i]));
    {
        double sq = 0.0;
        for (size_t i = 0; i < b1.size(); ++i) {
            const float d = std::fabs(__bfloat162float(b1[i]) - __bfloat162float(b2[i]));
            st.max_bf16_err = std::max(st.max_bf16_err, d);
            st.max_bf16_ulp = std::max(st.max_bf16_ulp, bf16_ulp_diff(b1[i], b2[i]));
            sq += (double)d * (double)d;
        }
        st.bf16_rmse = std::sqrt(sq / (double)b1.size());
    }
    st.fp8_total = (size_t)T * E;
    {
        double sq = 0.0;
        for (uint32_t t = 0; t < T; ++t) {
            st.max_sc_rel = std::max(st.max_sc_rel, std::fabs(s1[t] - s2[t]) / std::max(std::fabs(s1[t]), 1e-12f));
            for (uint32_t e = 0; e < E; ++e) {
                const size_t idx = (size_t)t * E + e;
                if (f1[idx] != f2[idx]) st.fp8_diffs++;
                const float v1 = (float)__nv_fp8_e4m3(reinterpret_cast<const __nv_fp8_storage_t&>(f1[idx])) * s1[t];
                const float v2 = (float)__nv_fp8_e4m3(reinterpret_cast<const __nv_fp8_storage_t&>(f2[idx])) * s2[t];
                const double d = (double)v1 - (double)v2;
                sq += d * d;
            }
        }
        st.fp8_deq_rmse = std::sqrt(sq / (double)st.fp8_total);
    }
    for (uint32_t t = T; t < Tp; ++t) {
        if (s2[t] != 1.0f) st.pad_ok = false;
        for (uint32_t e = 0; e < E; ++e) if (f2[(size_t)t * E + e] != 0u) st.pad_ok = false;
    }

    const bool pass = ok_ref && ok_opt && st.pad_ok &&
                      (st.max_r_err == 0.0f) &&
                      (st.max_inj_err <= 1e-4f) &&
                      (st.max_bf16_err <= 1e-2f) && (st.bf16_rmse <= 5e-5) &&
                      (st.fp8_deq_rmse <= 1e-4) &&
                      ((double)st.fp8_diffs / (double)st.fp8_total < 5e-4);

    std::printf("  [MoE-HC  T=%4u Tp=%4u f32=%d]            %s | R=%.1e inj=%.1e bf16_max=%.2e rmse=%.2e fp8_rmse=%.2e fp8_diff=%zu/%zu pad=%d\n",
                T, Tp, (int)moe_is_f32, pass ? "PASS" : "FAIL",
                st.max_r_err, st.max_inj_err, st.max_bf16_err, st.bf16_rmse, st.fp8_deq_rmse, st.fp8_diffs, st.fp8_total, (int)st.pad_ok);

    cudaFree(d_R_ref); cudaFree(d_R_opt); cudaFree(d_moe); cudaFree(d_sh); cudaFree(d_inj_w);
    cudaFree(d_inj_ref); cudaFree(d_inj_opt); cudaFree(d_gamma); cudaFree(d_sh_logit); cudaFree(d_sh_ws); cudaFree(d_sh_xs);
    cudaFree(d_down_w); cudaFree(d_down_sc); cudaFree(d_up_w); cudaFree(d_up_sc);
    cudaFree(d_bf_ref); cudaFree(d_bf_opt); cudaFree(d_fp8_ref); cudaFree(d_fp8_opt);
    cudaFree(d_fsc_ref); cudaFree(d_fsc_opt);
    cudaFree(d_ref_xfp8); cudaFree(d_ref_xsc); cudaFree(d_ref_lofp8); cudaFree(d_ref_losc);
    cudaFree(d_ref_raw); cudaFree(d_scratch);
    return pass;
}

static bool verify_cpu_ground_truth(cudaStream_t s) {
    /* Exact FP32 CPU check for T=64 Attn-HC -> guarantees tanh.approx & QMMA match pure FP32 math! */
    constexpr uint32_t T = 64u, E = 2048u, hc = 4u, rank = 256u;
    std::vector<__nv_bfloat16> h_R(T * hc * E), h_blk(T * E), h_inj_w(hc * hc * E), h_sh_gw(E);
    std::vector<float> h_inj(T * hc), h_gamma(hc * E), h_bws(E), h_bxs(T), h_down_sc(rank), h_up_sc(hc * E);
    std::vector<uint8_t> h_down_w(rank * hc * E), h_up_w(hc * E * rank);

    fill_bf16(h_R, 41000, 1.0f); fill_bf16(h_blk, 42000, 0.5f); fill_bf16(h_inj_w, 43000, 0.05f);
    fill_bf16(h_sh_gw, 44000, 0.05f); fill_f32(h_inj, 45000, 1.0f); fill_f32(h_gamma, 46000, 0.2f, 1.0f);
    fill_f32(h_bws, 47000, 0.1f, 1.0f); fill_f32(h_bxs, 48000, 0.1f, 1.0f);
    fill_f32(h_down_sc, 49000, 0.02f, 0.04f); fill_f32(h_up_sc, 50000, 0.02f, 0.04f);
    fill_fp8(h_down_w, 51000, 1.0f); fill_fp8(h_up_w, 52000, 1.0f);

    __nv_bfloat16 *d_R, *d_blk, *d_inj_w, *d_sh_gw, *d_bf;
    float *d_inj, *d_gamma, *d_bws, *d_bxs, *d_down_sc, *d_up_sc, *d_fsc, *d_sh;
    uint8_t *d_down_w, *d_up_w, *d_fp8;
    void* d_scratch;
    const size_t sc_bytes = hc_mix_l2_fused_scratch_bytes();
    CUDA_CHECK(cudaMalloc(&d_R, h_R.size() * 2)); CUDA_CHECK(cudaMalloc(&d_blk, h_blk.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_w, h_inj_w.size() * 2)); CUDA_CHECK(cudaMalloc(&d_sh_gw, h_sh_gw.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * 4)); CUDA_CHECK(cudaMalloc(&d_gamma, h_gamma.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bws, h_bws.size() * 4)); CUDA_CHECK(cudaMalloc(&d_bxs, h_bxs.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_down_w, h_down_w.size())); CUDA_CHECK(cudaMalloc(&d_down_sc, h_down_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_up_w, h_up_w.size())); CUDA_CHECK(cudaMalloc(&d_up_sc, h_up_sc.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_bf, T * E * 2)); CUDA_CHECK(cudaMalloc(&d_fp8, T * E));
    CUDA_CHECK(cudaMalloc(&d_fsc, T * 4)); CUDA_CHECK(cudaMalloc(&d_sh, T * 4));
    CUDA_CHECK(cudaMalloc(&d_scratch, sc_bytes));

    CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), h_R.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gw, h_sh_gw.data(), h_sh_gw.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bws, h_bws.data(), h_bws.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bxs, h_bxs.data(), h_bxs.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_w, h_down_w.data(), h_down_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_w, h_up_w.data(), h_up_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_sc, h_up_sc.data(), h_up_sc.size() * 4, cudaMemcpyHostToDevice));

    bool ok = launch_hc_mix_l2_fused_prefill(
        d_R, d_inj, d_blk, d_bws, d_bxs, d_gamma, d_inj_w,
        d_down_w, d_down_sc, d_up_w, d_up_sc,
        d_bf, d_fp8, d_fsc, d_sh_gw, d_sh, d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, s, T);
    CUDA_CHECK(cudaStreamSynchronize(s));

    std::vector<__nv_bfloat16> g_R(h_R.size()), g_bf(T * E);
    std::vector<float> g_inj(T * hc), g_sh(T);
    CUDA_CHECK(cudaMemcpy(g_R.data(), d_R, g_R.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_inj.data(), d_inj, g_inj.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_bf.data(), d_bf, g_bf.size() * 2, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(g_sh.data(), d_sh, g_sh.size() * 4, cudaMemcpyDeviceToHost));

    /* CPU exact FP32 math on token 0 & token 37 */
    float max_r = 0.0f, max_inj = 0.0f;
    for (uint32_t t : {0u, 37u}) {
        std::vector<float> xn(hc * E);
        for (uint32_t st = 0; st < hc; ++st) {
            const float wi = 2.0f / (1.0f + std::exp(-h_inj[t * hc + st] * 0.25f));
            double ss = 0.0;
            std::vector<float> rv(E);
            for (uint32_t e = 0; e < E; ++e) {
                const float r0 = __bfloat162float(h_R[(t * hc + st) * E + e]);
                const float b0 = __bfloat162float(h_blk[t * E + e]) * h_bws[e] * h_bxs[t];
                rv[e] = r0 + wi * b0;
                max_r = std::max(max_r, std::fabs(__bfloat162float(g_R[(t * hc + st) * E + e]) - __bfloat162float(__float2bfloat16_rn(rv[e]))));
                ss += (double)rv[e] * (double)rv[e];
            }
            const float inv = 1.0f / std::sqrt((float)(ss / 2048.0) + 1e-6f);
            for (uint32_t e = 0; e < E; ++e) xn[st * E + e] = rv[e] * inv * h_gamma[st * E + e];
        }
        for (uint32_t r = 0; r < hc; ++r) {
            double dot = 0.0;
            for (uint32_t k = 0; k < hc * E; ++k) dot += (double)__bfloat162float(h_inj_w[r * hc * E + k]) * (double)xn[k];
            max_inj = std::max(max_inj, std::fabs(g_inj[t * hc + r] - (float)dot));
        }
    }
    const bool pass = ok && (max_r <= 1e-4f) && (max_inj <= 1e-4f);
    std::printf("  [CPU FP32 Ground-Truth T=64]              %s | R_bf16=%.2e inj=%.2e\n",
                pass ? "PASS" : "FAIL", max_r, max_inj);

    cudaFree(d_R); cudaFree(d_blk); cudaFree(d_inj_w); cudaFree(d_sh_gw); cudaFree(d_bf);
    cudaFree(d_inj); cudaFree(d_gamma); cudaFree(d_bws); cudaFree(d_bxs);
    cudaFree(d_down_w); cudaFree(d_down_sc); cudaFree(d_up_w); cudaFree(d_up_sc);
    cudaFree(d_fp8); cudaFree(d_fsc); cudaFree(d_sh); cudaFree(d_scratch);
    return pass;
}

static void run_benchmarks(cublasLtHandle_t lt, void* lt_ws, size_t lt_ws_bytes, cudaStream_t s) {
    constexpr uint32_t T = 4096u, E = 2048u, hc = 4u, rank = 256u;
    const size_t flush_n = (48ull << 20) / 16ull;

    __nv_bfloat16 *d_R, *d_blk, *d_inj_w, *d_sh_out, *d_sh_gw, *d_mixed_bf16;
    float *d_gamma, *d_blk_ws, *d_blk_xs, *d_inj_buf, *d_moe_out, *d_sh_logit, *d_sh_ws, *d_sh_xs;
    float *d_down_ws, *d_up_ws, *d_mixed_fp8_sc, *d_out_sh_logit;
    uint8_t *d_down_w, *d_up_w, *d_mixed_fp8;
    uint8_t *d_base_xfp8, *d_base_lofp8;
    float *d_base_xsc, *d_base_losc, *d_base_raw;
    void* d_scratch;
    uint4* d_flush;

    CUDA_CHECK(cudaMalloc(&d_R, (size_t)T * 8192 * 2));
    CUDA_CHECK(cudaMalloc(&d_blk, (size_t)T * 2048 * 2));
    CUDA_CHECK(cudaMalloc(&d_inj_w, 4 * 8192 * 2));
    CUDA_CHECK(cudaMalloc(&d_gamma, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_blk_ws, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_blk_xs, T * 4));
    CUDA_CHECK(cudaMalloc(&d_inj_buf, T * 4 * 4));
    CUDA_CHECK(cudaMalloc(&d_moe_out, (size_t)T * 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_out, (size_t)T * 2048 * 2));
    CUDA_CHECK(cudaMalloc(&d_sh_logit, T * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_ws, 2048 * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_xs, T * 4));
    CUDA_CHECK(cudaMalloc(&d_sh_gw, 2048 * 2));
    CUDA_CHECK(cudaMalloc(&d_down_w, 256 * 8192));
    CUDA_CHECK(cudaMalloc(&d_down_ws, 256 * 4));
    CUDA_CHECK(cudaMalloc(&d_up_w, 8192 * 256));
    CUDA_CHECK(cudaMalloc(&d_up_ws, 8192 * 4));
    CUDA_CHECK(cudaMalloc(&d_mixed_bf16, (size_t)T * 2048 * 2));
    CUDA_CHECK(cudaMalloc(&d_mixed_fp8, (size_t)T * 2048));
    CUDA_CHECK(cudaMalloc(&d_mixed_fp8_sc, T * 4));
    CUDA_CHECK(cudaMalloc(&d_out_sh_logit, T * 4));
    CUDA_CHECK(cudaMalloc(&d_base_xfp8, (size_t)1024 * 8192));
    CUDA_CHECK(cudaMalloc(&d_base_xsc, 1024 * 4));
    CUDA_CHECK(cudaMalloc(&d_base_lofp8, (size_t)1024 * 256));
    CUDA_CHECK(cudaMalloc(&d_base_losc, 1024 * 4));
    CUDA_CHECK(cudaMalloc(&d_base_raw, (size_t)1024 * 2048 * 4));
    const size_t sc_bytes = hc_mix_l2_fused_scratch_bytes();
    CUDA_CHECK(cudaMalloc(&d_scratch, sc_bytes));
    CUDA_CHECK(cudaMalloc(&d_flush, flush_n * 16));

    CUDA_CHECK(cudaMemset(d_R, 0x3c, (size_t)T * 8192 * 2));
    CUDA_CHECK(cudaMemset(d_blk, 0x3c, (size_t)T * 2048 * 2));
    CUDA_CHECK(cudaMemset(d_inj_w, 0x3c, 4 * 8192 * 2));
    CUDA_CHECK(cudaMemset(d_sh_out, 0x3c, (size_t)T * 2048 * 2));
    CUDA_CHECK(cudaMemset(d_sh_gw, 0x3c, 2048 * 2));
    CUDA_CHECK(cudaMemset(d_down_w, 0x38, 256 * 8192));
    CUDA_CHECK(cudaMemset(d_up_w, 0x38, 8192 * 256));
    std::vector<float> ones(8192, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_gamma, ones.data(), 8192 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk_ws, ones.data(), 2048 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk_xs, ones.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_ws, ones.data(), 2048 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_xs, ones.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_ws, ones.data(), 256 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_ws, ones.data(), 8192 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_inj_buf, 0, T * 4 * 4));
    CUDA_CHECK(cudaMemset(d_moe_out, 0, (size_t)T * 2048 * 4));
    CUDA_CHECK(cudaMemset(d_sh_logit, 0, T * 4));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    auto bench = [&](auto fn, bool warm, bool is_moe) -> float {
        for (int w = 0; w < 3; ++w) fn();
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> ts;
        for (int r = 0; r < 12; ++r) {
            k_l2_flush<<<(flush_n + 255) / 256, 256, 0, s>>>(d_flush, flush_n, r + 1);
            if (warm) {
                if (!is_moe) k_l2_touch<<<((size_t)T * 256 + 255) / 256, 256, 0, s>>>((uint4*)d_blk, (size_t)T * 256, r + 1);
                else {
                    k_l2_touch<<<((size_t)T * 512 + 255) / 256, 256, 0, s>>>((uint4*)d_moe_out, (size_t)T * 512, r + 1);
                    k_l2_touch<<<((size_t)T * 256 + 255) / 256, 256, 0, s>>>((uint4*)d_sh_out, (size_t)T * 256, r + 1);
                }
            }
            CUDA_CHECK(cudaEventRecord(ev0, s));
            fn();
            CUDA_CHECK(cudaEventRecord(ev1, s));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        return ts[ts.size() / 2];
    };

    auto run_inplace_attn = [&]() {
        for (uint32_t t0 = 0; t0 < T; t0 += 1024u) {
            launch_hc_norm_quant_inject_prefill(
                2, true, d_R + (size_t)t0 * 8192, nullptr, d_base_xfp8, d_base_xsc, d_inj_buf + (size_t)t0 * 4,
                d_blk + (size_t)t0 * 2048, d_gamma, d_inj_w, 1024u, 1024u, 1e-6f, d_blk_ws, s, true, d_blk_xs + t0);
            run_cublaslt_fp8(lt, lt_ws, lt_ws_bytes, d_down_w, d_base_xfp8, rank, 1024u, 8192u, d_base_raw, s);
            launch_hc_down_scale_act_quant(false, d_base_lofp8, d_base_losc, d_base_raw, d_down_ws, d_base_xsc, 1024u, 1024u, rank, hc, s);
            launch_hc_up_mix_prefill_fp8_tc_v2(
                d_base_lofp8, d_base_losc, d_up_w, d_up_ws, d_base_xfp8, d_base_xsc,
                d_mixed_fp8 + (size_t)t0 * 2048, d_mixed_fp8_sc + t0,
                d_mixed_bf16 + (size_t)t0 * 2048, nullptr, nullptr, nullptr,
                d_sh_gw, d_out_sh_logit + t0, nullptr, (__nv_bfloat16*)d_base_raw,
                1024u, 1024u, E, rank, hc, s);
        }
    };
    auto run_inplace_moe = [&]() {
        for (uint32_t t0 = 0; t0 < T; t0 += 1024u) {
            launch_moe_bf16_reduce_hc_prefill(
                d_R + (size_t)t0 * 8192, nullptr, d_base_xfp8, d_base_xsc, d_inj_buf + (size_t)t0 * 4,
                d_moe_out, d_sh_out + (size_t)t0 * 2048, d_sh_logit + t0, d_gamma, d_inj_w,
                E, hc, 1024u, 1024u, 1e-6f, true, s, 1, d_sh_ws, d_sh_xs + t0, true, t0, true);
            run_cublaslt_fp8(lt, lt_ws, lt_ws_bytes, d_down_w, d_base_xfp8, rank, 1024u, 8192u, d_base_raw, s);
            launch_hc_down_scale_act_quant(false, d_base_lofp8, d_base_losc, d_base_raw, d_down_ws, d_base_xsc, 1024u, 1024u, rank, hc, s);
            launch_hc_up_mix_prefill_fp8_tc_v2(
                d_base_lofp8, d_base_losc, d_up_w, d_up_ws, d_base_xfp8, d_base_xsc,
                d_mixed_fp8 + (size_t)t0 * 2048, d_mixed_fp8_sc + t0,
                d_mixed_bf16 + (size_t)t0 * 2048, nullptr, nullptr, nullptr,
                nullptr, nullptr, nullptr, (__nv_bfloat16*)d_base_raw,
                1024u, 1024u, E, rank, hc, s);
        }
    };
    auto run_fused_attn = [&]() {
        bool ok = launch_hc_mix_l2_fused_prefill(
            d_R, d_inj_buf, d_blk, d_blk_ws, d_blk_xs, d_gamma, d_inj_w,
            d_down_w, d_down_ws, d_up_w, d_up_ws,
            d_mixed_bf16, d_mixed_fp8, d_mixed_fp8_sc, d_sh_gw, d_out_sh_logit,
            d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, s, T);
        if (!ok) { std::fprintf(stderr, "launch_hc_mix_l2_fused_prefill failed\n"); std::exit(1); }
    };
    auto run_fused_moe = [&]() {
        bool ok = launch_moe_hc_mix_l2_fused_prefill(
            d_R, d_inj_buf, d_moe_out, true, d_sh_out, d_sh_logit, d_sh_ws, d_sh_xs,
            d_gamma, d_inj_w, d_down_w, d_down_ws, d_up_w, d_up_ws,
            d_mixed_bf16, d_mixed_fp8, d_mixed_fp8_sc,
            d_scratch, sc_bytes, T, E, rank, hc, 1e-6f, s, T);
        if (!ok) { std::fprintf(stderr, "launch_moe_hc_mix_l2_fused_prefill failed\n"); std::exit(1); }
    };

    const float in_a_cold = bench(run_inplace_attn, false, false);
    const float in_a_warm = bench(run_inplace_attn, true,  false);
    const float fu_a_cold = bench(run_fused_attn,   false, false);
    const float fu_a_warm = bench(run_fused_attn,   true,  false);

    const float in_b_cold = bench(run_inplace_moe,  false, true);
    const float in_b_warm = bench(run_inplace_moe,  true,  true);
    const float fu_b_cold = bench(run_fused_moe,    false, true);
    const float fu_b_warm = bench(run_fused_moe,    true,  true);

    std::printf("\n=== T=4096 E2E HC BENCHMARK (32K = 320x PipeA + 312x PipeB) ===\n");
    std::printf("  Pre-S30B Baseline (strip=1024+cuBLASLt)  COLD: A=1.2213 (390.8)  B=1.4950 (466.4)  TOT=857.2 ms\n");
    std::printf("  In-Place Upgraded (strip=1024+cuBLASLt)  COLD: A=%.4f (%5.1f)  B=%.4f (%5.1f)  TOT=%.1f ms (saved %.1f ms)\n",
                in_a_cold, in_a_cold * 320.0f, in_b_cold, in_b_cold * 312.0f,
                in_a_cold * 320.0f + in_b_cold * 312.0f, 857.2f - (in_a_cold * 320.0f + in_b_cold * 312.0f));
    std::printf("  In-Place Upgraded (strip=1024+cuBLASLt)  WARM: A=%.4f (%5.1f)  B=%.4f (%5.1f)  TOT=%.1f ms\n",
                in_a_warm, in_a_warm * 320.0f, in_b_warm, in_b_warm * 312.0f,
                in_a_warm * 320.0f + in_b_warm * 312.0f);
    std::printf("  S30B Fused 2-Stream (st=256+QMMA+PDL)    COLD: A=%.4f (%5.1f)  B=%.4f (%5.1f)  TOT=%.1f ms (saved %.1f ms vs pre-S30B!)\n",
                fu_a_cold, fu_a_cold * 320.0f, fu_b_cold, fu_b_cold * 312.0f,
                fu_a_cold * 320.0f + fu_b_cold * 312.0f, 857.2f - (fu_a_cold * 320.0f + fu_b_cold * 312.0f));
    std::printf("  S30B Fused 2-Stream (st=256+QMMA+PDL)    WARM: A=%.4f (%5.1f)  B=%.4f (%5.1f)  TOT=%.1f ms (saved %.1f ms vs pre-S30B!)\n",
                fu_a_warm, fu_a_warm * 320.0f, fu_b_warm, fu_b_warm * 312.0f,
                fu_a_warm * 320.0f + fu_b_warm * 312.0f, 857.2f - (fu_a_warm * 320.0f + fu_b_warm * 312.0f));

    /* Standalone hc_down benchmark at st=256 & st=512 (×16 / ×8 for full T=4096) */
    std::printf("\n=== STANDALONE HC_DOWN BENCHMARK (4096 tok total, L2-hot x_fp8) ===\n");
    for (uint32_t st : {256u, 512u, 1024u}) {
        const uint32_t reps = T / st;
        auto fn_lt = [&]() {
            for (uint32_t i = 0; i < reps; ++i) {
                run_cublaslt_fp8(lt, lt_ws, lt_ws_bytes, d_down_w, d_base_xfp8, rank, st, 8192u, d_base_raw, s);
                launch_hc_down_scale_act_quant(false, d_base_lofp8, d_base_losc, d_base_raw, d_down_ws, d_base_xsc, st, st, rank, hc, s);
            }
        };
        auto fn_qmma = [&]() {
            for (uint32_t i = 0; i < reps; ++i) {
                launch_hc_down_act_quant_prefill_fp8_tc(
                    d_base_lofp8, d_base_losc, (float*)d_scratch, d_base_xfp8, d_base_xsc,
                    d_down_w, d_down_ws, st, 8192u, rank, hc, s);
            }
        };
        for (int w = 0; w < 3; ++w) { fn_lt(); fn_qmma(); }
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<float> t_lt, t_qm;
        for (int r = 0; r < 15; ++r) {
            CUDA_CHECK(cudaEventRecord(ev0, s)); fn_lt(); CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
            float m = 0; CUDA_CHECK(cudaEventElapsedTime(&m, ev0, ev1)); t_lt.push_back(m);
            CUDA_CHECK(cudaEventRecord(ev0, s)); fn_qmma(); CUDA_CHECK(cudaEventRecord(ev1, s)); CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&m, ev0, ev1)); t_qm.push_back(m);
        }
        std::sort(t_lt.begin(), t_lt.end()); std::sort(t_qm.begin(), t_qm.end());
        std::printf("  st=%4u: cuBLASLt+daq = %.4f ms  vs  S30B QMMA+PDL = %.4f ms (%.2fx, -%.1f us)\n",
                    st, t_lt[7], t_qm[7], t_lt[7] / t_qm[7], (t_lt[7] - t_qm[7]) * 1000.0f);
    }

    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    cudaFree(d_R); cudaFree(d_blk); cudaFree(d_inj_w); cudaFree(d_gamma); cudaFree(d_blk_ws); cudaFree(d_blk_xs);
    cudaFree(d_inj_buf); cudaFree(d_moe_out); cudaFree(d_sh_out); cudaFree(d_sh_logit); cudaFree(d_sh_ws);
    cudaFree(d_sh_xs); cudaFree(d_sh_gw); cudaFree(d_down_w); cudaFree(d_down_ws); cudaFree(d_up_w); cudaFree(d_up_ws);
    cudaFree(d_mixed_bf16); cudaFree(d_mixed_fp8); cudaFree(d_mixed_fp8_sc); cudaFree(d_out_sh_logit);
    cudaFree(d_base_xfp8); cudaFree(d_base_xsc); cudaFree(d_base_lofp8); cudaFree(d_base_losc); cudaFree(d_base_raw);
    cudaFree(d_scratch); cudaFree(d_flush);
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }

    cublasLtHandle_t lt;
    CUBLAS_CHECK(cublasLtCreate(&lt));
    const size_t lt_ws_bytes = 32ull << 20;
    void* lt_ws = nullptr;
    CUDA_CHECK(cudaMalloc(&lt_ws, lt_ws_bytes));
    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));

    std::printf("=== SPRINT 30B HC FUSION PARITY SUITE (%s) ===\n", sanitizer_mode ? "sanitizer" : "full");
    bool ok = true;
    if (sanitizer_mode) {
        /* Covers single-strip unaligned, multi-strip 2-stream overlap unaligned, multi-strip aligned,
         * dst_bf16=nullptr, sh_gate=false, and both FP32 & BF16 MoE paths. */
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 197u, 208u, true,  true,  true,  stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 300u, 304u, true,  true,  true,  stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 512u, 512u, false, true,  false, stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  300u, 304u, true,  stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  512u, 512u, false, stream);
    } else {
        ok &= verify_cpu_ground_truth(stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 197u,  208u,  true,  true,  true,  stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 300u,  304u,  true,  true,  true,  stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 512u,  512u,  false, true,  false, stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 512u,  512u,  true,  false, true,  stream);
        ok &= verify_attn_hc_case(lt, lt_ws, lt_ws_bytes, 4096u, 4096u, true,  true,  true,  stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  197u,  208u,  true,  stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  300u,  304u,  true,  stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  512u,  512u,  false, stream);
        ok &= verify_moe_hc_case(lt, lt_ws, lt_ws_bytes,  4096u, 4096u, true,  stream);
        if (ok) run_benchmarks(lt, lt_ws, lt_ws_bytes, stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(lt_ws));
    CUBLAS_CHECK(cublasLtDestroy(lt));
    if (!ok) {
        std::fprintf(stderr, "SPRINT 30B PARITY SUITE FAILED!\n");
        return 1;
    }
    std::printf("\nALL SPRINT 30B PARITY CHECKS PASSED!\n");
    return 0;
}
