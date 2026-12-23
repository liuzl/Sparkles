/*
 * Track 34C: Qwen4-35B-A3B Structural Cold Prefill Leap
 * Unit Parity, CUDA-Graph Capture, Microbench (M=512, 1024, 2048, 4096),
 * and Compute-Sanitizer (--sanitizer, < 2 GiB) Verification Suite.
 *
 * Clean-room MIT license.
 */

#include "qwen4_kernels.h"
#include "kernels_nvfp4_prefill_2term.h"
#include "kernels_dense_rht_nvfp4.h"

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
#include <random>
#include <vector>

#define CUDA_OK(call)                                                                           \
    do {                                                                                        \
        cudaError_t _e = (call);                                                                \
        if (_e != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                  \
                         cudaGetErrorString(_e));                                               \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

#define LT_OK(call)                                                                             \
    do {                                                                                        \
        cublasStatus_t _s = (call);                                                             \
        if (_s != CUBLAS_STATUS_SUCCESS) {                                                      \
            std::fprintf(stderr, "cuBLASLt error %s:%d: %d\n", __FILE__, __LINE__, (int)_s);    \
            std::exit(1);                                                                       \
        }                                                                                       \
    } while (0)

namespace {

struct GpuBuf {
    void*  ptr   = nullptr;
    size_t bytes = 0;

    void alloc(size_t b) {
        free();
        bytes = (b + 255ull) & ~255ull;
        if (bytes == 0) bytes = 256;
        CUDA_OK(cudaMalloc(&ptr, bytes));
    }
    void zero() {
        if (ptr && bytes) CUDA_OK(cudaMemset(ptr, 0, bytes));
    }
    void free() {
        if (ptr) {
            cudaFree(ptr);
            ptr   = nullptr;
            bytes = 0;
        }
    }
    ~GpuBuf() { free(); }
};

struct CublasLtFp8Runner {
    cublasLtHandle_t handle = nullptr;
    void*            ws     = nullptr;
    size_t           ws_sz  = 16ull << 20;

    void init() {
        LT_OK(cublasLtCreate(&handle));
        CUDA_OK(cudaMalloc(&ws, ws_sz));
    }
    void destroy() {
        if (ws) { cudaFree(ws); ws = nullptr; }
        if (handle) { cublasLtDestroy(handle); handle = nullptr; }
    }
    ~CublasLtFp8Runner() { destroy(); }

    /* Computes C[M, N] (BF16 row-major) = A_x[M, K] (FP8) @ B_w[N, K]^T (FP8).
     * Column-major cuBLASLt view: C_cm[N, M] = op(W)[N, K] * op(X)[K, M] with transA=T, transB=N. */
    void run_fp8_to_bf16(
        const uint8_t* d_w_nk,
        const uint8_t* d_x_mk,
        __nv_bfloat16* d_c_mn,
        uint32_t       N,
        uint32_t       M,
        uint32_t       K,
        cudaStream_t   stream)
    {
        cublasLtMatmulDesc_t   op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
        LT_OK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        LT_OK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        LT_OK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

        LT_OK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8F_E4M3, K, N, K));
        LT_OK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8F_E4M3, K, M, K));
        LT_OK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF,    N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        LT_OK(cublasLtMatmulPreferenceCreate(&pref));
        LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
        cublasLtMatmulHeuristicResult_t res{};
        int returned = 0;
        LT_OK(cublasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned));
        if (returned == 0) {
            std::fprintf(stderr, "cuBLASLt FP8 heuristic failed for N=%u M=%u K=%u\n", N, M, K);
            std::exit(1);
        }
        const float alpha = 1.0f, beta = 0.0f;
        LT_OK(cublasLtMatmul(handle, op_desc, &alpha, d_w_nk, a_desc, d_x_mk, b_desc, &beta,
                             d_c_mn, c_desc, d_c_mn, c_desc, &res.algo, ws, ws_sz, stream));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(c_desc);
        cublasLtMatrixLayoutDestroy(b_desc);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatmulDescDestroy(op_desc);
    }

    /* Computes C[M, N] (FP32 row-major) = X[M, K] (BF16) @ W[N, K]^T (BF16). */
    void run_bf16_to_f32(
        const __nv_bfloat16* d_w_nk,
        const __nv_bfloat16* d_x_mk,
        float*               d_c_mn,
        uint32_t             N,
        uint32_t             M,
        uint32_t             K,
        cudaStream_t         stream)
    {
        cublasLtMatmulDesc_t   op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
        LT_OK(cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t transA = CUBLAS_OP_T, transB = CUBLAS_OP_N;
        LT_OK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)));
        LT_OK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)));

        LT_OK(cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N, K));
        LT_OK(cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K));
        LT_OK(cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32F,  N, M, N));

        cublasLtMatmulPreference_t pref = nullptr;
        LT_OK(cublasLtMatmulPreferenceCreate(&pref));
        LT_OK(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_sz, sizeof(ws_sz)));
        cublasLtMatmulHeuristicResult_t res{};
        int returned = 0;
        LT_OK(cublasLtMatmulAlgoGetHeuristic(handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 1, &res, &returned));
        if (returned == 0) {
            std::fprintf(stderr, "cuBLASLt BF16->F32 heuristic failed for N=%u M=%u K=%u\n", N, M, K);
            std::exit(1);
        }
        const float alpha = 1.0f, beta = 0.0f;
        LT_OK(cublasLtMatmul(handle, op_desc, &alpha, d_w_nk, a_desc, d_x_mk, b_desc, &beta,
                             d_c_mn, c_desc, d_c_mn, c_desc, &res.algo, ws, ws_sz, stream));
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(c_desc);
        cublasLtMatrixLayoutDestroy(b_desc);
        cublasLtMatrixLayoutDestroy(a_desc);
        cublasLtMatmulDescDestroy(op_desc);
    }
};

template <typename Fn>
static double time_us_median(Fn&& fn, cudaStream_t stream, int warmup, int reps, bool use_graph = false) {
    cudaGraph_t     graph = nullptr;
    cudaGraphExec_t exec  = nullptr;
    if (use_graph) {
        CUDA_OK(cudaStreamSynchronize(stream));
        CUDA_OK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeRelaxed));
        fn();
        CUDA_OK(cudaStreamEndCapture(stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, 0));
    }
    auto run_once = [&]() {
        if (use_graph) CUDA_OK(cudaGraphLaunch(exec, stream));
        else fn();
    };
    for (int i = 0; i < warmup; ++i) run_once();
    CUDA_OK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    std::vector<double> samples;
    samples.reserve(reps);
    for (int i = 0; i < reps; ++i) {
        CUDA_OK(cudaEventRecord(ev0, stream));
        run_once();
        CUDA_OK(cudaEventRecord(ev1, stream));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
        samples.push_back(static_cast<double>(ms) * 1000.0);
    }
    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    if (exec)  CUDA_OK(cudaGraphExecDestroy(exec));
    if (graph) CUDA_OK(cudaGraphDestroy(graph));
    std::sort(samples.begin(), samples.end());
    return samples[samples.size() / 2];
}

struct ErrStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
};

static ErrStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ErrStats s{};
    double err2 = 0.0, ref2 = 0.0, b2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = __bfloat162float(a[i]);
        const double vb = __bfloat162float(b[i]);
        const double d  = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += va * va;
        b2   += vb * vb;
        dot  += va * vb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (ref2 > 0.0 && b2 > 0.0) ? (dot / std::sqrt(ref2 * b2)) : 1.0;
    return s;
}

static ErrStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ErrStats s{};
    double err2 = 0.0, ref2 = 0.0, b2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i];
        const double vb = b[i];
        const double d  = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += va * va;
        b2   += vb * vb;
        dot  += va * vb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (ref2 > 0.0 && b2 > 0.0) ? (dot / std::sqrt(ref2 * b2)) : 1.0;
    return s;
}

static void fill_bf16_rand(std::vector<__nv_bfloat16>& v, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    for (auto& x : v) x = __float2bfloat16_rn(dist(rng));
}

static void fill_f32_rand(std::vector<float>& v, uint32_t seed, float lo, float hi) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (auto& x : v) x = dist(rng);
}

static void fill_fp8_rand(std::vector<uint8_t>& v, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (auto& x : v) {
        __nv_fp8_e4m3 f(dist(rng));
        x = f.__x;
    }
}

static void fill_nvfp4_rand(std::vector<uint8_t>& q, std::vector<uint8_t>& sf, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> u8(0, 255);
    for (auto& x : q) x = static_cast<uint8_t>(u8(rng));
    /* Valid positive UE4M3 scales in [0x20..0x48] (~0.125 .. 3.0) */
    std::uniform_int_distribution<uint32_t> sc(0x28, 0x44);
    for (auto& x : sf) x = static_cast<uint8_t>(sc(rng));
}

/* ============================================================================
 * 1. HC Residual Suite (Attn HC & MoE HC): Parity + Eager + CUDA-Graph Bench
 * ============================================================================ */
static bool run_hc_suite(bool sanitizer, cudaStream_t stream, CublasLtFp8Runner& lt) {
    std::printf("\n================ [1] HC Residual Suite (Attn & MoE) ================\n");
    const uint32_t E = 2048u, hc = 4u, rank = 256u, hc_dim = E * hc;
    const float eps = 1e-6f;
    const std::vector<uint32_t> Ts = sanitizer ? std::vector<uint32_t>{1024u}
                                               : std::vector<uint32_t>{512u, 1024u, 2048u, 4096u};
    const uint32_t maxT = Ts.back();

    /* Host weights */
    std::vector<float>         h_norm(hc_dim), h_down_sc(rank), h_up_sc(hc_dim);
    std::vector<__nv_bfloat16> h_inj_w(hc * hc_dim), h_sh_gate_w(E);
    std::vector<uint8_t>       h_down_w(rank * hc_dim), h_up_w(hc_dim * rank);
    fill_f32_rand(h_norm, 101, 0.8f, 1.2f);
    fill_f32_rand(h_down_sc, 102, 0.01f, 0.05f);
    fill_f32_rand(h_up_sc, 103, 0.01f, 0.05f);
    fill_bf16_rand(h_inj_w, 104, 0.05f);
    fill_bf16_rand(h_sh_gate_w, 105, 0.05f);
    fill_fp8_rand(h_down_w, 106);
    fill_fp8_rand(h_up_w, 107);

    std::vector<__nv_bfloat16> h_R0(static_cast<size_t>(maxT) * hc_dim);
    std::vector<__nv_bfloat16> h_blk(static_cast<size_t>(maxT) * E);
    std::vector<__nv_bfloat16> h_sh_out(static_cast<size_t>(maxT) * E);
    std::vector<float>         h_moe_f32(static_cast<size_t>(maxT) * E);
    std::vector<float>         h_inj0(static_cast<size_t>(maxT) * hc);
    std::vector<float>         h_sh_gate_logit(maxT);
    fill_bf16_rand(h_R0, 201, 0.5f);
    fill_bf16_rand(h_blk, 202, 0.2f);
    fill_bf16_rand(h_sh_out, 203, 0.2f);
    fill_f32_rand(h_moe_f32, 204, -0.5f, 0.5f);
    fill_f32_rand(h_inj0, 205, -2.0f, 2.0f);
    fill_f32_rand(h_sh_gate_logit, 206, -2.0f, 2.0f);

    GpuBuf d_norm, d_inj_w, d_sh_gate_w, d_down_w, d_down_sc, d_up_w, d_up_sc;
    GpuBuf d_R_ref, d_R_tst, d_blk, d_moe_f32, d_sh_out, d_sh_logit, d_inj_ref, d_inj_tst;
    GpuBuf d_bf_ref, d_bf_tst, d_fp8_ref, d_fp8_tst, d_fp8sc_ref, d_fp8sc_tst;
    GpuBuf d_shg_ref, d_shg_tst, d_scratch;

    d_norm.alloc(h_norm.size() * sizeof(float));
    d_inj_w.alloc(h_inj_w.size() * sizeof(__nv_bfloat16));
    d_sh_gate_w.alloc(h_sh_gate_w.size() * sizeof(__nv_bfloat16));
    d_down_w.alloc(h_down_w.size());
    d_down_sc.alloc(h_down_sc.size() * sizeof(float));
    d_up_w.alloc(h_up_w.size());
    d_up_sc.alloc(h_up_sc.size() * sizeof(float));
    CUDA_OK(cudaMemcpy(d_norm.ptr, h_norm.data(), h_norm.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_inj_w.ptr, h_inj_w.data(), h_inj_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sh_gate_w.ptr, h_sh_gate_w.data(), h_sh_gate_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_down_w.ptr, h_down_w.data(), h_down_w.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_down_sc.ptr, h_down_sc.data(), h_down_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_up_w.ptr, h_up_w.data(), h_up_w.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_up_sc.ptr, h_up_sc.data(), h_up_sc.size() * sizeof(float), cudaMemcpyHostToDevice));

    d_R_ref.alloc(h_R0.size() * sizeof(__nv_bfloat16));
    d_R_tst.alloc(h_R0.size() * sizeof(__nv_bfloat16));
    d_blk.alloc(h_blk.size() * sizeof(__nv_bfloat16));
    d_moe_f32.alloc(h_moe_f32.size() * sizeof(float));
    d_sh_out.alloc(h_sh_out.size() * sizeof(__nv_bfloat16));
    d_sh_logit.alloc(h_sh_gate_logit.size() * sizeof(float));
    d_inj_ref.alloc(h_inj0.size() * sizeof(float));
    d_inj_tst.alloc(h_inj0.size() * sizeof(float));
    d_bf_ref.alloc(static_cast<size_t>(maxT) * E * sizeof(__nv_bfloat16));
    d_bf_tst.alloc(static_cast<size_t>(maxT) * E * sizeof(__nv_bfloat16));
    d_fp8_ref.alloc(static_cast<size_t>(maxT) * E);
    d_fp8_tst.alloc(static_cast<size_t>(maxT) * E);
    d_fp8sc_ref.alloc(maxT * sizeof(float));
    d_fp8sc_tst.alloc(maxT * sizeof(float));
    d_shg_ref.alloc(maxT * sizeof(float));
    d_shg_tst.alloc(maxT * sizeof(float));
    /* Match engine's eng->d_up size: maxT * 8192 * 4 = 128 MiB @ 4096 */
    const size_t sc_bytes = std::max<size_t>(64ull << 20, static_cast<size_t>(maxT) * hc_dim * sizeof(float));
    d_scratch.alloc(sc_bytes);

    CUDA_OK(cudaMemcpy(d_blk.ptr, h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_moe_f32.ptr, h_moe_f32.data(), h_moe_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sh_out.ptr, h_sh_out.data(), h_sh_out.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_sh_logit.ptr, h_sh_gate_logit.data(), h_sh_gate_logit.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Baseline v3.11.0 T_strip=1024 helper (Attn HC) */
    auto run_attn_baseline = [&](uint32_t T, void* R_ptr, float* inj_ptr, __nv_bfloat16* bf_out,
                                 uint8_t* fp8_out, float* fp8sc_out, float* shg_out) {
        const uint32_t strip = 1024u;
        uint8_t* s_xfp8  = static_cast<uint8_t*>(d_scratch.ptr);
        float*   s_xsc   = reinterpret_cast<float*>(s_xfp8 + ((size_t)strip * 8192ull));
        uint8_t* s_lofp8 = reinterpret_cast<uint8_t*>(s_xsc + 1024u);
        float*   s_losc  = reinterpret_cast<float*>(s_lofp8 + ((size_t)strip * 256ull));
        __nv_bfloat16* s_raw = reinterpret_cast<__nv_bfloat16*>(s_losc + 1024u);

        for (uint32_t t0 = 0; t0 < T; t0 += strip) {
            const uint32_t st = std::min(strip, T - t0);
            qwen4::launch_hc_norm_quant_inject_prefill(
                2, true,
                static_cast<__nv_bfloat16*>(R_ptr) + (size_t)t0 * 8192ull,
                nullptr, s_xfp8, s_xsc, inj_ptr + (size_t)t0 * 4ull,
                static_cast<const __nv_bfloat16*>(d_blk.ptr) + (size_t)t0 * 2048ull,
                static_cast<const float*>(d_norm.ptr),
                static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                st, st, eps, nullptr, stream, true, nullptr);
            lt.run_fp8_to_bf16(static_cast<const uint8_t*>(d_down_w.ptr), s_xfp8, s_raw, rank, st, 8192u, stream);
            qwen4::launch_hc_down_scale_act_quant(
                true, s_lofp8, s_losc, s_raw,
                static_cast<const float*>(d_down_sc.ptr), s_xsc, st, st, rank, hc, stream);
            qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
                s_lofp8, s_losc,
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                s_xfp8, s_xsc,
                fp8_out + (size_t)t0 * 2048ull, fp8sc_out + t0,
                bf_out + (size_t)t0 * 2048ull,
                nullptr, nullptr, nullptr,
                static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), shg_out + t0,
                nullptr, s_raw, st, st, E, rank, hc, stream);
        }
    };

    /* Baseline v3.11.0 T_strip=1024 helper (MoE HC) */
    auto run_moe_baseline = [&](uint32_t T, void* R_ptr, float* inj_ptr, __nv_bfloat16* bf_out,
                                uint8_t* fp8_out, float* fp8sc_out) {
        const uint32_t strip = 1024u;
        uint8_t* s_xfp8  = static_cast<uint8_t*>(d_scratch.ptr);
        float*   s_xsc   = reinterpret_cast<float*>(s_xfp8 + ((size_t)strip * 8192ull));
        uint8_t* s_lofp8 = reinterpret_cast<uint8_t*>(s_xsc + 1024u);
        float*   s_losc  = reinterpret_cast<float*>(s_lofp8 + ((size_t)strip * 256ull));
        __nv_bfloat16* s_raw = reinterpret_cast<__nv_bfloat16*>(s_losc + 1024u);

        for (uint32_t t0 = 0; t0 < T; t0 += strip) {
            const uint32_t st = std::min(strip, T - t0);
            qwen4::launch_moe_bf16_reduce_hc_prefill(
                static_cast<__nv_bfloat16*>(R_ptr) + (size_t)t0 * 8192ull,
                nullptr, s_xfp8, s_xsc, inj_ptr + (size_t)t0 * 4ull,
                d_moe_f32.ptr,
                static_cast<const __nv_bfloat16*>(d_sh_out.ptr) + (size_t)t0 * 2048ull,
                static_cast<const float*>(d_sh_logit.ptr) + t0,
                static_cast<const float*>(d_norm.ptr),
                static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                E, hc, st, st, eps, true, stream, 1, nullptr, nullptr, true, t0, true);
            lt.run_fp8_to_bf16(static_cast<const uint8_t*>(d_down_w.ptr), s_xfp8, s_raw, rank, st, 8192u, stream);
            qwen4::launch_hc_down_scale_act_quant(
                true, s_lofp8, s_losc, s_raw,
                static_cast<const float*>(d_down_sc.ptr), s_xsc, st, st, rank, hc, stream);
            qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
                s_lofp8, s_losc,
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                s_xfp8, s_xsc,
                fp8_out + (size_t)t0 * 2048ull, fp8sc_out + t0,
                bf_out + (size_t)t0 * 2048ull,
                nullptr, nullptr, nullptr,
                nullptr, nullptr,
                nullptr, s_raw, st, st, E, rank, hc, stream);
        }
    };

    bool ok = true;
    for (uint32_t T : Ts) {
        if (sanitizer) {
            /* Exercise ALL custom HC kernels (eager + CUDA Graph 2-stream overlap) without cuBLASLt */
            CUDA_OK(cudaMemcpy(d_R_tst.ptr, h_R0.data(), (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
            CUDA_OK(cudaMemcpy(d_inj_tst.ptr, h_inj0.data(), (size_t)T * hc * sizeof(float), cudaMemcpyHostToDevice));
            bool ok_a = qwen4::launch_hc_mix_l2_fused_prefill(
                static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
                static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
                d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
            bool ok_m = qwen4::launch_moe_hc_mix_l2_fused_prefill(
                static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                d_moe_f32.ptr, true,
                static_cast<const __nv_bfloat16*>(d_sh_out.ptr), static_cast<const float*>(d_sh_logit.ptr),
                nullptr, nullptr,
                static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
            CUDA_OK(cudaStreamSynchronize(stream));
            double g_us = time_us_median([&]() {
                qwen4::launch_hc_mix_l2_fused_prefill(
                    static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                    static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
                    static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                    static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                    static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                    static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                    static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                    static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
                    d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                    d_moe_f32.ptr, true,
                    static_cast<const __nv_bfloat16*>(d_sh_out.ptr), static_cast<const float*>(d_sh_logit.ptr),
                    nullptr, nullptr,
                    static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                    static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                    static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                    static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                    static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                    d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
            }, stream, 1, 1, true);
            ok &= (ok_a && ok_m);
            std::printf("  [PASS] HC Sanitizer T=%u ok_attn=%d ok_moe=%d graph_us=%.1f\n",
                        T, (int)ok_a, (int)ok_m, g_us);
            continue;
        }
        /* Parity: Attn HC */
        CUDA_OK(cudaMemcpy(d_R_ref.ptr, h_R0.data(), (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_R_tst.ptr, h_R0.data(), (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_inj_ref.ptr, h_inj0.data(), (size_t)T * hc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_inj_tst.ptr, h_inj0.data(), (size_t)T * hc * sizeof(float), cudaMemcpyHostToDevice));

        run_attn_baseline(T, d_R_ref.ptr, static_cast<float*>(d_inj_ref.ptr),
                          static_cast<__nv_bfloat16*>(d_bf_ref.ptr),
                          static_cast<uint8_t*>(d_fp8_ref.ptr), static_cast<float*>(d_fp8sc_ref.ptr),
                          static_cast<float*>(d_shg_ref.ptr));
        bool fused_ok = qwen4::launch_hc_mix_l2_fused_prefill(
            static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
            static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
            static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
            static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
            static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
            static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
            static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
            static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
            d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> bf_a((size_t)T * E), bf_b((size_t)T * E);
        std::vector<__nv_bfloat16> r_a((size_t)T * hc_dim), r_b((size_t)T * hc_dim);
        std::vector<float>         sh_a(T), sh_b(T), ij_a((size_t)T * hc), ij_b((size_t)T * hc);
        CUDA_OK(cudaMemcpy(bf_a.data(), d_bf_ref.ptr, bf_a.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(bf_b.data(), d_bf_tst.ptr, bf_b.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(r_a.data(),  d_R_ref.ptr,  r_a.size() * 2,  cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(r_b.data(),  d_R_tst.ptr,  r_b.size() * 2,  cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(sh_a.data(), d_shg_ref.ptr, T * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(sh_b.data(), d_shg_tst.ptr, T * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ij_a.data(), d_inj_ref.ptr, ij_a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ij_b.data(), d_inj_tst.ptr, ij_b.size() * 4, cudaMemcpyDeviceToHost));

        const ErrStats e_bf = compare_bf16(bf_a, bf_b);
        const ErrStats e_r  = compare_bf16(r_a, r_b);
        const ErrStats e_sh = compare_f32(sh_a, sh_b);
        const ErrStats e_ij = compare_f32(ij_a, ij_b);
        if (!fused_ok || e_r.rel_l2 > 1e-3 || e_bf.rel_l2 > 2e-2 || e_sh.rel_l2 > 2e-2 || e_ij.rel_l2 > 1e-3) {
            std::printf("  [FAIL] Attn-HC T=%u fused_ok=%d R_rel=%.2e bf_rel=%.2e sh_rel=%.2e inj_rel=%.2e\n",
                        T, (int)fused_ok, e_r.rel_l2, e_bf.rel_l2, e_sh.rel_l2, e_ij.rel_l2);
            ok = false;
        }

        /* Parity: MoE HC */
        CUDA_OK(cudaMemcpy(d_R_ref.ptr, h_R0.data(), (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_R_tst.ptr, h_R0.data(), (size_t)T * hc_dim * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_inj_ref.ptr, h_inj0.data(), (size_t)T * hc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_inj_tst.ptr, h_inj0.data(), (size_t)T * hc * sizeof(float), cudaMemcpyHostToDevice));

        run_moe_baseline(T, d_R_ref.ptr, static_cast<float*>(d_inj_ref.ptr),
                         static_cast<__nv_bfloat16*>(d_bf_ref.ptr),
                         static_cast<uint8_t*>(d_fp8_ref.ptr), static_cast<float*>(d_fp8sc_ref.ptr));
        bool moe_fused_ok = qwen4::launch_moe_hc_mix_l2_fused_prefill(
            static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
            d_moe_f32.ptr, true,
            static_cast<const __nv_bfloat16*>(d_sh_out.ptr), static_cast<const float*>(d_sh_logit.ptr),
            nullptr, nullptr,
            static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
            static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
            static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
            static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
            static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
            d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
        CUDA_OK(cudaStreamSynchronize(stream));

        CUDA_OK(cudaMemcpy(bf_a.data(), d_bf_ref.ptr, bf_a.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(bf_b.data(), d_bf_tst.ptr, bf_b.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(r_a.data(),  d_R_ref.ptr,  r_a.size() * 2,  cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(r_b.data(),  d_R_tst.ptr,  r_b.size() * 2,  cudaMemcpyDeviceToHost));
        const ErrStats em_bf = compare_bf16(bf_a, bf_b);
        const ErrStats em_r  = compare_bf16(r_a, r_b);
        if (!moe_fused_ok || em_r.rel_l2 > 1e-3 || em_bf.rel_l2 > 2e-2) {
            std::printf("  [FAIL] MoE-HC  T=%u fused_ok=%d R_rel=%.2e bf_rel=%.2e\n",
                        T, (int)moe_fused_ok, em_r.rel_l2, em_bf.rel_l2);
            ok = false;
        }

        if (sanitizer) {
            /* Also test graph capture in sanitizer mode */
            double g_us = time_us_median([&]() {
                qwen4::launch_hc_mix_l2_fused_prefill(
                    static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                    static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
                    static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                    static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                    static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                    static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                    static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                    static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
                    d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
            }, stream, 1, 1, true);
            std::printf("  [PASS] HC Sanitizer T=%u R_rel=%.2e bf_rel=%.2e moe_bf_rel=%.2e graph_us=%.1f\n",
                        T, e_r.rel_l2, e_bf.rel_l2, em_bf.rel_l2, g_us);
            continue;
        }

        /* Benchmark Eager & Graph! */
        const int wu = 5, rp = 20;
        double a_base_g = time_us_median([&]() {
            run_attn_baseline(T, d_R_ref.ptr, static_cast<float*>(d_inj_ref.ptr),
                              static_cast<__nv_bfloat16*>(d_bf_ref.ptr),
                              static_cast<uint8_t*>(d_fp8_ref.ptr), static_cast<float*>(d_fp8sc_ref.ptr),
                              static_cast<float*>(d_shg_ref.ptr));
        }, stream, wu, rp, true);
        double a_fus_e = time_us_median([&]() {
            qwen4::launch_hc_mix_l2_fused_prefill(
                static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
                static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
                d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
        }, stream, wu, rp, false);
        double a_fus_g = time_us_median([&]() {
            qwen4::launch_hc_mix_l2_fused_prefill(
                static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_blk.ptr), nullptr, nullptr,
                static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_sh_gate_w.ptr), static_cast<float*>(d_shg_tst.ptr),
                d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
        }, stream, wu, rp, true);

        double m_base_g = time_us_median([&]() {
            run_moe_baseline(T, d_R_ref.ptr, static_cast<float*>(d_inj_ref.ptr),
                             static_cast<__nv_bfloat16*>(d_bf_ref.ptr),
                             static_cast<uint8_t*>(d_fp8_ref.ptr), static_cast<float*>(d_fp8sc_ref.ptr));
        }, stream, wu, rp, true);
        double m_fus_g = time_us_median([&]() {
            qwen4::launch_moe_hc_mix_l2_fused_prefill(
                static_cast<__nv_bfloat16*>(d_R_tst.ptr), static_cast<float*>(d_inj_tst.ptr),
                d_moe_f32.ptr, true,
                static_cast<const __nv_bfloat16*>(d_sh_out.ptr), static_cast<const float*>(d_sh_logit.ptr),
                nullptr, nullptr,
                static_cast<const float*>(d_norm.ptr), static_cast<const __nv_bfloat16*>(d_inj_w.ptr),
                static_cast<const uint8_t*>(d_down_w.ptr), static_cast<const float*>(d_down_sc.ptr),
                static_cast<const uint8_t*>(d_up_w.ptr), static_cast<const float*>(d_up_sc.ptr),
                static_cast<__nv_bfloat16*>(d_bf_tst.ptr),
                static_cast<uint8_t*>(d_fp8_tst.ptr), static_cast<float*>(d_fp8sc_tst.ptr),
                d_scratch.ptr, sc_bytes, T, E, rank, hc, eps, stream, T);
        }, stream, wu, rp, true);

        std::printf("  T=%4u | AttnHC base_G=%6.1fus fused_E=%6.1fus fused_G=%6.1fus (dG=%+6.1fus) | MoEHC base_G=%6.1fus fused_G=%6.1fus (dG=%+6.1fus) | bf_rel=%.2e\n",
                    T, a_base_g, a_fus_e, a_fus_g, a_fus_g - a_base_g,
                    m_base_g, m_fus_g, m_fus_g - m_base_g, e_bf.rel_l2);
    }
    return ok;
}

/* ============================================================================
 * 2. MoE Prefill Suite (Gate+Up + Down + Reduce-HC Handoff)
 * ============================================================================ */
static bool run_moe_suite(bool sanitizer, cudaStream_t stream) {
    std::printf("\n================ [2] MoE Prefill Suite (Gate+Up + Down) ================\n");
    const uint32_t E = sanitizer ? 32u : 256u;
    const uint32_t H = 2048u, I = 512u, top_k = 8u;
    const std::vector<uint32_t> Ms = sanitizer ? std::vector<uint32_t>{1024u}
                                               : std::vector<uint32_t>{512u, 1024u, 2048u, 4096u};
    const uint32_t maxM = Ms.back();

    const size_t wg_bytes   = (size_t)E * I * (H >> 1);
    const size_t wgs_bytes  = (size_t)E * I * (H >> 4);
    const size_t wd_bytes   = (size_t)E * H * (I >> 1);
    const size_t wds_bytes  = (size_t)E * H * (I >> 4);

    std::vector<uint8_t> h_wg(wg_bytes), h_wu(wg_bytes), h_wd(wd_bytes);
    std::vector<uint8_t> h_wgs(wgs_bytes), h_wus(wgs_bytes), h_wds(wds_bytes);
    fill_nvfp4_rand(h_wg, h_wgs, 301);
    fill_nvfp4_rand(h_wu, h_wus, 302);
    fill_nvfp4_rand(h_wd, h_wds, 303);

    std::vector<float> h_gsc(E, 0.02f), h_usc(E, 0.02f), h_dsc(E, 0.02f);
    std::vector<__nv_bfloat16> h_X((size_t)maxM * H);
    fill_bf16_rand(h_X, 304, 0.5f);

    /* Realistic mildly-skewed top_k=8 routing */
    std::vector<int32_t> h_ids((size_t)maxM * top_k);
    std::vector<float>   h_wts((size_t)maxM * top_k);
    std::mt19937 rng(305);
    for (uint32_t t = 0; t < maxM; ++t) {
        uint32_t used[8];
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t ex;
            bool dup;
            do {
                ex  = rng() % E;
                dup = false;
                for (uint32_t j = 0; j < k; ++j) if (used[j] == ex) dup = true;
            } while (dup);
            used[k] = ex;
            h_ids[(size_t)t * top_k + k] = static_cast<int32_t>(ex);
            float w = 0.05f + 0.25f * static_cast<float>(rng() & 1023u) / 1023.0f;
            h_wts[(size_t)t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[(size_t)t * top_k + k] /= wsum;
    }

    GpuBuf d_wg, d_wgs, d_gsc, d_wu, d_wus, d_usc, d_wd, d_wds, d_dsc;
    GpuBuf d_X, d_ids, d_wts, d_Y_ref, d_Y_tst, d_sc;
    d_wg.alloc(wg_bytes);  d_wgs.alloc(wgs_bytes); d_gsc.alloc(E * 4);
    d_wu.alloc(wg_bytes);  d_wus.alloc(wgs_bytes); d_usc.alloc(E * 4);
    d_wd.alloc(wd_bytes);  d_wds.alloc(wds_bytes); d_dsc.alloc(E * 4);
    d_X.alloc((size_t)maxM * H * 2);
    d_ids.alloc((size_t)maxM * top_k * 4);
    d_wts.alloc((size_t)maxM * top_k * 4);
    d_Y_ref.alloc((size_t)maxM * H * 2);
    d_Y_tst.alloc((size_t)maxM * H * 2);
    const size_t sc_bytes = qwen4::nvfp4_2term_moe_scratch_bytes(maxM, top_k, E, H, I);
    d_sc.alloc(sc_bytes);

    CUDA_OK(cudaMemcpy(d_wg.ptr, h_wg.data(), wg_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wgs.ptr, h_wgs.data(), wgs_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_gsc.ptr, h_gsc.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wu.ptr, h_wu.data(), wg_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wus.ptr, h_wus.data(), wgs_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_usc.ptr, h_usc.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wd.ptr, h_wd.data(), wd_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wds.ptr, h_wds.data(), wds_bytes, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_dsc.ptr, h_dsc.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_X.ptr, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_ids.ptr, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_wts.ptr, h_wts.data(), h_wts.size() * 4, cudaMemcpyHostToDevice));

    bool ok = true;
    for (uint32_t M : Ms) {
        /* Reference: layer_idx = 0 (2-term path) vs layer_idx = 10 (1-term opt path) */
        bool ok_2t = qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
            static_cast<const __nv_bfloat16*>(d_X.ptr),
            static_cast<const int32_t*>(d_ids.ptr), static_cast<const float*>(d_wts.ptr),
            static_cast<const uint8_t*>(d_wg.ptr), static_cast<const uint8_t*>(d_wgs.ptr), static_cast<const float*>(d_gsc.ptr),
            static_cast<const uint8_t*>(d_wu.ptr), static_cast<const uint8_t*>(d_wus.ptr), static_cast<const float*>(d_usc.ptr),
            static_cast<const uint8_t*>(d_wd.ptr), static_cast<const uint8_t*>(d_wds.ptr), static_cast<const float*>(d_dsc.ptr),
            (size_t)I * (H >> 4), (size_t)I * (H >> 4), (size_t)H * (I >> 4),
            static_cast<__nv_bfloat16*>(d_Y_ref.ptr),
            static_cast<uint8_t*>(d_sc.ptr), sc_bytes,
            M, top_k, E, H, I, stream, true, false, nullptr, 0u);
        bool ok_1t = qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
            static_cast<const __nv_bfloat16*>(d_X.ptr),
            static_cast<const int32_t*>(d_ids.ptr), static_cast<const float*>(d_wts.ptr),
            static_cast<const uint8_t*>(d_wg.ptr), static_cast<const uint8_t*>(d_wgs.ptr), static_cast<const float*>(d_gsc.ptr),
            static_cast<const uint8_t*>(d_wu.ptr), static_cast<const uint8_t*>(d_wus.ptr), static_cast<const float*>(d_usc.ptr),
            static_cast<const uint8_t*>(d_wd.ptr), static_cast<const uint8_t*>(d_wds.ptr), static_cast<const float*>(d_dsc.ptr),
            (size_t)I * (H >> 4), (size_t)I * (H >> 4), (size_t)H * (I >> 4),
            static_cast<__nv_bfloat16*>(d_Y_tst.ptr),
            static_cast<uint8_t*>(d_sc.ptr), sc_bytes,
            M, top_k, E, H, I, stream, true, false, nullptr, 10u);
        CUDA_OK(cudaStreamSynchronize(stream));
        if (!ok_2t || !ok_1t) {
            std::printf("  [FAIL] MoE M=%u ok_2t=%d ok_1t=%d\n", M, (int)ok_2t, (int)ok_1t);
            ok = false;
            continue;
        }
        std::vector<__nv_bfloat16> y_ref((size_t)M * H), y_tst((size_t)M * H);
        CUDA_OK(cudaMemcpy(y_ref.data(), d_Y_ref.ptr, y_ref.size() * 2, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(y_tst.data(), d_Y_tst.ptr, y_tst.size() * 2, cudaMemcpyDeviceToHost));
        ErrStats es = compare_bf16(y_ref, y_tst);
        if (sanitizer) {
            std::printf("  [PASS] MoE Sanitizer M=%u E=%u 1t_vs_2t rel_l2=%.4f cos=%.6f\n", M, E, es.rel_l2, es.cos_sim);
            continue;
        }
        float* acc_ptr = nullptr;
        double t_1t_skip = time_us_median([&]() {
            qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                static_cast<const __nv_bfloat16*>(d_X.ptr),
                static_cast<const int32_t*>(d_ids.ptr), static_cast<const float*>(d_wts.ptr),
                static_cast<const uint8_t*>(d_wg.ptr), static_cast<const uint8_t*>(d_wgs.ptr), static_cast<const float*>(d_gsc.ptr),
                static_cast<const uint8_t*>(d_wu.ptr), static_cast<const uint8_t*>(d_wus.ptr), static_cast<const float*>(d_usc.ptr),
                static_cast<const uint8_t*>(d_wd.ptr), static_cast<const uint8_t*>(d_wds.ptr), static_cast<const float*>(d_dsc.ptr),
                (size_t)I * (H >> 4), (size_t)I * (H >> 4), (size_t)H * (I >> 4),
                static_cast<__nv_bfloat16*>(d_Y_tst.ptr),
                static_cast<uint8_t*>(d_sc.ptr), sc_bytes,
                M, top_k, E, H, I, stream, true, true, &acc_ptr, 10u);
        }, stream, 3, 10, true);
        std::printf("  M=%4u | MoE-1T(skip_bf16,G)=%7.1fus | 1t_vs_2t rel_l2=%.4f cos=%.6f\n",
                    M, t_1t_skip, es.rel_l2, es.cos_sim);
    }
    return ok;
}

/* ============================================================================
 * 3. Dense NVFP4 1-Term & 2-Term Prefill Suite (Exact Qwen4 Shapes)
 * ============================================================================ */
static bool run_dense_suite(bool sanitizer, cudaStream_t stream) {
    std::printf("\n================ [3] Dense NVFP4 1-Term & 2-Term Suite ================\n");
    struct Shape { const char* name; uint32_t N; uint32_t K; bool is_1t; };
    const std::vector<Shape> shapes = sanitizer
        ? std::vector<Shape>{{"GDN_qkv_1t", 8192u, 2048u, true}, {"GDN_o_2t", 2048u, 4096u, false}}
        : std::vector<Shape>{
              {"GDN_qkv_1t", 8192u, 2048u, true},
              {"GDN_z_1t",   4096u, 2048u, true},
              {"GDN_o_2t",   2048u, 4096u, false},
              {"QSA_q_2t",   8192u, 2048u, false},
              {"GDN_z_2t",   4096u, 2048u, false},
          };
    const std::vector<uint32_t> Ms = sanitizer ? std::vector<uint32_t>{1024u}
                                               : std::vector<uint32_t>{512u, 1024u, 2048u, 4096u};
    const uint32_t maxM = Ms.back();

    GpuBuf d_X, d_W, d_Wsf_rm, d_Wsf_sw, d_Wsf_T, d_Y, d_Y_ref, d_xq_hi, d_xq_lo, d_xsf_2t, d_xsf_1t, d_xsc, d_bm;
    d_X.alloc((size_t)maxM * 4096u * 2);
    d_W.alloc((size_t)8192u * 2048u);
    d_Wsf_rm.alloc((size_t)8192u * 256u);
    d_Wsf_sw.alloc((size_t)8192u * 256u);
    d_Wsf_T.alloc((size_t)32u * 8192u * sizeof(uint2));
    d_Y.alloc((size_t)maxM * 8192u * 2);
    d_Y_ref.alloc((size_t)maxM * 8192u * 2);
    d_xq_hi.alloc((size_t)maxM * 2048u);
    d_xq_lo.alloc((size_t)maxM * 2048u);
    d_xsf_2t.alloc((size_t)32u * maxM * sizeof(uint4));
    d_xsf_1t.alloc((size_t)32u * maxM * sizeof(uint2));
    d_xsc.alloc(maxM * sizeof(float));
    d_bm.alloc(128u * sizeof(uint32_t));

    std::vector<__nv_bfloat16> h_X((size_t)maxM * 4096u);
    std::vector<uint8_t> h_W((size_t)8192u * 2048u), h_Wsf((size_t)8192u * 256u);
    fill_bf16_rand(h_X, 401, 0.5f);
    fill_nvfp4_rand(h_W, h_Wsf, 402);
    CUDA_OK(cudaMemcpy(d_X.ptr, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_W.ptr, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_Wsf_rm.ptr, h_Wsf.data(), h_Wsf.size(), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_Wsf_sw.ptr, h_Wsf.data(), h_Wsf.size(), cudaMemcpyHostToDevice));

    bool ok = true;
    for (const auto& sh : shapes) {
        if (sh.is_1t) {
            qwen4::launch_transpose_nvfp4_scales_rm_to_wsf_T(
                static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                static_cast<uint2*>(d_Wsf_T.ptr), sh.N, sh.K, stream);
        } else {
            qwen4::launch_nvfp4_2term_transpose_wsf_swizzled(
                static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                static_cast<uint2*>(d_Wsf_T.ptr), sh.N, sh.K, stream);
        }
        CUDA_OK(cudaStreamSynchronize(stream));

        for (uint32_t M : Ms) {
            d_bm.zero();
            if (sh.is_1t) {
                qwen4::launch_rht16_bf16_to_nvfp4_1term(
                    static_cast<const __nv_bfloat16*>(d_X.ptr),
                    static_cast<uint8_t*>(d_xq_hi.ptr), static_cast<uint2*>(d_xsf_1t.ptr),
                    static_cast<float*>(d_xsc.ptr), M, sh.K, 0xcafebabeu, stream);
                if (sanitizer) {
                    bool r = qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                        static_cast<const float*>(d_xsc.ptr),
                        static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), M, sh.N, sh.K,
                        nullptr, nullptr, false, 0u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                    std::printf("  [PASS] Dense1T Sanitizer %s M=%u ok=%d\n", sh.name, M, (int)r);
                    ok &= r;
                    continue;
                }
                /* Exact parity check: auto (16w) vs BN128 reference */
                qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                    static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                    static_cast<const float*>(d_xsc.ptr),
                    static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                    static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                    static_cast<__nv_bfloat16*>(d_Y.ptr), M, sh.N, sh.K,
                    nullptr, nullptr, false, 0u, stream);
                qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                    static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                    static_cast<const float*>(d_xsc.ptr),
                    static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                    static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                    static_cast<__nv_bfloat16*>(d_Y_ref.ptr), M, sh.N, sh.K,
                    nullptr, nullptr, false, 128u, stream);
                CUDA_OK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> ya((size_t)M * sh.N), yb((size_t)M * sh.N);
                CUDA_OK(cudaMemcpy(ya.data(), d_Y_ref.ptr, ya.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(yb.data(), d_Y.ptr,     yb.size() * 2, cudaMemcpyDeviceToHost));
                const ErrStats ed = compare_bf16(ya, yb);
                if (ed.rel_l2 > 1e-4) {
                    std::printf("  [FAIL] Dense1T %s M=%u rel_l2=%.2e max_abs=%.2e\n", sh.name, M, ed.rel_l2, ed.max_abs);
                    ok = false;
                }
                double us_auto = time_us_median([&]() {
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                        static_cast<const float*>(d_xsc.ptr),
                        static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), M, sh.N, sh.K,
                        nullptr, nullptr, false, 0u, stream);
                }, stream, 5, 20, true);
                double us_128 = time_us_median([&]() {
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                        static_cast<const float*>(d_xsc.ptr),
                        static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), M, sh.N, sh.K,
                        nullptr, nullptr, false, 128u, stream);
                }, stream, 5, 20, true);
                double us_256 = time_us_median([&]() {
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        static_cast<const uint8_t*>(d_xq_hi.ptr), static_cast<const uint2*>(d_xsf_1t.ptr),
                        static_cast<const float*>(d_xsc.ptr),
                        static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_rm.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), M, sh.N, sh.K,
                        nullptr, nullptr, false, 256u, stream);
                }, stream, 5, 20, true);
                const double tflops = (2.0 * M * sh.N * sh.K) / (us_auto * 1e6);
                std::printf("  %-10s M=%4u N=%4u K=%4u | auto=%6.1fus (%.1f TF) | BN128=%6.1fus | BN256=%6.1fus | rel=%.1e\n",
                            sh.name, M, sh.N, sh.K, us_auto, tflops, us_128, us_256, ed.rel_l2);
            } else {
                qwen4::Nvfp4Act2TermView av{};
                av.x_q_hi    = static_cast<uint8_t*>(d_xq_hi.ptr);
                av.x_q_lo    = static_cast<uint8_t*>(d_xq_lo.ptr);
                av.x_sf_2t_T = static_cast<uint4*>(d_xsf_2t.ptr);
                av.x_scale2  = static_cast<float*>(d_xsc.ptr);
                av.M         = M;
                av.K         = sh.K;
                qwen4::launch_quant_bf16_to_nvfp4_2term(static_cast<const __nv_bfloat16*>(d_X.ptr), av, stream);
                if (sanitizer) {
                    bool r = qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), sh.N, sh.K,
                        nullptr, false, 0u, stream);
                    CUDA_OK(cudaStreamSynchronize(stream));
                    std::printf("  [PASS] Dense2T Sanitizer %s M=%u ok=%d\n", sh.name, M, (int)r);
                    ok &= r;
                    continue;
                }
                qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                    av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                    static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                    static_cast<__nv_bfloat16*>(d_Y.ptr), sh.N, sh.K,
                    nullptr, false, 0u, stream);
                qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                    av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                    static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                    static_cast<__nv_bfloat16*>(d_Y_ref.ptr), sh.N, sh.K,
                    nullptr, false, 128u, stream);
                CUDA_OK(cudaStreamSynchronize(stream));
                std::vector<__nv_bfloat16> ya((size_t)M * sh.N), yb((size_t)M * sh.N);
                CUDA_OK(cudaMemcpy(ya.data(), d_Y_ref.ptr, ya.size() * 2, cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(yb.data(), d_Y.ptr,     yb.size() * 2, cudaMemcpyDeviceToHost));
                const ErrStats ed = compare_bf16(ya, yb);
                if (ed.rel_l2 > 1e-4) {
                    std::printf("  [FAIL] Dense2T %s M=%u rel_l2=%.2e max_abs=%.2e\n", sh.name, M, ed.rel_l2, ed.max_abs);
                    ok = false;
                }
                double us_auto = time_us_median([&]() {
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), sh.N, sh.K,
                        nullptr, false, 0u, stream);
                }, stream, 5, 20, true);
                double us_128 = time_us_median([&]() {
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), sh.N, sh.K,
                        nullptr, false, 128u, stream);
                }, stream, 5, 20, true);
                double us_256 = time_us_median([&]() {
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        av, static_cast<const uint8_t*>(d_W.ptr), static_cast<const uint8_t*>(d_Wsf_sw.ptr),
                        static_cast<const uint2*>(d_Wsf_T.ptr), 0.02f,
                        static_cast<__nv_bfloat16*>(d_Y.ptr), sh.N, sh.K,
                        nullptr, false, 256u, stream);
                }, stream, 5, 20, true);
                const double tflops = (4.0 * M * sh.N * sh.K) / (us_auto * 1e6);
                std::printf("  %-10s M=%4u N=%4u K=%4u | auto=%6.1fus (%.1f eff-TF) | BN128=%6.1fus | BN256=%6.1fus | rel=%.1e\n",
                            sh.name, M, sh.N, sh.K, us_auto, tflops, us_128, us_256, ed.rel_l2);
            }
        }
    }
    return ok;
}

/* ============================================================================
 * 4. Fused Small-Dense BF16 TC Suite (GDN a+b & MoE Router+TopK vs cuBLASLt)
 * ============================================================================ */
static bool run_small_bf16_suite(bool sanitizer, cudaStream_t stream, CublasLtFp8Runner& lt) {
    std::printf("\n================ [4] Fused BF16 TC Suite (GDN a+b & MoE Router+TopK) ================\n");
    const uint32_t E = 2048u, Hv = 32u, NE = 256u, NS = 8u;
    const std::vector<uint32_t> Ms = sanitizer ? std::vector<uint32_t>{256u}
                                               : std::vector<uint32_t>{512u, 1024u, 2048u, 4096u};
    const uint32_t maxM = Ms.back();

    std::vector<__nv_bfloat16> h_X((size_t)maxM * E), h_Wa(Hv * E), h_Wb(Hv * E), h_Wr(NE * E);
    fill_bf16_rand(h_X,  501, 0.5f);
    fill_bf16_rand(h_Wa, 502, 0.1f);
    fill_bf16_rand(h_Wb, 503, 0.1f);
    fill_bf16_rand(h_Wr, 504, 0.1f);

    GpuBuf d_X, d_Wa, d_Wb, d_Wr, d_ga_ref, d_gb_ref, d_ga_tst, d_gb_tst;
    GpuBuf d_logits, d_sel_ref, d_wt_ref, d_sel_tst, d_wt_tst;
    d_X.alloc(h_X.size() * 2);
    d_Wa.alloc(h_Wa.size() * 2);
    d_Wb.alloc(h_Wb.size() * 2);
    d_Wr.alloc(h_Wr.size() * 2);
    d_ga_ref.alloc((size_t)maxM * Hv * 4);
    d_gb_ref.alloc((size_t)maxM * Hv * 4);
    d_ga_tst.alloc((size_t)maxM * Hv * 4);
    d_gb_tst.alloc((size_t)maxM * Hv * 4);
    d_logits.alloc((size_t)maxM * NE * 4);
    d_sel_ref.alloc((size_t)maxM * NS * 4);
    d_wt_ref.alloc((size_t)maxM * NS * 4);
    d_sel_tst.alloc((size_t)maxM * NS * 4);
    d_wt_tst.alloc((size_t)maxM * NS * 4);

    CUDA_OK(cudaMemcpy(d_X.ptr,  h_X.data(),  h_X.size() * 2,  cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_Wa.ptr, h_Wa.data(), h_Wa.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_Wb.ptr, h_Wb.data(), h_Wb.size() * 2, cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_Wr.ptr, h_Wr.data(), h_Wr.size() * 2, cudaMemcpyHostToDevice));

    bool ok = true;
    for (uint32_t M : Ms) {
        if (sanitizer) {
            bool ok_ab = qwen4::launch_gdn_ab_bf16_prefill_tc(
                static_cast<float*>(d_ga_tst.ptr), static_cast<float*>(d_gb_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_Wa.ptr), static_cast<const __nv_bfloat16*>(d_Wb.ptr),
                static_cast<const __nv_bfloat16*>(d_X.ptr), M, Hv, E, stream);
            bool ok_rt = qwen4::launch_moe_router_bf16_topk_prefill_tc(
                static_cast<int32_t*>(d_sel_tst.ptr), static_cast<float*>(d_wt_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_Wr.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                M, NE, NS, E, 0, stream);
            CUDA_OK(cudaStreamSynchronize(stream));
            ok &= (ok_ab && ok_rt);
            std::printf("  [PASS] SmallBF16 Sanitizer M=%u ok_ab=%d ok_rt=%d\n", M, (int)ok_ab, (int)ok_rt);
            continue;
        }
        /* 4A: GDN a+b parity */
        lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wa.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                           static_cast<float*>(d_ga_ref.ptr), Hv, M, E, stream);
        lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wb.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                           static_cast<float*>(d_gb_ref.ptr), Hv, M, E, stream);
        bool ok_ab = qwen4::launch_gdn_ab_bf16_prefill_tc(
            static_cast<float*>(d_ga_tst.ptr), static_cast<float*>(d_gb_tst.ptr),
            static_cast<const __nv_bfloat16*>(d_Wa.ptr), static_cast<const __nv_bfloat16*>(d_Wb.ptr),
            static_cast<const __nv_bfloat16*>(d_X.ptr), M, Hv, E, stream);

        /* 4B: MoE Router+TopK parity */
        lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wr.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                           static_cast<float*>(d_logits.ptr), NE, M, E, stream);
        qwen4::launch_moe_router_topk_ex(
            static_cast<int32_t*>(d_sel_ref.ptr), static_cast<float*>(d_wt_ref.ptr),
            static_cast<const float*>(d_logits.ptr), M, NE, NS, 0, stream);
        bool ok_rt = qwen4::launch_moe_router_bf16_topk_prefill_tc(
            static_cast<int32_t*>(d_sel_tst.ptr), static_cast<float*>(d_wt_tst.ptr),
            static_cast<const __nv_bfloat16*>(d_Wr.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
            M, NE, NS, E, 0, stream);
        CUDA_OK(cudaStreamSynchronize(stream));

        std::vector<float> ga_a((size_t)M * Hv), ga_b((size_t)M * Hv);
        std::vector<float> gb_a((size_t)M * Hv), gb_b((size_t)M * Hv);
        std::vector<int32_t> sel_a((size_t)M * NS), sel_b((size_t)M * NS);
        std::vector<float>   wt_a((size_t)M * NS),  wt_b((size_t)M * NS);
        CUDA_OK(cudaMemcpy(ga_a.data(), d_ga_ref.ptr, ga_a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(ga_b.data(), d_ga_tst.ptr, ga_b.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(gb_a.data(), d_gb_ref.ptr, gb_a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(gb_b.data(), d_gb_tst.ptr, gb_b.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(sel_a.data(), d_sel_ref.ptr, sel_a.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(sel_b.data(), d_sel_tst.ptr, sel_b.size() * 4, cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wt_a.data(),  d_wt_ref.ptr,  wt_a.size() * 4,  cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(wt_b.data(),  d_wt_tst.ptr,  wt_b.size() * 4,  cudaMemcpyDeviceToHost));

        const ErrStats e_ga = compare_f32(ga_a, ga_b);
        const ErrStats e_gb = compare_f32(gb_a, gb_b);
        const ErrStats e_wt = compare_f32(wt_a, wt_b);
        uint32_t id_mismatch = 0u;
        for (size_t i = 0; i < sel_a.size(); ++i) if (sel_a[i] != sel_b[i]) ++id_mismatch;
        if (!ok_ab || !ok_rt || e_ga.rel_l2 > 1e-4 || e_gb.rel_l2 > 1e-4 || e_wt.rel_l2 > 1e-4 || id_mismatch > 0u) {
            std::printf("  [FAIL] SmallBF16 M=%u ok_ab=%d ok_rt=%d ga_rel=%.2e gb_rel=%.2e wt_rel=%.2e id_mis=%u\n",
                        M, (int)ok_ab, (int)ok_rt, e_ga.rel_l2, e_gb.rel_l2, e_wt.rel_l2, id_mismatch);
            ok = false;
        }
        if (sanitizer) {
            std::printf("  [PASS] SmallBF16 Sanitizer M=%u ga_rel=%.1e gb_rel=%.1e wt_rel=%.1e id_mis=%u\n",
                        M, e_ga.rel_l2, e_gb.rel_l2, e_wt.rel_l2, id_mismatch);
            continue;
        }

        double ab_base = time_us_median([&]() {
            lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wa.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                               static_cast<float*>(d_ga_ref.ptr), Hv, M, E, stream);
            lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wb.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                               static_cast<float*>(d_gb_ref.ptr), Hv, M, E, stream);
        }, stream, 5, 20, true);
        double ab_fus = time_us_median([&]() {
            qwen4::launch_gdn_ab_bf16_prefill_tc(
                static_cast<float*>(d_ga_tst.ptr), static_cast<float*>(d_gb_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_Wa.ptr), static_cast<const __nv_bfloat16*>(d_Wb.ptr),
                static_cast<const __nv_bfloat16*>(d_X.ptr), M, Hv, E, stream);
        }, stream, 5, 20, true);
        double rt_base = time_us_median([&]() {
            lt.run_bf16_to_f32(static_cast<const __nv_bfloat16*>(d_Wr.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                               static_cast<float*>(d_logits.ptr), NE, M, E, stream);
            qwen4::launch_moe_router_topk_ex(
                static_cast<int32_t*>(d_sel_ref.ptr), static_cast<float*>(d_wt_ref.ptr),
                static_cast<const float*>(d_logits.ptr), M, NE, NS, 0, stream);
        }, stream, 5, 20, true);
        double rt_fus = time_us_median([&]() {
            qwen4::launch_moe_router_bf16_topk_prefill_tc(
                static_cast<int32_t*>(d_sel_tst.ptr), static_cast<float*>(d_wt_tst.ptr),
                static_cast<const __nv_bfloat16*>(d_Wr.ptr), static_cast<const __nv_bfloat16*>(d_X.ptr),
                M, NE, NS, E, 0, stream);
        }, stream, 5, 20, true);
        std::printf("  M=%4u | GDN_ab: lt=%5.1fus fus=%5.1fus (%+5.1fus) | Router+TopK: lt+k=%5.1fus fus=%5.1fus (%+5.1fus) | rel=%.1e/%.1e mis=%u\n",
                    M, ab_base, ab_fus, ab_fus - ab_base,
                    rt_base, rt_fus, rt_fus - rt_base, e_ga.rel_l2, e_wt.rel_l2, id_mismatch);
    }
    return ok;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer = false;
    bool run_hc = true, run_moe = true, run_dense = true, run_small = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
        else if (std::strcmp(argv[i], "--hc-only") == 0)    { run_hc = true;  run_moe = false; run_dense = false; run_small = false; }
        else if (std::strcmp(argv[i], "--moe-only") == 0)   { run_hc = false; run_moe = true;  run_dense = false; run_small = false; }
        else if (std::strcmp(argv[i], "--dense-only") == 0) { run_hc = false; run_moe = false; run_dense = true;  run_small = false; }
        else if (std::strcmp(argv[i], "--small-only") == 0) { run_hc = false; run_moe = false; run_dense = false; run_small = true;  }
    }

    cudaDeviceProp prop{};
    CUDA_OK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Track 34C Prefill Leap Suite | GPU: %s (SM %d.%d, %d SMs, L2 %.1f MiB) | mode=%s\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                static_cast<double>(prop.l2CacheSize) / (1024.0 * 1024.0),
                sanitizer ? "SANITIZER" : "BENCH+PARITY");

    cudaStream_t stream = nullptr;
    CUDA_OK(cudaStreamCreate(&stream));

    CublasLtFp8Runner lt;
    if (!sanitizer) lt.init();

    bool ok = true;
    if (run_hc)    ok &= run_hc_suite(sanitizer, stream, lt);
    if (run_moe)   ok &= run_moe_suite(sanitizer, stream);
    if (run_dense) ok &= run_dense_suite(sanitizer, stream);
    if (run_small) ok &= run_small_bf16_suite(sanitizer, stream, lt);

    if (!sanitizer) lt.destroy();
    CUDA_OK(cudaStreamDestroy(stream));
    std::printf("\nTrack 34C Suite Result: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
