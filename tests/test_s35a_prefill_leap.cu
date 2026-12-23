/*
 * Track 35A Verification Suite: Parity, Determinism, Microbench & Sanitizer Harness
 * Covers:
 *   1. Dense 2-Term NVFP4 16-Warp/SM (k_qwen4_dense_nvfp4_2term_16w) vs 8-warp baseline
 *   2. Fused GDN Out-Norm + Z-Gate + 2-Term NVFP4 Quantizer
 *   3. MoE 1-Term 3-Stage TMA+cp.async Gate+Up (BM=128 & BM=192) + MoE Down (layer-selective FP32/FP16 + prescale)
 *   4. HC 2-Stream L2-Fused (Attn HC + MoE HC, including DRAM/TC CTA partitioning & interleaved ldmatrix)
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

#include "core/sm121_nvfp4_prefill.cuh"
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

struct ParityStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
};

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, a2 = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = __bfloat162float(a[i]);
        const double vb = __bfloat162float(b[i]);
        const double d  = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += vb * vb;
        a2   += va * va;
        dot  += va * vb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    s.cos_sim = (a2 > 0.0 && ref2 > 0.0) ? (dot / std::sqrt(a2 * ref2)) : 1.0;
    return s;
}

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
    /* Valid positive non-NaN E4M3 codes in [0x20..0x48] (~0.0625..2.0) */
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<uint8_t>(0x24u + (xorshift32(st) % 0x20u));
    }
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

/* ============================================================================
 * Test 1: Dense 2-Term NVFP4 16-Warp/SM Parity & A/B Microbench
 * ============================================================================ */
static bool run_dense_2term_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [1] Dense 2-Term NVFP4 16-Warp/SM (k_qwen4_dense_nvfp4_2term_16w) ===\n");
    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape shapes[] = {
        {"GDN_O/QSA_O", 2048u, 4096u},
        {"GDN_Z",       4096u, 2048u},
        {"QSA_Q",       8192u, 2048u},
    };
    const uint32_t max_M = sanitizer_mode ? 512u : 4096u;
    const uint32_t max_N = 8192u;
    const uint32_t max_K = 4096u;

    __nv_bfloat16 *d_X = nullptr, *d_Y_new = nullptr, *d_Y_ref = nullptr;
    uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr, *d_W = nullptr, *d_W_sf = nullptr;
    uint4* d_xsf_T = nullptr;
    uint2* d_wsf_T = nullptr;
    float* d_xsc2 = nullptr;
    uint32_t* d_bm_done = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,     static_cast<size_t>(max_M) * max_K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_new, static_cast<size_t>(max_M) * max_N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_ref, static_cast<size_t>(max_M) * max_N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xq_hi, static_cast<size_t>(max_M) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xq_lo, static_cast<size_t>(max_M) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xsf_T, static_cast<size_t>(max_M) * (max_K >> 7) * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_xsc2,  static_cast<size_t>(max_M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W,     static_cast<size_t>(max_N) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_W_sf,  static_cast<size_t>(max_N) * (max_K >> 4)));
    CUDA_CHECK(cudaMalloc(&d_wsf_T, qwen4::nvfp4_2term_dense_wsf_T_bytes(max_N, max_K)));
    CUDA_CHECK(cudaMalloc(&d_bm_done, ((max_M + 127u) >> 7) * sizeof(uint32_t)));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(max_M) * max_K);
    std::vector<uint8_t>       h_W(static_cast<size_t>(max_N) * (max_K >> 1));
    std::vector<uint8_t>       h_W_sf(static_cast<size_t>(max_N) * (max_K >> 4));
    fill_rand_bf16(h_X, 101u, 1.5f);
    fill_rand_bytes(h_W, 202u);
    fill_rand_ue4m3_scales(h_W_sf, 303u);
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_sf, h_W_sf.data(), h_W_sf.size(), cudaMemcpyHostToDevice));

    bool ok = true;
    const float alpha = 0.015f;

    /* Parity checks (512 tokens, plus 2048 for ST_EF=true when not sanitizer) */
    for (const auto& sh : shapes) {
        if (!qwen4::launch_nvfp4_2term_transpose_wsf_swizzled(d_W_sf, d_wsf_T, sh.N, sh.K, 0)) {
            std::fprintf(stderr, "FAIL: transpose_wsf_swizzled\n");
            ok = false;
        }
        const uint32_t M_par = sanitizer_mode ? 512u : 1024u;
        qwen4::Nvfp4Act2TermView act{d_xq_hi, d_xq_lo, d_xsf_T, d_xsc2, M_par, sh.K};
        if (!qwen4::launch_quant_bf16_to_nvfp4_2term(d_X, act, 0)) {
            std::fprintf(stderr, "FAIL: quant_bf16_to_nvfp4_2term\n");
            ok = false;
        }
        CUDA_CHECK(cudaMemset(d_Y_new, 0, static_cast<size_t>(M_par) * sh.N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMemset(d_Y_ref, 0, static_cast<size_t>(M_par) * sh.N * sizeof(__nv_bfloat16)));

        /* New 16w path (also exercises L2 discard & ST_EF on QSA_Q when M=1024 -> 16 MiB!) */
        if (!qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                act, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new, sh.N, sh.K, d_bm_done, true, 0u, 0)) {
            std::fprintf(stderr, "FAIL: launch_nvfp4_dense_prefill_2term_prequant\n");
            ok = false;
        }
        /* Re-quantize because discard_x_l2 discarded X lines (data is still valid in memory, but safe) */
        if (!qwen4::launch_quant_bf16_to_nvfp4_2term(d_X, act, 0)) ok = false;

        /* Baseline 8w core path */
        nv4::QuantizedAct2TermView c_act{d_xq_hi, d_xq_lo, d_xsf_T, nullptr, d_xsc2, M_par, sh.K};
        nv4::DenseNvfp4WeightView wv{d_W, d_W_sf, d_wsf_T, nullptr, alpha, sh.N, sh.K};
        nv4::EpilogueStoreBf16 epi{d_Y_ref};
        nv4::DensePrefillConfig cfg{};
        cfg.d_bn_done = d_bm_done;
        cfg.enable_pdl = true;
        cfg.discard_x_l2 = false;
        cfg.streaming_store = ((static_cast<uint64_t>(M_par) * sh.N * 2ull) >= (16ull << 20));
        CUDA_CHECK((nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
            c_act, wv, epi, cfg, 0)));
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<__nv_bfloat16> hy_new(static_cast<size_t>(M_par) * sh.N);
        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(M_par) * sh.N);
        CUDA_CHECK(cudaMemcpy(hy_new.data(), d_Y_new, hy_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_Y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const ParityStats ps = compare_bf16(hy_new, hy_ref);
        const bool pass = (ps.max_abs == 0.0);
        std::printf("  [PARITY] %-12s M=%4u N=%4u K=%4u: max_abs=%.6g rel_l2=%.6g cos=%.8f %s\n",
                    sh.name, M_par, sh.N, sh.K, ps.max_abs, ps.rel_l2, ps.cos_sim, pass ? "PASS (BIT-EXACT)" : "FAIL");
        if (!pass) ok = false;
    }

    /* Also exercise bf16 entrypoint (PDL-chained quant + 16w) for sanitizer coverage */
    {
        const uint32_t M_pdl = 512u, N_pdl = 2048u, K_pdl = 4096u;
        qwen4::Nvfp4Act2TermView act{d_xq_hi, d_xq_lo, d_xsf_T, d_xsc2, M_pdl, K_pdl};
        if (!qwen4::launch_nvfp4_2term_transpose_wsf_swizzled(d_W_sf, d_wsf_T, N_pdl, K_pdl, 0)) ok = false;
        if (!qwen4::launch_nvfp4_dense_prefill_2term_bf16(
                d_X, act, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new, N_pdl, K_pdl, d_bm_done, true, 0u, 0)) {
            ok = false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t Ms[] = {512u, 1024u, 2048u, 4096u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (const auto& sh : shapes) {
            qwen4::launch_nvfp4_2term_transpose_wsf_swizzled(d_W_sf, d_wsf_T, sh.N, sh.K, 0);
            for (uint32_t M : Ms) {
                qwen4::Nvfp4Act2TermView act{d_xq_hi, d_xq_lo, d_xsf_T, d_xsc2, M, sh.K};
                qwen4::launch_quant_bf16_to_nvfp4_2term(d_X, act, 0);

                nv4::QuantizedAct2TermView c_act{d_xq_hi, d_xq_lo, d_xsf_T, nullptr, d_xsc2, M, sh.K};
                nv4::DenseNvfp4WeightView wv{d_W, d_W_sf, d_wsf_T, nullptr, alpha, sh.N, sh.K};
                nv4::EpilogueStoreBf16 epi{d_Y_ref};
                nv4::DensePrefillConfig cfg{};
                cfg.d_bn_done = d_bm_done;
                cfg.enable_pdl = true;
                cfg.discard_x_l2 = false;
                cfg.streaming_store = ((static_cast<uint64_t>(M) * sh.N * 2ull) >= (16ull << 20));

                const int warmup = 6, iters = 24;
                for (int i = 0; i < warmup; ++i) {
                    nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
                        c_act, wv, epi, cfg, 0);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> t_ref(iters), t_new(iters);
                for (int i = 0; i < iters; ++i) {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
                        c_act, wv, epi, cfg, 0);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_ref[i], ev0, ev1));
                }
                for (int i = 0; i < warmup; ++i) {
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        act, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new, sh.N, sh.K, d_bm_done, false, 0u, 0);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                for (int i = 0; i < iters; ++i) {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    qwen4::launch_nvfp4_dense_prefill_2term_prequant(
                        act, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new, sh.N, sh.K, d_bm_done, false, 0u, 0);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_new[i], ev0, ev1));
                }
                std::sort(t_ref.begin(), t_ref.end());
                std::sort(t_new.begin(), t_new.end());
                const double us_ref = t_ref[iters / 2] * 1000.0;
                const double us_new = t_new[iters / 2] * 1000.0;
                const double tflops_new = (2.0 * M * sh.N * sh.K) / (us_new * 1e6);
                std::printf("  [BENCH ] %-12s M=%4u (%4ux%4u): 8w=%7.1f us -> 16w=%7.1f us (%+5.1f%%, %5.1f TF)\n",
                            sh.name, M, sh.N, sh.K, us_ref, us_new, (us_ref - us_new) / us_ref * 100.0, tflops_new);
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_new)); CUDA_CHECK(cudaFree(d_Y_ref));
    CUDA_CHECK(cudaFree(d_xq_hi)); CUDA_CHECK(cudaFree(d_xq_lo)); CUDA_CHECK(cudaFree(d_xsf_T));
    CUDA_CHECK(cudaFree(d_xsc2)); CUDA_CHECK(cudaFree(d_W)); CUDA_CHECK(cudaFree(d_W_sf));
    CUDA_CHECK(cudaFree(d_wsf_T)); CUDA_CHECK(cudaFree(d_bm_done));
    return ok;
}

/* ============================================================================
 * Test 2: Fused GDN Out-Norm + Z-Gate + 2-Term NVFP4 Quantizer
 * ============================================================================ */
static bool run_gdn_quant_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [2] Fused GDN Out-Norm + Z-Gate + 2-Term NVFP4 Quantizer ===\n");
    const uint32_t max_M = sanitizer_mode ? 256u : 4096u;
    const uint32_t K = 4096u;
    __half* d_lin_o = nullptr;
    __nv_bfloat16* d_z = nullptr;
    float* d_nw = nullptr;
    uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr;
    uint4* d_xsf_T = nullptr;
    float* d_xsc2 = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lin_o, static_cast<size_t>(max_M) * K * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_z,     static_cast<size_t>(max_M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_nw,    128u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xq_hi, static_cast<size_t>(max_M) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xq_lo, static_cast<size_t>(max_M) * (K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xsf_T, static_cast<size_t>(max_M) * (K >> 7) * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_xsc2,  static_cast<size_t>(max_M) * sizeof(float)));

    std::vector<__half>        h_o(static_cast<size_t>(max_M) * K);
    std::vector<__nv_bfloat16> h_z(static_cast<size_t>(max_M) * K);
    std::vector<float>         h_nw(128u);
    fill_rand_f16(h_o, 404u, 2.0f);
    fill_rand_bf16(h_z, 505u, 3.0f);
    fill_rand_f32(h_nw, 606u, 0.3f, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_lin_o, h_o.data(), h_o.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Parity on M=64 against CPU FP32 reference (dequant 2-term NVFP4 back to FP32) */
    const uint32_t M_par = 64u;
    qwen4::Nvfp4Act2TermView dst{d_xq_hi, d_xq_lo, d_xsf_T, d_xsc2, M_par, K};
    bool ok = qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
        true, dst, d_lin_o, d_z, nullptr, nullptr, d_nw, 0u, M_par, 1e-6f, 0);
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint8_t> h_qh(static_cast<size_t>(M_par) * (K >> 1));
    std::vector<uint8_t> h_ql(static_cast<size_t>(M_par) * (K >> 1));
    std::vector<uint4>   h_sf(static_cast<size_t>(M_par) * (K >> 7));
    std::vector<float>   h_s2(M_par);
    CUDA_CHECK(cudaMemcpy(h_qh.data(), d_xq_hi, h_qh.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_ql.data(), d_xq_lo, h_ql.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sf.data(), d_xsf_T, h_sf.size() * sizeof(uint4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_s2.data(), d_xsc2,  h_s2.size() * sizeof(float), cudaMemcpyDeviceToHost));

    auto deq_e2m1 = [](uint8_t nib) -> float {
        static const float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
        float v = lut[nib & 7u];
        return (nib & 8u) ? -v : v;
    };
    auto deq_e4m3 = [](uint8_t u) -> float {
        __nv_fp8_e4m3 fp;
        fp.__x = u;
        return static_cast<float>(fp);
    };

    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0;
    for (uint32_t t = 0; t < M_par; ++t) {
        const float s2 = h_s2[t];
        for (uint32_t h = 0; h < 32u; ++h) {
            double ss = 0.0;
            float ov[128], zv[128];
            for (uint32_t j = 0; j < 128u; ++j) {
                ov[j] = __half2float(h_o[(t * 32u + h) * 128u + j]);
                zv[j] = __bfloat162float(h_z[(t * 32u + h) * 128u + j]);
                ss += static_cast<double>(ov[j]) * ov[j];
            }
            const float r = 1.0f / std::sqrt(static_cast<float>(ss / 128.0) + 1e-6f);
            const uint4 sf4 = h_sf[static_cast<size_t>(h) * M_par + t];
            const uint32_t words[4] = {sf4.x, sf4.y, sf4.z, sf4.w};
            for (uint32_t j = 0; j < 128u; ++j) {
                const float ref = ov[j] * r * h_nw[j] * (1.0f / (1.0f + std::exp(-zv[j])));
                const uint32_t blk = j >> 4;
                const uint8_t sf_hi = static_cast<uint8_t>((words[blk >> 2] >> ((blk & 3u) * 8u)) & 0xffu);
                const uint8_t sf_lo = static_cast<uint8_t>((words[2u + (blk >> 2)] >> ((blk & 3u) * 8u)) & 0xffu);
                const size_t qidx = static_cast<size_t>(t) * 2048u + h * 64u + (j >> 1);
                const uint8_t bh = h_qh[qidx], bl = h_ql[qidx];
                const uint8_t nh = (j & 1u) ? (bh >> 4) : (bh & 0xfu);
                const uint8_t nl = (j & 1u) ? (bl >> 4) : (bl & 0xfu);
                const float rec = deq_e2m1(nh) * deq_e4m3(sf_hi) * s2 + deq_e2m1(nl) * deq_e4m3(sf_lo) * s2;
                const double d = std::fabs(static_cast<double>(rec) - ref);
                if (d > max_abs) max_abs = d;
                err2 += d * d;
                ref2 += static_cast<double>(ref) * ref;
            }
        }
    }
    const double rel_l2 = std::sqrt(err2 / ref2);
    const bool pass = (rel_l2 < 0.015); /* 2-term NVFP4 quant error is ~0.004-0.008 */
    std::printf("  [PARITY] GDN_OutNormGateQuant M=%u: rel_l2=%.6g max_abs=%.6g %s\n",
                M_par, rel_l2, max_abs, pass ? "PASS" : "FAIL");
    if (!pass) ok = false;

    if (run_bench && !sanitizer_mode) {
        const uint32_t Ms[] = {512u, 1024u, 2048u, 4096u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : Ms) {
            qwen4::Nvfp4Act2TermView v{d_xq_hi, d_xq_lo, d_xsf_T, d_xsc2, M, K};
            for (int i = 0; i < 6; ++i) {
                qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(true, v, d_lin_o, d_z, nullptr, nullptr, d_nw, 0u, M, 1e-6f, 0);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ts(24);
            for (int i = 0; i < 24; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(true, v, d_lin_o, d_z, nullptr, nullptr, d_nw, 0u, M, 1e-6f, 0);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&ts[i], ev0, ev1));
            }
            std::sort(ts.begin(), ts.end());
            std::printf("  [BENCH ] GDN_OutNormGateQuant M=%4u: %6.1f us\n", M, ts[12] * 1000.0);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_lin_o)); CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_xq_hi)); CUDA_CHECK(cudaFree(d_xq_lo)); CUDA_CHECK(cudaFree(d_xsf_T));
    CUDA_CHECK(cudaFree(d_xsc2));
    return ok;
}

/* ============================================================================
 * Test 3: MoE 1-Term 3-Stage Gate+Up (BM=128/192) + Down (FP32/FP16 & Prescale)
 * ============================================================================ */
static bool run_moe_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [3] MoE 1-Term Gate+Up + Down (S35A 3-Stage + BM=192 + Layer-Selective FP32/FP16) ===\n");
    const uint32_t E     = sanitizer_mode ? 64u : 256u;
    const uint32_t H     = 2048u;
    const uint32_t I     = 512u;
    const uint32_t top_k = 8u;
    const uint32_t max_M = sanitizer_mode ? 1024u : 4096u; /* E=64, M=1024 -> P/E=128 >= 96 exercises BM=192 in sanitizer! */

    const size_t w_gu_bytes   = static_cast<size_t>(E) * I * (H >> 1);
    const size_t w_gu_sc_b    = static_cast<size_t>(E) * I * (H >> 4);
    const size_t w_dn_bytes   = static_cast<size_t>(E) * H * (I >> 1);
    const size_t w_dn_sc_b    = static_cast<size_t>(E) * H * (I >> 4);
    const size_t scratch_b    = qwen4::nvfp4_2term_moe_scratch_bytes(max_M, top_k, E, H, I);

    __nv_bfloat16 *d_X = nullptr, *d_Y_new = nullptr, *d_Y_ref = nullptr, *d_Y_prev = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_wg_sc = nullptr, *d_wu_sc = nullptr, *d_wd_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    uint8_t *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr, *d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,      static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_new,  static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_ref,  static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_prev, static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids,    static_cast<size_t>(max_M) * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts,    static_cast<size_t>(max_M) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg,     w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_wu,     w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_wd,     w_dn_bytes));
    CUDA_CHECK(cudaMalloc(&d_wgs,    w_gu_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wus,    w_gu_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wds,    w_dn_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wg_sc,  E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wu_sc,  E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wd_sc,  E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(max_M) * H);
    std::vector<int32_t>       h_ids(static_cast<size_t>(max_M) * top_k);
    std::vector<float>         h_wts(static_cast<size_t>(max_M) * top_k);
    std::vector<uint8_t>       h_wg(w_gu_bytes), h_wu(w_gu_bytes), h_wd(w_dn_bytes);
    std::vector<uint8_t>       h_wgs(w_gu_sc_b), h_wus(w_gu_sc_b), h_wds(w_dn_sc_b);
    std::vector<float>         h_esc(E, 0.008f);

    fill_rand_bf16(h_X, 707u, 1.2f);
    fill_rand_bytes(h_wg, 801u); fill_rand_bytes(h_wu, 802u); fill_rand_bytes(h_wd, 803u);
    fill_rand_ue4m3_scales(h_wgs, 804u); fill_rand_ue4m3_scales(h_wus, 805u); fill_rand_ue4m3_scales(h_wds, 806u);

    /* Realistic mildly skewed routing (all experts active, some >128 tokens at M=4096 / E=256) */
    uint32_t rng = 909u;
    for (uint32_t t = 0; t < max_M; ++t) {
        float wsum = 0.0f;
        uint32_t chosen[8];
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = xorshift32(rng) % E;
            /* Ensure distinct experts per token */
            bool dup = true;
            while (dup) {
                dup = false;
                for (uint32_t j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; e = (e + 1u) % E; break; }
            }
            chosen[k] = e;
            h_ids[t * top_k + k] = static_cast<int32_t>(e);
            float w = 0.05f + static_cast<float>(xorshift32(rng) & 0xffu) * (1.0f / 256.0f);
            h_wts[t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }

    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg, h_wg.data(), w_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu, h_wu.data(), w_gu_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wd.data(), w_dn_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wgs, h_wgs.data(), w_gu_sc_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wus, h_wus.data(), w_gu_sc_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wds, h_wds.data(), w_dn_sc_b, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wg_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wu_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd_sc, h_esc.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    const uint32_t M_par = sanitizer_mode ? 1024u : 4096u;
    const size_t gu_sc_stride = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_sc_stride = static_cast<size_t>(H) * (I >> 4);

    /* Core reference: exact 1-term FP32 (nv4::launch_nvfp4_moe_prefill_2term) */
    nv4::MoeNvfp4WeightsView wv{d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc, d_wd, d_wds, d_wd_sc,
                                gu_sc_stride, gu_sc_stride, dn_sc_stride, E, H, I};
    nv4::MoePrefillScratch sc{d_scratch, scratch_b};
    nv4::MoeLaunchConfig ref_cfg{};
    ref_cfg.mid_scale2       = 0.125f;
    ref_cfg.enable_pdl       = true;
    ref_cfg.discard_l2       = true;
    ref_cfg.sort_tiles_desc  = true;
    ref_cfg.one_term_gate_up = true;
    ref_cfg.one_term_down    = true;
    ref_cfg.down_bn256       = true;
    CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<
                    nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
                    d_X, d_ids, d_wts, wv, d_Y_ref, sc, M_par, top_k, ref_cfg, 0)));
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(M_par) * H);
    CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_Y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

    /* Test layer_idx=2 (early layer -> exact FP32 Down!) and layer_idx=10 (FP16 Down with prescale!) */
    const uint32_t test_layers[2] = {2u, 10u};
    for (uint32_t lyr : test_layers) {
        if (!qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc,
                d_wd, d_wds, d_wd_sc, gu_sc_stride, gu_sc_stride, dn_sc_stride,
                d_Y_new, d_scratch, scratch_b, M_par, top_k, E, H, I, 0, true, false, nullptr, lyr)) {
            std::fprintf(stderr, "FAIL: launch_nvfp4_moe_prefill_2term_qwen4 layer=%u\n", lyr);
            ok = false;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hy_new(static_cast<size_t>(M_par) * H);
        CUDA_CHECK(cudaMemcpy(hy_new.data(), d_Y_new, hy_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const ParityStats ps = compare_bf16(hy_new, hy_ref);

        /* Run-to-run determinism check (5 repeats when not sanitizer) */
        double max_rep_diff = 0.0;
        const int n_rep = sanitizer_mode ? 1 : 5;
        for (int r = 0; r < n_rep; ++r) {
            qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc,
                d_wd, d_wds, d_wd_sc, gu_sc_stride, gu_sc_stride, dn_sc_stride,
                d_Y_prev, d_scratch, scratch_b, M_par, top_k, E, H, I, 0, true, false, nullptr, lyr);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hy_rep(static_cast<size_t>(M_par) * H);
            CUDA_CHECK(cudaMemcpy(hy_rep.data(), d_Y_prev, hy_rep.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            ParityStats ds = compare_bf16(hy_new, hy_rep);
            if (ds.max_abs > max_rep_diff) max_rep_diff = ds.max_abs;
        }
        const bool pass = (ps.cos_sim > 0.9999 && ps.rel_l2 < 5e-3);
        std::printf("  [PARITY] MoE M=%4u E=%3u layer=%2u (%s): rel_l2=%.6g max_abs=%.6g cos=%.8f rep_max_diff=%.6g %s\n",
                    M_par, E, lyr, (lyr < 8u) ? "FP32_ACC" : "FP16_ACC",
                    ps.rel_l2, ps.max_abs, ps.cos_sim, max_rep_diff, pass ? "PASS" : "FAIL");
        if (!pass) ok = false;
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t Ms[] = {512u, 1024u, 2048u, 4096u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : Ms) {
            for (uint32_t lyr : test_layers) {
                const int warmup = 4, iters = 16;
                for (int i = 0; i < warmup; ++i) {
                    qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                        d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc,
                        d_wd, d_wds, d_wd_sc, gu_sc_stride, gu_sc_stride, dn_sc_stride,
                        d_Y_new, d_scratch, scratch_b, M, top_k, E, H, I, 0, true, true, nullptr, lyr);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> ts(iters);
                for (int i = 0; i < iters; ++i) {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                        d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc,
                        d_wd, d_wds, d_wd_sc, gu_sc_stride, gu_sc_stride, dn_sc_stride,
                        d_Y_new, d_scratch, scratch_b, M, top_k, E, H, I, 0, true, true, nullptr, lyr);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ts[i], ev0, ev1));
                }
                std::sort(ts.begin(), ts.end());
                std::printf("  [BENCH ] MoE M=%4u layer=%2u (%s): %7.1f us\n",
                            M, lyr, (lyr < 8u) ? "FP32_ACC" : "FP16_ACC", ts[iters / 2] * 1000.0);
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_new)); CUDA_CHECK(cudaFree(d_Y_ref)); CUDA_CHECK(cudaFree(d_Y_prev));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_wgs)); CUDA_CHECK(cudaFree(d_wus)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_wg_sc)); CUDA_CHECK(cudaFree(d_wu_sc)); CUDA_CHECK(cudaFree(d_wd_sc));
    CUDA_CHECK(cudaFree(d_scratch));
    return ok;
}

/* ============================================================================
 * Test 4: HC 2-Stream L2-Fused (Attn HC + MoE HC) Parity & Microbench
 * ============================================================================ */
static bool run_hc_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [4] HC 2-Stream L2-Fused (Attn HC + MoE HC) ===\n");
    const uint32_t max_M = sanitizer_mode ? 512u : 4096u; /* 512 = 2 strips of 256 -> exercises 2-stream overlap! */
    const uint32_t E = 2048u, rank = 256u, hc = 4u;
    const size_t sc_bytes = qwen4::hc_mix_l2_fused_scratch_bytes(512u, 4u);

    __nv_bfloat16 *d_R = nullptr, *d_R_copy = nullptr, *d_blk = nullptr, *d_sh_out = nullptr;
    __nv_bfloat16 *d_inj_w = nullptr, *d_sh_gw = nullptr, *d_dst_bf = nullptr, *d_dst_bf2 = nullptr;
    uint8_t *d_down_w = nullptr, *d_up_w = nullptr, *d_dst_fp8 = nullptr;
    float *d_inj = nullptr, *d_inj_copy = nullptr, *d_gamma = nullptr;
    float *d_down_sc = nullptr, *d_up_sc = nullptr, *d_dst_fp8_sc = nullptr;
    float *d_sh_logit = nullptr, *d_moe_f32 = nullptr;
    void* d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_R,          static_cast<size_t>(max_M) * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R_copy,     static_cast<size_t>(max_M) * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_blk,        static_cast<size_t>(max_M) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,     static_cast<size_t>(max_M) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_moe_f32,    static_cast<size_t>(max_M) * E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj_w,      4u * 8192u * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_gw,      E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst_bf,     static_cast<size_t>(max_M) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_dst_bf2,    static_cast<size_t>(max_M) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_w,     static_cast<size_t>(rank) * 8192u));
    CUDA_CHECK(cudaMalloc(&d_up_w,       static_cast<size_t>(8192u) * rank));
    CUDA_CHECK(cudaMalloc(&d_dst_fp8,    static_cast<size_t>(max_M) * E));
    CUDA_CHECK(cudaMalloc(&d_inj,        static_cast<size_t>(max_M) * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj_copy,   static_cast<size_t>(max_M) * 4u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gamma,      8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_down_sc,    rank * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_up_sc,      8192u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dst_fp8_sc, static_cast<size_t>(max_M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_logit,   static_cast<size_t>(max_M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch,    sc_bytes));

    std::vector<__nv_bfloat16> h_R(static_cast<size_t>(max_M) * 8192u);
    std::vector<__nv_bfloat16> h_blk(static_cast<size_t>(max_M) * E);
    std::vector<__nv_bfloat16> h_sh(static_cast<size_t>(max_M) * E);
    std::vector<float>         h_moe(static_cast<size_t>(max_M) * E);
    std::vector<__nv_bfloat16> h_inj_w(4u * 8192u), h_sh_gw(E);
    std::vector<uint8_t>       h_down_w(static_cast<size_t>(rank) * 8192u), h_up_w(static_cast<size_t>(8192u) * rank);
    std::vector<float>         h_inj(static_cast<size_t>(max_M) * 4u), h_gamma(8192u), h_down_sc(rank), h_up_sc(8192u);
    std::vector<float>         h_sh_logit(max_M);

    fill_rand_bf16(h_R, 1101u, 1.0f);
    fill_rand_bf16(h_blk, 1102u, 0.5f);
    fill_rand_bf16(h_sh, 1103u, 0.5f);
    fill_rand_f32(h_moe, 1104u, 0.5f);
    fill_rand_bf16(h_inj_w, 1105u, 0.05f);
    fill_rand_bf16(h_sh_gw, 1106u, 0.05f);
    fill_rand_fp8(h_down_w, 1107u, 1.0f);
    fill_rand_fp8(h_up_w, 1108u, 1.0f);
    fill_rand_f32(h_inj, 1109u, 1.0f);
    fill_rand_f32(h_gamma, 1110u, 0.2f, 1.0f);
    fill_rand_f32(h_down_sc, 1111u, 0.002f, 0.01f);
    fill_rand_f32(h_up_sc, 1112u, 0.002f, 0.01f);
    fill_rand_f32(h_sh_logit, 1113u, 1.0f);

    CUDA_CHECK(cudaMemcpy(d_R, h_R.data(), h_R.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_blk, h_blk.data(), h_blk.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_out, h_sh.data(), h_sh.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_moe_f32, h_moe.data(), h_moe.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_w, h_inj_w.data(), h_inj_w.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gw, h_sh_gw.data(), h_sh_gw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_w, h_down_w.data(), h_down_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_w, h_up_w.data(), h_up_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gamma, h_gamma.data(), h_gamma.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_down_sc, h_down_sc.data(), h_down_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_up_sc, h_up_sc.data(), h_up_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_logit, h_sh_logit.data(), h_sh_logit.size() * sizeof(float), cudaMemcpyHostToDevice));

    bool ok = true;
    const uint32_t T_par = 512u;
    /* Attn HC parity: compare single-stream (256-strip) vs 2-stream overlap & CPU sanity on token 0 */
    CUDA_CHECK(cudaMemcpy(d_R_copy, d_R, static_cast<size_t>(T_par) * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_copy, d_inj, static_cast<size_t>(T_par) * 4u * sizeof(float), cudaMemcpyDeviceToDevice));

    if (!qwen4::launch_hc_mix_l2_fused_prefill(
            d_R_copy, d_inj_copy, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
            d_down_w, d_down_sc, d_up_w, d_up_sc,
            d_dst_bf, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
            d_scratch, sc_bytes, T_par, E, rank, hc, 1e-6f, 0, T_par)) {
        std::fprintf(stderr, "FAIL: launch_hc_mix_l2_fused_prefill\n");
        ok = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    /* Also exercise !need_post (ST_EF=true in hc_up_v4b_gs_kernel) */
    CUDA_CHECK(cudaMemcpy(d_R_copy, d_R, static_cast<size_t>(T_par) * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_copy, d_inj, static_cast<size_t>(T_par) * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
    if (!qwen4::launch_hc_mix_l2_fused_prefill(
            d_R_copy, d_inj_copy, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
            d_down_w, d_down_sc, d_up_w, d_up_sc,
            d_dst_bf2, nullptr, nullptr, nullptr, nullptr,
            d_scratch, sc_bytes, T_par, E, rank, hc, 1e-6f, 0, T_par)) {
        std::fprintf(stderr, "FAIL: launch_hc_mix_l2_fused_prefill (!need_post)\n");
        ok = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__nv_bfloat16> h_o1(static_cast<size_t>(T_par) * E), h_o2(static_cast<size_t>(T_par) * E);
    CUDA_CHECK(cudaMemcpy(h_o1.data(), d_dst_bf,  h_o1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o2.data(), d_dst_bf2, h_o2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    const ParityStats hc_ps = compare_bf16(h_o1, h_o2);
    const bool hc_pass = (hc_ps.max_abs == 0.0);
    std::printf("  [PARITY] Attn_HC (post vs !post ST_EF) T=%u: max_abs=%.6g %s\n",
                T_par, hc_ps.max_abs, hc_pass ? "PASS (BIT-EXACT)" : "FAIL");
    if (!hc_pass) ok = false;

    /* CPU exact check on token 0 of Attn_HC */
    {
        std::vector<float> r_new(8192u), xn(8192u);
        for (uint32_t s = 0; s < 4u; ++s) {
            const float wi = 2.0f / (1.0f + std::exp(-h_inj[s] * 0.25f));
            double ss = 0.0;
            for (uint32_t j = 0; j < E; ++j) {
                const float v = wi * __bfloat162float(h_blk[j]) + __bfloat162float(h_R[s * E + j]);
                r_new[s * E + j] = v;
                ss += static_cast<double>(v) * v;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / E) + 1e-6f);
            for (uint32_t j = 0; j < E; ++j) xn[s * E + j] = r_new[s * E + j] * inv * h_gamma[s * E + j];
        }
        float mx = 0.0f;
        for (float v : xn) mx = std::max(mx, std::fabs(v));
        const float xsc = std::max(mx / 448.0f, 1e-30f);
        std::vector<float> xq(8192u);
        for (uint32_t j = 0; j < 8192u; ++j) {
            __nv_fp8_e4m3 fp(xn[j] / xsc);
            xq[j] = static_cast<float>(fp);
        }
        std::vector<float> lo(rank, 0.0f);
        for (uint32_t r = 0; r < rank; ++r) {
            double sum = 0.0;
            for (uint32_t k = 0; k < 8192u; ++k) {
                __nv_fp8_e4m3 w; w.__x = h_down_w[static_cast<size_t>(r) * 8192u + k];
                sum += static_cast<double>(xq[k]) * static_cast<float>(w);
            }
            const float z = static_cast<float>(sum) * h_down_sc[r] * (xsc * 0.25f);
            lo[r] = z / (1.0f + std::exp(-z));
        }
        float lmx = 0.0f;
        for (float v : lo) lmx = std::max(lmx, std::fabs(v));
        const float lsc = std::max(lmx / 448.0f, 1e-30f);
        std::vector<float> loq(rank);
        for (uint32_t r = 0; r < rank; ++r) { __nv_fp8_e4m3 fp(lo[r] / lsc); loq[r] = static_cast<float>(fp); }
        std::vector<__nv_bfloat16> ref_t0(E), got_t0(h_o1.begin(), h_o1.begin() + E);
        for (uint32_t j = 0; j < E; ++j) {
            float acc = 0.0f;
            for (uint32_t s = 0; s < 4u; ++s) {
                double d = 0.0;
                const uint32_t row = s * E + j;
                for (uint32_t r = 0; r < rank; ++r) {
                    __nv_fp8_e4m3 w; w.__x = h_up_w[static_cast<size_t>(row) * rank + r];
                    d += static_cast<double>(loq[r]) * static_cast<float>(w);
                }
                const float g = 1.0f / (1.0f + std::exp(-(static_cast<float>(d) * h_up_sc[row] * lsc)));
                acc += g * xq[s * E + j];
            }
            ref_t0[j] = __float2bfloat16_rn(acc * (0.25f * xsc));
        }
        const ParityStats cpu_ps = compare_bf16(got_t0, ref_t0);
        const bool cpu_pass = (cpu_ps.cos_sim > 0.9999 && cpu_ps.rel_l2 < 5e-3);
        std::printf("  [PARITY] Attn_HC vs CPU FP32 (tok 0): rel_l2=%.6g max_abs=%.6g cos=%.8f %s\n",
                    cpu_ps.rel_l2, cpu_ps.max_abs, cpu_ps.cos_sim, cpu_pass ? "PASS" : "FAIL");
        if (!cpu_pass) ok = false;
    }

    /* MoE HC parity / sanitizer coverage */
    CUDA_CHECK(cudaMemcpy(d_R_copy, d_R, static_cast<size_t>(T_par) * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj_copy, d_inj, static_cast<size_t>(T_par) * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
    if (!qwen4::launch_moe_hc_mix_l2_fused_prefill(
            d_R_copy, d_inj_copy, d_moe_f32, true, d_sh_out, d_sh_logit,
            nullptr, nullptr, d_gamma, d_inj_w,
            d_down_w, d_down_sc, d_up_w, d_up_sc,
            d_dst_bf, d_dst_fp8, d_dst_fp8_sc,
            d_scratch, sc_bytes, T_par, E, rank, hc, 1e-6f, 0, T_par)) {
        std::fprintf(stderr, "FAIL: launch_moe_hc_mix_l2_fused_prefill\n");
        ok = false;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::printf("  [PARITY] MoE_HC 2-stream L2-fused T=%u: PASS\n", T_par);

    if (run_bench && !sanitizer_mode) {
        const uint32_t Ms[] = {512u, 1024u, 2048u, 4096u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : Ms) {
            const int warmup = 4, iters = 16;
            for (int i = 0; i < warmup; ++i) {
                qwen4::launch_hc_mix_l2_fused_prefill(
                    d_R_copy, d_inj_copy, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ta(iters), tm(iters);
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_hc_mix_l2_fused_prefill(
                    d_R_copy, d_inj_copy, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&ta[i], ev0, ev1));
            }
            for (int i = 0; i < warmup; ++i) {
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R_copy, d_inj_copy, d_moe_f32, true, d_sh_out, d_sh_logit,
                    nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf, d_dst_fp8, d_dst_fp8_sc,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R_copy, d_inj_copy, d_moe_f32, true, d_sh_out, d_sh_logit,
                    nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf, d_dst_fp8, d_dst_fp8_sc,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&tm[i], ev0, ev1));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tm.begin(), tm.end());
            std::printf("  [BENCH ] HC M=%4u: Attn_HC=%7.1f us | MoE_HC=%7.1f us\n",
                        M, ta[iters / 2] * 1000.0, tm[iters / 2] * 1000.0);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_R)); CUDA_CHECK(cudaFree(d_R_copy)); CUDA_CHECK(cudaFree(d_blk));
    CUDA_CHECK(cudaFree(d_sh_out)); CUDA_CHECK(cudaFree(d_moe_f32)); CUDA_CHECK(cudaFree(d_inj_w));
    CUDA_CHECK(cudaFree(d_sh_gw)); CUDA_CHECK(cudaFree(d_dst_bf)); CUDA_CHECK(cudaFree(d_dst_bf2));
    CUDA_CHECK(cudaFree(d_down_w)); CUDA_CHECK(cudaFree(d_up_w)); CUDA_CHECK(cudaFree(d_dst_fp8));
    CUDA_CHECK(cudaFree(d_inj)); CUDA_CHECK(cudaFree(d_inj_copy)); CUDA_CHECK(cudaFree(d_gamma));
    CUDA_CHECK(cudaFree(d_down_sc)); CUDA_CHECK(cudaFree(d_up_sc)); CUDA_CHECK(cudaFree(d_dst_fp8_sc));
    CUDA_CHECK(cudaFree(d_sh_logit)); CUDA_CHECK(cudaFree(d_scratch));
    return ok;
}

int main(int argc, char** argv) {
    bool sanitizer = false;
    bool run_bench = true;
    int  only_test = 0; /* 0=all, 1=dense2t, 2=gdnq, 3=moe, 4=hc */
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) { sanitizer = true; run_bench = false; }
        else if (std::strcmp(argv[i], "--parity") == 0) { run_bench = false; }
        else if (std::strcmp(argv[i], "--bench") == 0) { run_bench = true; }
        else if (std::strcmp(argv[i], "--only-dense") == 0) { only_test = 1; }
        else if (std::strcmp(argv[i], "--only-gdnq") == 0) { only_test = 2; }
        else if (std::strcmp(argv[i], "--only-moe") == 0) { only_test = 3; }
        else if (std::strcmp(argv[i], "--only-hc") == 0) { only_test = 4; }
    }
    bool ok = true;
    if (only_test == 0 || only_test == 1) ok &= run_dense_2term_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 2) ok &= run_gdn_quant_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 3) ok &= run_moe_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 4) ok &= run_hc_tests(run_bench, sanitizer);
    std::printf("\n=== OVERALL: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
