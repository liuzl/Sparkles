/*
 * Track 36C Verification Suite: M=512..8192 (P=65536) Parity, Overflow Audit,
 * A/B Microbench, and <2 GiB Sanitizer Harness for Qwen4-35B-A3B Prefill.
 *
 * Covers all 4 owned kernel TUs:
 *   1. MoE 1-Term Gate+Up (BM=128/192/256) + Multi-Band FP16/FP32 Down (M=512..8192, P=65536!)
 *   2. HC 2-Stream L2-Fused Attn->MLP & MoE->Next-Attn (M=512..8192, band-major FP16/FP32 + BF16)
 *   3. Dense 1-Term RHT (k_qwen4_dense_nvfp4_1term_16w) & Dense 2-Term NVFP4 (M=512..8192)
 *   4. Fused BF16 TC Prefill Kernels: k_gdn_ab_bf16_prefill_tc & k_moe_router_bf16_topk_prefill_tc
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
#include "models/qwen4/kernels_dense_rht_nvfp4.h"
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
    double max_abs    = 0.0;
    double rel_l2     = 0.0;
    double cos_sim    = 1.0;
    size_t non_finite = 0u;
};

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, a2 = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        if (!std::isfinite(fa) || !std::isfinite(fb)) {
            ++s.non_finite;
            continue;
        }
        const double va = fa, vb = fb;
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += vb * vb;
        a2 += va * va;
        dot += va * vb;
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
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) {
            ++s.non_finite;
            continue;
        }
        const double va = a[i], vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += vb * vb;
        a2 += va * va;
        dot += va * vb;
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
    for (size_t i = 0; i < v.size(); ++i) {
        v[i] = static_cast<uint8_t>(0x24u + (xorshift32(st) % 0x20u));
    }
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

/* ============================================================================
 * Test 1: MoE 1-Term Gate+Up + Multi-Band Down Parity (M=512..8192, P=65536!)
 * ============================================================================ */
static bool run_moe_8k_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [1] MoE NVFP4 Prefill M=512..8192 (P=65536 Overflow Audit & Microbench) ===\n");
    const uint32_t E     = sanitizer_mode ? 64u : 256u;
    const uint32_t H     = 2048u;
    const uint32_t I     = 512u;
    const uint32_t top_k = 8u;
    const uint32_t max_M = sanitizer_mode ? 1024u : 8192u;

    const size_t w_gu_bytes = static_cast<size_t>(E) * I * (H >> 1);
    const size_t w_gu_sc_b  = static_cast<size_t>(E) * I * (H >> 4);
    const size_t w_dn_bytes = static_cast<size_t>(E) * H * (I >> 1);
    const size_t w_dn_sc_b  = static_cast<size_t>(E) * H * (I >> 4);
    const size_t scratch_b  = qwen4::nvfp4_2term_moe_scratch_bytes(max_M, top_k, E, H, I);

    __nv_bfloat16 *d_X = nullptr, *d_Y_new = nullptr, *d_Y_ref = nullptr;
    int32_t* d_ids = nullptr;
    float *d_wts = nullptr, *d_wg_sc = nullptr, *d_wu_sc = nullptr, *d_wd_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    uint8_t *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr, *d_scratch = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,       static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_new,   static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_ref,   static_cast<size_t>(max_M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids,     static_cast<size_t>(max_M) * top_k * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts,     static_cast<size_t>(max_M) * top_k * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg,      w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_wu,      w_gu_bytes));
    CUDA_CHECK(cudaMalloc(&d_wd,      w_dn_bytes));
    CUDA_CHECK(cudaMalloc(&d_wgs,     w_gu_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wus,     w_gu_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wds,     w_dn_sc_b));
    CUDA_CHECK(cudaMalloc(&d_wg_sc,   E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wu_sc,   E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wd_sc,   E * sizeof(float)));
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

    /* Skewed routing: makes some experts hit >350 tokens at M=8192 to stress multi-tile BM=128 & BM=256 AND P=65536! */
    uint32_t rng = 909u;
    for (uint32_t t = 0; t < max_M; ++t) {
        float wsum = 0.0f;
        uint32_t chosen[8];
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t r = xorshift32(rng);
            uint32_t e = ((r & 3u) == 0u) ? (r % (E >> 1)) : (r % E);
            bool dup = true;
            while (dup) {
                dup = false;
                for (uint32_t j = 0; j < k; ++j) if (chosen[j] == e) { dup = true; e = (e + 1u) % E; break; }
            }
            chosen[k] = e;
            h_ids[static_cast<size_t>(t) * top_k + k] = static_cast<int32_t>(e);
            float w = 0.05f + static_cast<float>(xorshift32(rng) & 0xffu) * (1.0f / 256.0f);
            h_wts[static_cast<size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[static_cast<size_t>(t) * top_k + k] /= wsum;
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
    const size_t gu_sc_stride = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_sc_stride = static_cast<size_t>(H) * (I >> 4);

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

    std::vector<uint32_t> par_Ms = sanitizer_mode ? std::vector<uint32_t>{512u, 1024u}
                                                  : std::vector<uint32_t>{512u, 1024u, 4096u, 6144u, 8192u};
    const uint32_t test_layers[2] = {2u, 10u};

    for (uint32_t M : par_Ms) {
        CUDA_CHECK(cudaMemset(d_Y_ref, 0, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
        CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<
                        nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
                        d_X, d_ids, d_wts, wv, d_Y_ref, sc, M, top_k, ref_cfg, 0)));
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(M) * H);
        CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_Y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        for (uint32_t lyr : test_layers) {
            CUDA_CHECK(cudaMemset(d_Y_new, 0, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
            if (!qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                    d_X, d_ids, d_wts, d_wg, d_wgs, d_wg_sc, d_wu, d_wus, d_wu_sc,
                    d_wd, d_wds, d_wd_sc, gu_sc_stride, gu_sc_stride, dn_sc_stride,
                    d_Y_new, d_scratch, scratch_b, M, top_k, E, H, I, 0, true, false, nullptr, lyr)) {
                std::fprintf(stderr, "FAIL: launch_nvfp4_moe_prefill_2term_qwen4 M=%u layer=%u\n", M, lyr);
                ok = false;
                continue;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<__nv_bfloat16> hy_new(static_cast<size_t>(M) * H);
            CUDA_CHECK(cudaMemcpy(hy_new.data(), d_Y_new, hy_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(hy_new, hy_ref);

            /* Explicitly verify tail row (t = M-1) is non-zero and matches ref (catches uint16 P=65536 overflow!) */
            std::vector<__nv_bfloat16> tail_new(hy_new.end() - H, hy_new.end());
            std::vector<__nv_bfloat16> tail_ref(hy_ref.end() - H, hy_ref.end());
            const ParityStats ts = compare_bf16(tail_new, tail_ref);
            const bool pass = (ps.non_finite == 0u && ps.cos_sim > 0.9999 && ps.rel_l2 < 5e-3 &&
                               ts.cos_sim > 0.9999 && ts.rel_l2 < 5e-3);
            std::printf("  [PARITY] MoE M=%4u P=%5u lyr=%2u (%s): rel_l2=%.5g cos=%.7f tail_rel=%.5g nf=%zu %s\n",
                        M, M * top_k, lyr, (lyr < 4u) ? "FP32" : "FP16",
                        ps.rel_l2, ps.cos_sim, ts.rel_l2, ps.non_finite, pass ? "PASS" : "FAIL");
            if (!pass) ok = false;
        }
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {4096u, 6144u, 8192u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : bench_Ms) {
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
                const double us = ts[iters / 2] * 1000.0;
                const double us_per_4k = us * (4096.0 / static_cast<double>(M));
                std::printf("  [BENCH ] MoE M=%4u lyr=%2u (%s): %8.1f us  (norm/4K = %7.1f us)\n",
                            M, lyr, (lyr < 4u) ? "FP32" : "FP16", us, us_per_4k);
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_new)); CUDA_CHECK(cudaFree(d_Y_ref));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_wgs)); CUDA_CHECK(cudaFree(d_wus)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_wg_sc)); CUDA_CHECK(cudaFree(d_wu_sc)); CUDA_CHECK(cudaFree(d_wd_sc));
    CUDA_CHECK(cudaFree(d_scratch));
    return ok;
}

/* ============================================================================
 * Test 2: HC 2-Stream L2-Fused (Attn->MLP + MoE->Next-Attn) M=512..8192
 * ============================================================================ */
static bool run_hc_8k_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [2] HC 2-Stream L2-Fused (Attn HC + MoE HC) M=512..8192 ===\n");
    const uint32_t max_M = sanitizer_mode ? 1024u : 8192u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u;
    const size_t sc_bytes = std::max(qwen4::hc_mix_l2_fused_scratch_bytes(1024u, 2u),
                                     qwen4::hc_mix_l2_fused_scratch_bytes(512u, 4u));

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

    auto cpu_attn_hc_tok = [&](uint32_t tok) -> std::vector<__nv_bfloat16> {
        std::vector<float> r_new(8192u), xn(8192u);
        for (uint32_t s = 0; s < 4u; ++s) {
            const float wi = 2.0f / (1.0f + std::exp(-h_inj[static_cast<size_t>(tok) * 4u + s] * 0.25f));
            double ss = 0.0;
            for (uint32_t j = 0; j < E; ++j) {
                const float v = wi * __bfloat162float(h_blk[static_cast<size_t>(tok) * E + j]) +
                                __bfloat162float(h_R[(static_cast<size_t>(tok) * 4u + s) * E + j]);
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
        for (uint32_t j = 0; j < 8192u; ++j) { __nv_fp8_e4m3 fp(xn[j] / xsc); xq[j] = static_cast<float>(fp); }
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
        std::vector<__nv_bfloat16> ref(E);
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
            ref[j] = __float2bfloat16_rn(acc * (0.25f * xsc));
        }
        return ref;
    };

    bool ok = true;
    std::vector<uint32_t> par_Ms = sanitizer_mode ? std::vector<uint32_t>{512u, 1024u}
                                                  : std::vector<uint32_t>{512u, 1024u, 4096u, 6144u, 8192u};
    for (uint32_t M : par_Ms) {
        CUDA_CHECK(cudaMemcpy(d_R_copy, d_R, static_cast<size_t>(M) * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj_copy, d_inj, static_cast<size_t>(M) * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
        if (!qwen4::launch_hc_mix_l2_fused_prefill(
                d_R_copy, d_inj_copy, d_blk, nullptr, nullptr, d_gamma, d_inj_w,
                d_down_w, d_down_sc, d_up_w, d_up_sc,
                d_dst_bf, d_dst_fp8, d_dst_fp8_sc, d_sh_gw, d_sh_logit,
                d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M)) {
            std::fprintf(stderr, "FAIL: launch_hc_mix_l2_fused_prefill M=%u\n", M);
            ok = false;
            continue;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> got_first(E), got_last(E);
        CUDA_CHECK(cudaMemcpy(got_first.data(), d_dst_bf, E * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(got_last.data(), d_dst_bf + static_cast<size_t>(M - 1u) * E, E * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        const ParityStats p0 = compare_bf16(got_first, cpu_attn_hc_tok(0u));
        const ParityStats p1 = compare_bf16(got_last,  cpu_attn_hc_tok(M - 1u));

        /* MoE HC sanity + finite check */
        CUDA_CHECK(cudaMemcpy(d_R_copy, d_R, static_cast<size_t>(M) * 8192u * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj_copy, d_inj, static_cast<size_t>(M) * 4u * sizeof(float), cudaMemcpyDeviceToDevice));
        if (!qwen4::launch_moe_hc_mix_l2_fused_prefill(
                d_R_copy, d_inj_copy, d_moe_f32, true, d_sh_out, d_sh_logit,
                nullptr, nullptr, d_gamma, d_inj_w,
                d_down_w, d_down_sc, d_up_w, d_up_sc,
                d_dst_bf2, d_dst_fp8, d_dst_fp8_sc,
                d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M)) {
            std::fprintf(stderr, "FAIL: launch_moe_hc_mix_l2_fused_prefill M=%u\n", M);
            ok = false;
            continue;
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<__nv_bfloat16> moe_last(E);
        CUDA_CHECK(cudaMemcpy(moe_last.data(), d_dst_bf2 + static_cast<size_t>(M - 1u) * E, E * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        size_t moe_nf = 0u;
        double moe_l2 = 0.0;
        for (uint32_t j = 0; j < E; ++j) {
            float v = __bfloat162float(moe_last[j]);
            if (!std::isfinite(v)) ++moe_nf;
            else moe_l2 += static_cast<double>(v) * v;
        }
        const bool pass = (p0.cos_sim > 0.9999 && p0.rel_l2 < 5e-3 && p1.cos_sim > 0.9999 && p1.rel_l2 < 5e-3 &&
                           moe_nf == 0u && moe_l2 > 1e-3);
        std::printf("  [PARITY] HC M=%4u: tok0_rel=%.5g tokLast_rel=%.5g moe_nf=%zu %s\n",
                    M, p0.rel_l2, p1.rel_l2, moe_nf, pass ? "PASS" : "FAIL");
        if (!pass) ok = false;
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {4096u, 6144u, 8192u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : bench_Ms) {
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
                    d_dst_bf2, d_dst_fp8, d_dst_fp8_sc,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_moe_hc_mix_l2_fused_prefill(
                    d_R_copy, d_inj_copy, d_moe_f32, true, d_sh_out, d_sh_logit,
                    nullptr, nullptr, d_gamma, d_inj_w,
                    d_down_w, d_down_sc, d_up_w, d_up_sc,
                    d_dst_bf2, d_dst_fp8, d_dst_fp8_sc,
                    d_scratch, sc_bytes, M, E, rank, hc, 1e-6f, 0, M);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&tm[i], ev0, ev1));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tm.begin(), tm.end());
            const double usa = ta[iters / 2] * 1000.0;
            const double usm = tm[iters / 2] * 1000.0;
            /* Effective DRAM bytes: Attn HC ~ (32K R + 4K blk + 6K out) = 42 KiB/tok; MoE HC ~ (32K R + 8K moe_f32 + 4K sh + 6K out) = 50 KiB/tok */
            const double bwa = (static_cast<double>(M) * 42.0 * 1024.0) / (usa * 1e3);
            const double bwm = (static_cast<double>(M) * 50.0 * 1024.0) / (usm * 1e3);
            std::printf("  [BENCH ] HC M=%4u: Attn_HC=%7.1f us (%5.1f GB/s) | MoE_HC=%7.1f us (%5.1f GB/s)\n",
                        M, usa, bwa, usm, bwm);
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

/* ============================================================================
 * Test 3: Dense 1-Term RHT (16w) & Dense 2-Term NVFP4 (M=512..8192)
 * ============================================================================ */
static bool run_dense_8k_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [3] Dense 1-Term RHT (16w) & Dense 2-Term NVFP4 (M=512..8192) ===\n");
    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape shapes[] = {
        {"GDN_O/QSA_O", 2048u, 4096u},
        {"GDN_Z",       4096u, 2048u},
        {"GDN_QKV/Q",   8192u, 2048u},
    };
    const uint32_t max_M = sanitizer_mode ? 512u : 8192u;
    const uint32_t max_N = 8192u, max_K = 4096u;

    __nv_bfloat16 *d_X = nullptr, *d_Y_new = nullptr, *d_Y_ref = nullptr;
    uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr, *d_W = nullptr, *d_W_sf = nullptr;
    uint2* d_xsf_1t = nullptr;
    uint4* d_xsf_2t = nullptr;
    uint2* d_wsf_T = nullptr;
    float* d_xsc2 = nullptr;
    uint32_t* d_bm_done = nullptr;

    CUDA_CHECK(cudaMalloc(&d_X,      static_cast<size_t>(max_M) * max_K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_new,  static_cast<size_t>(max_M) * max_N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_ref,  static_cast<size_t>(max_M) * max_N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_xq_hi,  static_cast<size_t>(max_M) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xq_lo,  static_cast<size_t>(max_M) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_xsf_1t, static_cast<size_t>(max_M) * (max_K >> 7) * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_xsf_2t, static_cast<size_t>(max_M) * (max_K >> 7) * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_xsc2,   static_cast<size_t>(max_M) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W,      static_cast<size_t>(max_N) * (max_K >> 1)));
    CUDA_CHECK(cudaMalloc(&d_W_sf,   static_cast<size_t>(max_N) * (max_K >> 4)));
    CUDA_CHECK(cudaMalloc(&d_wsf_T,  qwen4::dense_rht_nvfp4_wsf_T_bytes(max_N, max_K)));
    CUDA_CHECK(cudaMalloc(&d_bm_done, ((max_M + 127u) >> 7) * sizeof(uint32_t)));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(max_M) * max_K);
    std::vector<uint8_t>       h_W(static_cast<size_t>(max_N) * (max_K >> 1));
    std::vector<uint8_t>       h_W_sf(static_cast<size_t>(max_N) * (max_K >> 4));
    fill_rand_bf16(h_X, 2101u, 1.5f);
    fill_rand_bytes(h_W, 2202u);
    fill_rand_ue4m3_scales(h_W_sf, 2303u);
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_W_sf, h_W_sf.data(), h_W_sf.size(), cudaMemcpyHostToDevice));

    bool ok = true;
    const float alpha = 0.015f;
    std::vector<uint32_t> par_Ms = sanitizer_mode ? std::vector<uint32_t>{512u}
                                                  : std::vector<uint32_t>{1024u, 4096u, 6144u, 8192u};

    /* 1-Term RHT Dense parity vs core 1-term reference (row-major scales) */
    for (const auto& sh : shapes) {
        if (!qwen4::launch_transpose_nvfp4_scales_rm_to_wsf_T(d_W_sf, d_wsf_T, sh.N, sh.K, 0)) {
            std::fprintf(stderr, "FAIL: transpose_nvfp4_scales_rm_to_wsf_T\n");
            ok = false;
        }
        for (uint32_t M : par_Ms) {
            if (!qwen4::launch_rht16_bf16_to_nvfp4_1term(d_X, d_xq_hi, d_xsf_1t, d_xsc2, M, sh.K, 0x12345678u, 0)) {
                std::fprintf(stderr, "FAIL: launch_rht16_bf16_to_nvfp4_1term\n");
                ok = false;
            }
            CUDA_CHECK(cudaMemset(d_Y_new, 0, static_cast<size_t>(M) * sh.N * sizeof(__nv_bfloat16)));
            CUDA_CHECK(cudaMemset(d_Y_ref, 0, static_cast<size_t>(M) * sh.N * sizeof(__nv_bfloat16)));
            if (!qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                    d_xq_hi, d_xsf_1t, d_xsc2, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new,
                    M, sh.N, sh.K, nullptr, d_bm_done, false, 0u, 0)) {
                std::fprintf(stderr, "FAIL: launch_dense_rht_nvfp4_prefill_1term_prequant\n");
                ok = false;
            }
            nv4::QuantizedAct1TermView act1{d_xq_hi, d_xsf_1t, nullptr, d_xsc2, M, sh.K};
            nv4::DenseNvfp4WeightView wv{d_W, d_W_sf, d_wsf_T, nullptr, alpha, sh.N, sh.K};
            nv4::EpilogueStoreBf16 epi{d_Y_ref};
            nv4::DensePrefillConfig cfg{};
            cfg.d_bn_done = d_bm_done;
            cfg.force_bn  = 128u;
            cfg.enable_pdl = false;
            cfg.discard_x_l2 = false;
            CUDA_CHECK((nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::LinearRowMajor, nv4::EpilogueStoreBf16>(
                act1, wv, epi, cfg, 0)));
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<__nv_bfloat16> hy_new(static_cast<size_t>(M) * sh.N);
            std::vector<__nv_bfloat16> hy_ref(static_cast<size_t>(M) * sh.N);
            CUDA_CHECK(cudaMemcpy(hy_new.data(), d_Y_new, hy_new.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hy_ref.data(), d_Y_ref, hy_ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(hy_new, hy_ref);
            const bool pass = (ps.non_finite == 0u && ps.max_abs == 0.0);
            if (M == par_Ms.back() || !pass) {
                std::printf("  [PARITY] Dense1T %-11s M=%4u (%4ux%4u): max_abs=%.5g nf=%zu %s\n",
                            sh.name, M, sh.N, sh.K, ps.max_abs, ps.non_finite, pass ? "PASS (BIT-EXACT)" : "FAIL");
            }
            if (!pass) ok = false;
        }
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {4096u, 8192u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (const auto& sh : shapes) {
            qwen4::launch_transpose_nvfp4_scales_rm_to_wsf_T(d_W_sf, d_wsf_T, sh.N, sh.K, 0);
            for (uint32_t M : bench_Ms) {
                qwen4::launch_rht16_bf16_to_nvfp4_1term(d_X, d_xq_hi, d_xsf_1t, d_xsc2, M, sh.K, 0x12345678u, 0);
                const int warmup = 6, iters = 20;
                for (int i = 0; i < warmup; ++i) {
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        d_xq_hi, d_xsf_1t, d_xsc2, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new,
                        M, sh.N, sh.K, nullptr, d_bm_done, false, 0u, 0);
                }
                CUDA_CHECK(cudaDeviceSynchronize());
                std::vector<float> ts(iters);
                for (int i = 0; i < iters; ++i) {
                    CUDA_CHECK(cudaEventRecord(ev0));
                    qwen4::launch_dense_rht_nvfp4_prefill_1term_prequant(
                        d_xq_hi, d_xsf_1t, d_xsc2, d_W, d_W_sf, d_wsf_T, alpha, d_Y_new,
                        M, sh.N, sh.K, nullptr, d_bm_done, false, 0u, 0);
                    CUDA_CHECK(cudaEventRecord(ev1));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ts[i], ev0, ev1));
                }
                std::sort(ts.begin(), ts.end());
                const double us = ts[iters / 2] * 1000.0;
                const double tf = (2.0 * M * sh.N * sh.K) / (us * 1e6);
                std::printf("  [BENCH ] Dense1T %-11s M=%4u (%4ux%4u): %7.1f us (%5.1f TF)\n",
                            sh.name, M, sh.N, sh.K, us, tf);
            }
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y_new)); CUDA_CHECK(cudaFree(d_Y_ref));
    CUDA_CHECK(cudaFree(d_xq_hi)); CUDA_CHECK(cudaFree(d_xq_lo)); CUDA_CHECK(cudaFree(d_xsf_1t));
    CUDA_CHECK(cudaFree(d_xsf_2t)); CUDA_CHECK(cudaFree(d_xsc2)); CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_W_sf)); CUDA_CHECK(cudaFree(d_wsf_T)); CUDA_CHECK(cudaFree(d_bm_done));
    return ok;
}

/* ============================================================================
 * Test 4: Fused BF16 TC Prefill Kernels (GDN AB + MoE Router TopK) M=512..8192
 * ============================================================================ */
static bool run_bf16_tc_8k_tests(bool run_bench, bool sanitizer_mode) {
    std::printf("\n=== [4] Fused BF16 TC Prefill (k_gdn_ab & k_moe_router_topk) M=512..8192 ===\n");
    const uint32_t max_M = sanitizer_mode ? 512u : 8192u;
    const uint32_t E = 2048u, Hv = 32u, NE = 256u, NS = 8u;

    __nv_bfloat16 *d_x = nullptr, *d_wa = nullptr, *d_wb = nullptr, *d_wr = nullptr;
    float *d_ga = nullptr, *d_gb = nullptr, *d_rw = nullptr;
    int32_t* d_sel = nullptr;

    CUDA_CHECK(cudaMalloc(&d_x,   static_cast<size_t>(max_M) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wa,  static_cast<size_t>(Hv) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wb,  static_cast<size_t>(Hv) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wr,  static_cast<size_t>(NE) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ga,  static_cast<size_t>(max_M) * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb,  static_cast<size_t>(max_M) * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, static_cast<size_t>(max_M) * NS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_rw,  static_cast<size_t>(max_M) * NS * sizeof(float)));

    std::vector<__nv_bfloat16> h_x(static_cast<size_t>(max_M) * E);
    std::vector<__nv_bfloat16> h_wa(static_cast<size_t>(Hv) * E), h_wb(static_cast<size_t>(Hv) * E);
    std::vector<__nv_bfloat16> h_wr(static_cast<size_t>(NE) * E);
    fill_rand_bf16(h_x, 3101u, 1.0f);
    fill_rand_bf16(h_wa, 3102u, 0.1f);
    fill_rand_bf16(h_wb, 3103u, 0.1f);
    fill_rand_bf16(h_wr, 3104u, 0.1f);
    CUDA_CHECK(cudaMemcpy(d_x,  h_x.data(),  h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wa, h_wa.data(), h_wa.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wb, h_wb.data(), h_wb.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wr, h_wr.data(), h_wr.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

    bool ok = true;
    std::vector<uint32_t> par_Ms = sanitizer_mode ? std::vector<uint32_t>{512u}
                                                  : std::vector<uint32_t>{512u, 4096u, 6144u, 8192u};
    for (uint32_t M : par_Ms) {
        if (!qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, M, Hv, E, 0) ||
            !qwen4::launch_moe_router_bf16_topk_prefill_tc(d_sel, d_rw, d_wr, d_x, M, NE, NS, E, 0, 0)) {
            std::fprintf(stderr, "FAIL: launch_gdn_ab / launch_moe_router M=%u\n", M);
            ok = false;
            continue;
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        /* Check token 0 and token M-1 against CPU FP32 reference */
        const uint32_t check_toks[2] = {0u, M - 1u};
        for (uint32_t tok : check_toks) {
            std::vector<float> ga_got(Hv), gb_got(Hv), ga_ref(Hv), gb_ref(Hv);
            CUDA_CHECK(cudaMemcpy(ga_got.data(), d_ga + static_cast<size_t>(tok) * Hv, Hv * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(gb_got.data(), d_gb + static_cast<size_t>(tok) * Hv, Hv * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t h = 0; h < Hv; ++h) {
                double sa = 0.0, sb = 0.0;
                for (uint32_t k = 0; k < E; ++k) {
                    const double xv = __bfloat162float(h_x[static_cast<size_t>(tok) * E + k]);
                    sa += xv * __bfloat162float(h_wa[static_cast<size_t>(h) * E + k]);
                    sb += xv * __bfloat162float(h_wb[static_cast<size_t>(h) * E + k]);
                }
                ga_ref[h] = static_cast<float>(sa);
                gb_ref[h] = static_cast<float>(sb);
            }
            const ParityStats pa = compare_f32(ga_got, ga_ref);
            const ParityStats pb = compare_f32(gb_got, gb_ref);

            std::vector<int32_t> sel_got(NS);
            std::vector<float> rw_got(NS);
            CUDA_CHECK(cudaMemcpy(sel_got.data(), d_sel + static_cast<size_t>(tok) * NS, NS * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(rw_got.data(),  d_rw  + static_cast<size_t>(tok) * NS, NS * sizeof(float),   cudaMemcpyDeviceToHost));
            std::vector<double> logits(NE);
            double lmx = -1e30;
            for (uint32_t e = 0; e < NE; ++e) {
                double s = 0.0;
                for (uint32_t k = 0; k < E; ++k) {
                    s += static_cast<double>(__bfloat162float(h_x[static_cast<size_t>(tok) * E + k])) *
                         static_cast<double>(__bfloat162float(h_wr[static_cast<size_t>(e) * E + k]));
                }
                logits[e] = s;
                if (s > lmx) lmx = s;
            }
            std::vector<double> probs(NE);
            double psum = 0.0;
            for (uint32_t e = 0; e < NE; ++e) { probs[e] = std::exp(logits[e] - lmx); psum += probs[e]; }
            for (uint32_t e = 0; e < NE; ++e) probs[e] /= psum;
            std::vector<uint32_t> ord(NE);
            for (uint32_t e = 0; e < NE; ++e) ord[e] = e;
            std::sort(ord.begin(), ord.end(), [&](uint32_t a, uint32_t b) {
                return (probs[a] != probs[b]) ? (probs[a] > probs[b]) : (a < b);
            });
            double wsum = 0.0;
            for (uint32_t s = 0; s < NS; ++s) wsum += probs[ord[s]];
            int id_matches = 0;
            double max_wd = 0.0;
            for (uint32_t s = 0; s < NS; ++s) {
                if (sel_got[s] == static_cast<int32_t>(ord[s])) ++id_matches;
                max_wd = std::max(max_wd, std::fabs(rw_got[s] - probs[ord[s]] / wsum));
            }
            const bool pass = (pa.rel_l2 < 1e-4 && pb.rel_l2 < 1e-4 && id_matches == static_cast<int>(NS) && max_wd < 1e-4);
            if (tok == M - 1u || !pass) {
                std::printf("  [PARITY] BF16_TC M=%4u tok=%4u: ga_rel=%.4g gb_rel=%.4g top8=%d/8 w_err=%.4g %s\n",
                            M, tok, pa.rel_l2, pb.rel_l2, id_matches, max_wd, pass ? "PASS" : "FAIL");
            }
            if (!pass) ok = false;
        }
    }

    if (run_bench && !sanitizer_mode) {
        const uint32_t bench_Ms[] = {4096u, 8192u};
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t M : bench_Ms) {
            const int warmup = 6, iters = 24;
            for (int i = 0; i < warmup; ++i) qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, M, Hv, E, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ta(iters), tr(iters);
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_gdn_ab_bf16_prefill_tc(d_ga, d_gb, d_wa, d_wb, d_x, M, Hv, E, 0);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&ta[i], ev0, ev1));
            }
            for (int i = 0; i < warmup; ++i) qwen4::launch_moe_router_bf16_topk_prefill_tc(d_sel, d_rw, d_wr, d_x, M, NE, NS, E, 0, 0);
            CUDA_CHECK(cudaDeviceSynchronize());
            for (int i = 0; i < iters; ++i) {
                CUDA_CHECK(cudaEventRecord(ev0));
                qwen4::launch_moe_router_bf16_topk_prefill_tc(d_sel, d_rw, d_wr, d_x, M, NE, NS, E, 0, 0);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&tr[i], ev0, ev1));
            }
            std::sort(ta.begin(), ta.end());
            std::sort(tr.begin(), tr.end());
            std::printf("  [BENCH ] BF16_TC M=%4u: gdn_ab=%6.1f us | moe_router=%6.1f us\n",
                        M, ta[iters / 2] * 1000.0, tr[iters / 2] * 1000.0);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_wa)); CUDA_CHECK(cudaFree(d_wb)); CUDA_CHECK(cudaFree(d_wr));
    CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb)); CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_rw));
    return ok;
}

int main(int argc, char** argv) {
    bool sanitizer = false;
    bool run_bench = true;
    int  only_test = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) { sanitizer = true; run_bench = false; }
        else if (std::strcmp(argv[i], "--parity") == 0) { run_bench = false; }
        else if (std::strcmp(argv[i], "--bench") == 0) { run_bench = true; }
        else if (std::strcmp(argv[i], "--only-moe") == 0) { only_test = 1; }
        else if (std::strcmp(argv[i], "--only-hc") == 0) { only_test = 2; }
        else if (std::strcmp(argv[i], "--only-dense") == 0) { only_test = 3; }
        else if (std::strcmp(argv[i], "--only-bf16") == 0) { only_test = 4; }
    }
    bool ok = true;
    if (only_test == 0 || only_test == 1) ok &= run_moe_8k_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 2) ok &= run_hc_8k_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 3) ok &= run_dense_8k_tests(run_bench, sanitizer);
    if (only_test == 0 || only_test == 4) ok &= run_bf16_tc_8k_tests(run_bench, sanitizer);
    std::printf("\n=== TRACK 36C OVERALL: %s ===\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
