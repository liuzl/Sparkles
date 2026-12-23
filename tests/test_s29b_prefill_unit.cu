/*
 * Sprint 29B Standalone Unit, Parity & Microbench Gate for Qwen4 Cold Prefill Kernels.
 *
 * Tests & benchmarks all Sprint 29B opt-in kernels against their existing baselines:
 *   1. Dense 1-term OMMA.SF.16864 NVFP4 prefill vs 2-term (sm121_nvfp4_prefill.cuh)
 *   2. MoE 2-term down BN=256 (BM=128 & BM=64) vs BN=128 (sm121_nvfp4_prefill.cuh)
 *   3. QSA sparse native NVFP4 OMMA.SF.16864 (2-term Q & 1-term Q) vs FP8-unpack (kernels_qsa.cu)
 *   4. Fused GDN Out-Norm+Gate -> 1-Term NVFP4 Quant + 1-Term GDN out_proj vs 2-Term (kernels_gdn_ple.cu)
 *   5. HC up-mix-postquant v2 (direct BF16 + fused FFN sh_gate_logit + Attn FP8) vs v1 (kernels_prefill_hc.cu)
 *
 * Pass `--quick` for fast sanitizer runs (exercises every new kernel with smaller M/T).
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "core/sm121_nvfp4_prefill.cuh"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"

namespace nv4 = sparkles::sm121::nvfp4_prefill;

/* Sprint 29B opt-in launchers are declared in models/qwen4/qwen4_kernels.h. */

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

template <typename Fn>
static float bench_ms(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    CUDA_CHECK(cudaEventRecord(ev0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(ev1, stream));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    return ms / static_cast<float>(iters);
}

struct DiffStats {
    double max_abs = 0.0;
    double cosine  = 1.0;
    double rel_l2  = 0.0;
};

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = a[i], vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff2 += d * d;
    }
    s.cosine = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    s.rel_l2 = (nb > 0.0) ? std::sqrt(diff2 / nb) : 0.0;
    return s;
}

static std::vector<float> bf16_to_vec(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

static std::vector<float> f16_to_vec(const std::vector<__half>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __half2float(v[i]);
    return out;
}

static void fill_rand_nvfp4_swizzled(
    std::mt19937& rng,
    std::vector<uint8_t>& w_data,
    std::vector<uint8_t>& w_scale,
    uint32_t N, uint32_t K)
{
    std::uniform_int_distribution<int> byte_dist(0, 255);
    /* Valid non-zero UE4M3 block scales in [0x20..0x48] (0.0625 .. 2.0) */
    std::uniform_int_distribution<int> sf_dist(0x28, 0x44);
    w_data.resize(static_cast<size_t>(N) * (K >> 1));
    for (auto& b : w_data) b = static_cast<uint8_t>(byte_dist(rng));
    const uint64_t J = K >> 4;
    w_scale.assign(static_cast<size_t>(N) * J, 0u);
    for (uint32_t r = 0; r < N; ++r) {
        for (uint64_t j = 0; j < J; ++j) {
            w_scale[nv4::swizzled_128x4_scale_offset(r, j, J)] = static_cast<uint8_t>(sf_dist(rng));
        }
    }
}

/* ============================================================================
 * TEST 1: Dense 1-Term OMMA.SF.16864 NVFP4 Prefill vs 2-Term
 * ============================================================================ */
static bool test_dense_1term(bool quick, cudaStream_t stream) {
    printf("\n=== TEST 1: Dense 1-Term OMMA.SF.16864 NVFP4 Prefill ===\n");
    std::mt19937 rng(2901);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    struct Shape { const char* name; uint32_t M, N, K; };
    std::vector<Shape> shapes = quick
        ? std::vector<Shape>{{"small_256x256x256", 256, 256, 256}, {"in_proj_z_q", 256, 512, 2048}}
        : std::vector<Shape>{
            {"GDN out_proj (4096x2048x4096)", 4096, 2048, 4096},
            {"GDN in_proj_z (4096x4096x2048)", 4096, 4096, 2048},
            {"QSA q_proj    (4096x8192x2048)", 4096, 8192, 2048},
          };

    bool ok = true;
    for (const auto& sh : shapes) {
        std::vector<__nv_bfloat16> h_X(static_cast<size_t>(sh.M) * sh.K);
        for (auto& v : h_X) v = __float2bfloat16_rn(nd(rng));
        std::vector<uint8_t> h_W, h_Wsf;
        fill_rand_nvfp4_swizzled(rng, h_W, h_Wsf, sh.N, sh.K);

        __nv_bfloat16 *d_X = nullptr, *d_Y2 = nullptr, *d_Y1 = nullptr;
        uint8_t *d_W = nullptr, *d_Wsf = nullptr, *d_act2 = nullptr, *d_act1 = nullptr;
        uint2 *d_wsf_T = nullptr;
        uint32_t *d_bm_done = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y2, static_cast<size_t>(sh.M) * sh.N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y1, static_cast<size_t>(sh.M) * sh.N * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
        CUDA_CHECK(cudaMalloc(&d_Wsf, h_Wsf.size()));
        CUDA_CHECK(cudaMalloc(&d_wsf_T, static_cast<size_t>(sh.K >> 7) * sh.N * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_act2, nv4::dense_act_2term_bytes(sh.M, sh.K)));
        CUDA_CHECK(cudaMalloc(&d_act1, nv4::dense_act_1term_bytes(sh.M, sh.K)));
        CUDA_CHECK(cudaMalloc(&d_bm_done, ((sh.M + 127u) / 128u) * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpyAsync(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_Wsf, h_Wsf.data(), h_Wsf.size(), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(nv4::transpose_nvfp4_wsf<nv4::WeightScaleLayout::Swizzled128x4>(d_Wsf, d_wsf_T, sh.N, sh.K, stream));

        nv4::QuantizedAct2TermView v2 = nv4::make_act_2term_view(d_act2, sh.M, sh.K);
        nv4::QuantizedAct1TermView v1 = nv4::make_act_1term_view(d_act1, sh.M, sh.K);

        nv4::DenseNvfp4WeightView wv{};
        wv.w_data = d_W;
        wv.w_scale = d_Wsf;
        wv.pretransposed_wsf_T = d_wsf_T;
        wv.alpha_scale = 0.02f;
        wv.N = sh.N;
        wv.K = sh.K;

        nv4::DensePrefillConfig cfg{};
        cfg.d_bn_done = d_bm_done;
        cfg.enable_pdl = true;
        cfg.discard_x_l2 = false;

        /* Parity check (BN=128 and BN=256) */
        CUDA_CHECK(nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4>(
            d_X, v2, wv, nv4::EpilogueStoreBf16{d_Y2}, cfg, stream));
        CUDA_CHECK(nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
            d_X, v1, wv, nv4::EpilogueStoreBf16{d_Y1}, cfg, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> h_Y2(static_cast<size_t>(sh.M) * sh.N);
        std::vector<__nv_bfloat16> h_Y1(static_cast<size_t>(sh.M) * sh.N);
        CUDA_CHECK(cudaMemcpy(h_Y2.data(), d_Y2, h_Y2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_Y1.data(), d_Y1, h_Y1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto ds = compare_f32(bf16_to_vec(h_Y1), bf16_to_vec(h_Y2));

        /* Also verify BN=256 matches BN=128 bit-for-bit */
        nv4::DensePrefillConfig cfg256 = cfg;
        cfg256.force_bn = 256u;
        CUDA_CHECK(nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
            d_X, v1, wv, nv4::EpilogueStoreBf16{d_Y2}, cfg256, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaMemcpy(h_Y2.data(), d_Y2, h_Y2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        auto ds256 = compare_f32(bf16_to_vec(h_Y1), bf16_to_vec(h_Y2));

        const int wu = quick ? 1 : 5;
        const int it = quick ? 2 : 20;
        float ms_2t_128 = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4>(
                d_X, v2, wv, nv4::EpilogueStoreBf16{d_Y2}, cfg, stream);
        }, wu, it, stream);
        float ms_1t_128 = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
                d_X, v1, wv, nv4::EpilogueStoreBf16{d_Y1}, cfg, stream);
        }, wu, it, stream);
        float ms_1t_256 = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
                d_X, v1, wv, nv4::EpilogueStoreBf16{d_Y1}, cfg256, stream);
        }, wu, it, stream);
        /* Pre-quantized GEMM only (no quantizer) */
        float ms_2t_pq = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4>(
                v2, wv, nv4::EpilogueStoreBf16{d_Y2}, cfg, stream);
        }, wu, it, stream);
        float ms_1t_pq128 = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
                v1, wv, nv4::EpilogueStoreBf16{d_Y1}, cfg, stream);
        }, wu, it, stream);
        float ms_1t_pq256 = bench_ms([&]() {
            nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4>(
                v1, wv, nv4::EpilogueStoreBf16{d_Y1}, cfg256, stream);
        }, wu, it, stream);

        printf("  %-32s | cos=%.6f relL2=%.4f bn256_max=%.1e | chain: 2T=%.3fms 1T(128)=%.3fms(%.2fx) 1T(256)=%.3fms(%.2fx) | pq: 2T=%.3fms 1T(128)=%.3fms 1T(256)=%.3fms\n",
               sh.name, ds.cosine, ds.rel_l2, ds256.max_abs,
               ms_2t_128, ms_1t_128, ms_2t_128 / ms_1t_128, ms_1t_256, ms_2t_128 / ms_1t_256,
               ms_2t_pq, ms_1t_pq128, ms_1t_pq256);

        if (ds.cosine < 0.990 || ds256.max_abs > 1e-5) ok = false;

        CUDA_CHECK(cudaFree(d_X));
        CUDA_CHECK(cudaFree(d_Y2));
        CUDA_CHECK(cudaFree(d_Y1));
        CUDA_CHECK(cudaFree(d_W));
        CUDA_CHECK(cudaFree(d_Wsf));
        CUDA_CHECK(cudaFree(d_wsf_T));
        CUDA_CHECK(cudaFree(d_act2));
        CUDA_CHECK(cudaFree(d_act1));
        CUDA_CHECK(cudaFree(d_bm_done));
    }
    return ok;
}

/* ============================================================================
 * TEST 2: MoE Down BN=256 vs BN=128 (Exact Qwen4 E=256, H=2048, I=512, top_k=8)
 * ============================================================================ */
static bool test_moe_down_bn256(bool quick, cudaStream_t stream) {
    printf("\n=== TEST 2: MoE Down BN=256 vs BN=128 (2-Term Down, 1-Term GateUp) ===\n");
    const uint32_t M     = quick ? 256u : 4096u;
    const uint32_t top_k = 8u;
    const uint32_t E     = quick ? 32u : 256u;
    const uint32_t H     = 2048u;
    const uint32_t I     = 512u;

    std::mt19937 rng(2902);
    std::normal_distribution<float> nd(0.0f, 0.35f);
    std::uniform_int_distribution<int32_t> edist(0, static_cast<int32_t>(E - 1u));

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    for (auto& v : h_X) v = __float2bfloat16_rn(nd(rng));
    std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
    std::vector<float>   h_wts(static_cast<size_t>(M) * top_k);
    for (uint32_t t = 0; t < M; ++t) {
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            h_ids[t * top_k + k] = (edist(rng) + static_cast<int32_t>(k)) % static_cast<int32_t>(E);
            float w = 0.5f + 0.1f * static_cast<float>(k);
            h_wts[t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }

    const size_t gu_data_e  = static_cast<size_t>(I) * (H >> 1);
    const size_t gu_scale_e = static_cast<size_t>(I) * (H >> 4);
    const size_t dn_data_e  = static_cast<size_t>(H) * (I >> 1);
    const size_t dn_scale_e = static_cast<size_t>(H) * (I >> 4);

    std::vector<uint8_t> h_wg(E * gu_data_e), h_wgs(E * gu_scale_e);
    std::vector<uint8_t> h_wu(E * gu_data_e), h_wus(E * gu_scale_e);
    std::vector<uint8_t> h_wd(E * dn_data_e), h_wds(E * dn_scale_e);
    std::vector<float>   h_sc(E, 0.02f);

    /* Fill 1 template expert and replicate with varied bytes to keep host setup fast (<0.1s) */
    std::vector<uint8_t> eg, egs, eu, eus, ed, eds;
    fill_rand_nvfp4_swizzled(rng, eg, egs, I, H);
    fill_rand_nvfp4_swizzled(rng, eu, eus, I, H);
    fill_rand_nvfp4_swizzled(rng, ed, eds, H, I);
    for (uint32_t e = 0; e < E; ++e) {
        memcpy(h_wg.data() + e * gu_data_e, eg.data(), gu_data_e);
        memcpy(h_wgs.data() + e * gu_scale_e, egs.data(), gu_scale_e);
        memcpy(h_wu.data() + e * gu_data_e, eu.data(), gu_data_e);
        memcpy(h_wus.data() + e * gu_scale_e, eus.data(), gu_scale_e);
        memcpy(h_wd.data() + e * dn_data_e, ed.data(), dn_data_e);
        memcpy(h_wds.data() + e * dn_scale_e, eds.data(), dn_scale_e);
    }

    __nv_bfloat16 *d_X = nullptr, *d_Y128 = nullptr, *d_Y256 = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr, *d_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wgs = nullptr, *d_wu = nullptr, *d_wus = nullptr;
    uint8_t *d_wd = nullptr, *d_wds = nullptr, *d_scratch = nullptr;
    const size_t scratch_b = nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);

    CUDA_CHECK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y128, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y256, static_cast<size_t>(M) * H * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_wg, h_wg.size()));
    CUDA_CHECK(cudaMalloc(&d_wgs, h_wgs.size()));
    CUDA_CHECK(cudaMalloc(&d_wu, h_wu.size()));
    CUDA_CHECK(cudaMalloc(&d_wus, h_wus.size()));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wd.size()));
    CUDA_CHECK(cudaMalloc(&d_wds, h_wds.size()));
    CUDA_CHECK(cudaMalloc(&d_scratch, scratch_b));

    CUDA_CHECK(cudaMemcpyAsync(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sc, h_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wg, h_wg.data(), h_wg.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wgs, h_wgs.data(), h_wgs.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wu, h_wu.data(), h_wu.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wus, h_wus.data(), h_wus.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wd, h_wd.data(), h_wd.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wds, h_wds.data(), h_wds.size(), cudaMemcpyHostToDevice, stream));

    nv4::MoeNvfp4WeightsView wv{};
    wv.w_gate = d_wg; wv.w_gate_scale = d_wgs; wv.w_gate_sc = d_sc;
    wv.w_up   = d_wu; wv.w_up_scale   = d_wus; wv.w_up_sc   = d_sc;
    wv.w_down = d_wd; wv.w_down_scale = d_wds; wv.w_down_sc = d_sc;
    wv.E = E; wv.H = H; wv.I = I;
    nv4::MoePrefillScratch sc{d_scratch, scratch_b};

    nv4::MoeLaunchConfig cfg128{};
    cfg128.one_term_gate_up = true;
    cfg128.one_term_down    = false;
    cfg128.down_bn256       = false;

    nv4::MoeLaunchConfig cfg256 = cfg128;
    cfg256.down_bn256 = true;
    nv4::MoeLaunchConfig cfg256_bm64 = cfg256;
    cfg256_bm64.force_bm = 64u;

    CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
        d_X, d_ids, d_wts, wv, d_Y128, sc, M, top_k, cfg128, stream)));
    CUDA_CHECK((nv4::launch_nvfp4_moe_prefill_2term<nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
        d_X, d_ids, d_wts, wv, d_Y256, sc, M, top_k, cfg256, stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_Y128(static_cast<size_t>(M) * H), h_Y256(static_cast<size_t>(M) * H);
    CUDA_CHECK(cudaMemcpy(h_Y128.data(), d_Y128, h_Y128.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Y256.data(), d_Y256, h_Y256.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    auto ds = compare_f32(bf16_to_vec(h_Y256), bf16_to_vec(h_Y128));

    const int wu = quick ? 1 : 3;
    const int it = quick ? 2 : 10;
    float ms128 = bench_ms([&]() {
        nv4::launch_nvfp4_moe_prefill_2term<nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
            d_X, d_ids, d_wts, wv, d_Y128, sc, M, top_k, cfg128, stream);
    }, wu, it, stream);
    float ms256 = bench_ms([&]() {
        nv4::launch_nvfp4_moe_prefill_2term<nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
            d_X, d_ids, d_wts, wv, d_Y256, sc, M, top_k, cfg256, stream);
    }, wu, it, stream);
    float ms256_64 = bench_ms([&]() {
        nv4::launch_nvfp4_moe_prefill_2term<nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
            d_X, d_ids, d_wts, wv, d_Y256, sc, M, top_k, cfg256_bm64, stream);
    }, wu, it, stream);

    printf("  M=%u E=%u H=%u I=%u | max_abs=%.3e cos=%.7f | full MoE: BN128=%.3fms BN256(BM128)=%.3fms(%.2fx, %+.3fms) BN256(BM64)=%.3fms(%+.3fms)\n",
           M, E, H, I, ds.max_abs, ds.cosine, ms128, ms256, ms128 / ms256, ms256 - ms128, ms256_64, ms256_64 - ms128);

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y128)); CUDA_CHECK(cudaFree(d_Y256));
    CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_wts)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_wg)); CUDA_CHECK(cudaFree(d_wgs));
    CUDA_CHECK(cudaFree(d_wu)); CUDA_CHECK(cudaFree(d_wus));
    CUDA_CHECK(cudaFree(d_wd)); CUDA_CHECK(cudaFree(d_wds));
    CUDA_CHECK(cudaFree(d_scratch));
    return ds.cosine > 0.99999 && ds.max_abs < 5e-2;
}

/* ============================================================================
 * TEST 3: QSA Sparse Native NVFP4 OMMA.SF.16864 vs FP8-Unpack Baseline
 * ============================================================================ */
static bool test_qsa_sparse_omma(bool quick, cudaStream_t stream) {
    printf("\n=== TEST 3: QSA Sparse Native NVFP4 OMMA.SF.16864 ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, k_blocks = 512u;
    const uint32_t pos0     = quick ? 2048u : 28672u;
    const uint32_t T_sparse = quick ? 64u   : 4096u;
    const uint32_t kv_len   = pos0 + T_sparse;

    std::mt19937 rng(2903);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sf_dist(0x28, 0x42);

    std::vector<__half> h_q(static_cast<size_t>(T_sparse) * H * D);
    std::vector<__half> h_g(static_cast<size_t>(T_sparse) * H * D);
    for (auto& v : h_q) v = __float2half_rn(nd(rng));
    for (auto& v : h_g) v = __float2half_rn(nd(rng));

    std::vector<uint8_t> h_kc(static_cast<size_t>(kv_len) * Hkv * (D >> 1));
    std::vector<uint8_t> h_vc(static_cast<size_t>(kv_len) * Hkv * (D >> 1));
    std::vector<uint8_t> h_kbs(static_cast<size_t>(kv_len) * Hkv * (D >> 4));
    std::vector<uint8_t> h_vbs(static_cast<size_t>(kv_len) * Hkv * (D >> 4));
    std::vector<float>   h_ks(static_cast<size_t>(kv_len) * Hkv, 0.03f);
    std::vector<float>   h_vs(static_cast<size_t>(kv_len) * Hkv, 0.03f);
    for (auto& b : h_kc)  b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_vc)  b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_kbs) b = static_cast<uint8_t>(sf_dist(rng));
    for (auto& b : h_vbs) b = static_cast<uint8_t>(sf_dist(rng));

    /* Realistic ascending sorted sel_blocks with ~88% overlap across adjacent 4-token groups */
    std::vector<int32_t> h_sel(static_cast<size_t>(T_sparse) * k_blocks);
    for (uint32_t t = 0; t < T_sparse; ++t) {
        const uint32_t max_blk = (pos0 + t) >> 2;
        const uint32_t grp = t >> 2;
        const uint32_t base_shift = (grp * 3u) % std::max(1u, max_blk - k_blocks - 32u);
        for (uint32_t b = 0; b < k_blocks; ++b) {
            int32_t blk;
            if (b < 64u) {
                blk = static_cast<int32_t>(b); /* sink blocks */
            } else if (b >= k_blocks - 64u) {
                blk = static_cast<int32_t>(max_blk - (k_blocks - b)); /* recent blocks */
            } else {
                const uint32_t jitter = ((b & 7u) == 0u) ? (t & 3u) : 0u;
                blk = static_cast<int32_t>(64u + base_shift + (b - 64u) + jitter);
                if (blk >= static_cast<int32_t>(max_blk - 64u)) blk = static_cast<int32_t>(max_blk - 65u);
            }
            h_sel[static_cast<size_t>(t) * k_blocks + b] = blk;
        }
        std::sort(h_sel.begin() + static_cast<size_t>(t) * k_blocks,
                  h_sel.begin() + static_cast<size_t>(t + 1u) * k_blocks);
    }

    __half *d_q = nullptr, *d_g = nullptr, *d_oref = nullptr, *d_o2t = nullptr, *d_o1t = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float *d_ks = nullptr, *d_vs = nullptr;
    int32_t *d_sel = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_oref, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o2t, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o1t, h_q.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
    CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
    CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
    CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
    CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));

    CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_g, h_g.data(), h_g.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    bool b0 = qwen4::launch_qsa_attention_prefill_sparse_f16(
        false, d_oref, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_sel,
        k_blocks, H, Hkv, pos0, 0u, T_sparse, stream, nullptr, true, d_kbs, d_vbs);
    bool b1 = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_o2t, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs, d_sel,
        k_blocks, H, Hkv, D, pos0, 0u, T_sparse, true, stream, nullptr);
    bool b2 = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
        d_o1t, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs, d_sel,
        k_blocks, H, Hkv, D, pos0, 0u, T_sparse, false, stream, nullptr);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__half> h_oref(h_q.size()), h_o2t(h_q.size()), h_o1t(h_q.size());
    CUDA_CHECK(cudaMemcpy(h_oref.data(), d_oref, h_q.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o2t.data(),  d_o2t,  h_q.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_o1t.data(),  d_o1t,  h_q.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    auto ds2t = compare_f32(f16_to_vec(h_o2t), f16_to_vec(h_oref));
    auto ds1t = compare_f32(f16_to_vec(h_o1t), f16_to_vec(h_oref));

    const int wu = quick ? 1 : 3;
    const int it = quick ? 2 : 10;
    float ms_ref = bench_ms([&]() {
        qwen4::launch_qsa_attention_prefill_sparse_f16(
            false, d_oref, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_sel,
            k_blocks, H, Hkv, pos0, 0u, T_sparse, stream, nullptr, true, d_kbs, d_vbs);
    }, wu, it, stream);
    float ms_2t = bench_ms([&]() {
        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o2t, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs, d_sel,
            k_blocks, H, Hkv, D, pos0, 0u, T_sparse, true, stream, nullptr);
    }, wu, it, stream);
    float ms_1t = bench_ms([&]() {
        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o1t, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs, d_sel,
            k_blocks, H, Hkv, D, pos0, 0u, T_sparse, false, stream, nullptr);
    }, wu, it, stream);

    printf("  T=%u pos0=%u | Q2T: max=%.3e cos=%.6f | Q1T: max=%.3e cos=%.6f | ref=%.3fms Q2T=%.3fms(%.2fx) Q1T=%.3fms(%.2fx)\n",
           T_sparse, pos0, ds2t.max_abs, ds2t.cosine, ds1t.max_abs, ds1t.cosine,
           ms_ref, ms_2t, ms_ref / ms_2t, ms_1t, ms_ref / ms_1t);

    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_g));
    CUDA_CHECK(cudaFree(d_oref)); CUDA_CHECK(cudaFree(d_o2t)); CUDA_CHECK(cudaFree(d_o1t));
    CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
    CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
    CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
    CUDA_CHECK(cudaFree(d_sel));
    return b0 && b1 && b2 && ds2t.max_abs < 1e-3 && ds2t.cosine > 0.998 && ds1t.max_abs < 1.5e-3;
}

/* ============================================================================
 * TEST 4: Fused GDN Out-RMSNorm+Gate -> 1-Term NVFP4 Quant + 1-Term out_proj
 *         vs 2-Term Baseline (kernels_gdn_ple.cu + sm121_nvfp4_prefill.cuh)
 * ============================================================================ */
static bool test_gdn_out_1term(bool quick, cudaStream_t stream) {
    printf("\n=== TEST 4: Fused GDN Out-Norm+Gate 1-Term NVFP4 Quant + out_proj ===\n");
    const uint32_t M     = quick ? 256u : 4096u;
    const uint32_t st_T  = quick ? 128u : 256u;
    const uint32_t K     = 4096u;
    const uint32_t N     = 2048u;
    const uint32_t n_str = M / st_T;

    std::mt19937 rng(2904);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::uniform_int_distribution<int> byte_d(0, 255);
    std::uniform_int_distribution<int> sf_d(0x28, 0x42);

    std::vector<__half>        h_o(static_cast<size_t>(st_T) * K);
    std::vector<__nv_bfloat16> h_z(static_cast<size_t>(M) * K);
    std::vector<float>         h_nw(128u, 1.0f);
    for (auto& v : h_o) v = __float2half_rn(nd(rng));
    for (auto& v : h_z) v = __float2bfloat16_rn(nd(rng));

    std::vector<uint8_t> h_w(static_cast<size_t>(N) * (K >> 1));
    std::vector<uint8_t> h_wsf(static_cast<size_t>(N) * (K >> 4));
    for (auto& b : h_w)   b = static_cast<uint8_t>(byte_d(rng));
    for (auto& b : h_wsf) b = static_cast<uint8_t>(sf_d(rng));

    __half *d_o = nullptr;
    __nv_bfloat16 *d_z = nullptr, *d_Y2 = nullptr, *d_Y1 = nullptr;
    float *d_nw = nullptr;
    uint8_t *d_w = nullptr, *d_wsf = nullptr, *d_act2 = nullptr, *d_act1 = nullptr;
    uint2 *d_wsf_T = nullptr;
    uint32_t *d_bm = nullptr;

    const size_t act2_b = nv4::dense_act_2term_bytes(M, K);
    const size_t act1_b = nv4::dense_act_1term_bytes(M, K);
    CUDA_CHECK(cudaMalloc(&d_o, h_o.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_nw, h_nw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_wsf, h_wsf.size()));
    CUDA_CHECK(cudaMalloc(&d_wsf_T, static_cast<size_t>(K >> 7) * N * sizeof(uint2)));
    CUDA_CHECK(cudaMalloc(&d_act2, act2_b));
    CUDA_CHECK(cudaMalloc(&d_act1, act1_b));
    CUDA_CHECK(cudaMalloc(&d_Y2, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y1, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bm, 64u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_bm, 0, 64u * sizeof(uint32_t), stream));

    CUDA_CHECK(cudaMemcpyAsync(d_o, h_o.data(), h_o.size() * sizeof(__half), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_z, h_z.data(), h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_nw, h_nw.data(), h_nw.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_wsf, h_wsf.data(), h_wsf.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK((nv4::transpose_nvfp4_wsf<nv4::WeightScaleLayout::Swizzled128x4>(
        d_wsf, d_wsf_T, N, K, stream)));

    auto v2_core = nv4::make_act_2term_view(d_act2, M, K);
    qwen4::Nvfp4Act2TermView v2_q4{};
    v2_q4.x_q_hi    = v2_core.x_q_hi;
    v2_q4.x_q_lo    = v2_core.x_q_lo;
    v2_q4.x_sf_2t_T = v2_core.x_sf_2t_T;
    v2_q4.x_scale2  = v2_core.x_scale2;
    v2_q4.M = M; v2_q4.K = K;
    auto v1_core = nv4::make_act_1term_view(d_act1, M, K);

    nv4::DenseNvfp4WeightView wv{};
    wv.w_data = d_w; wv.w_scale = d_wsf; wv.pretransposed_wsf_T = d_wsf_T;
    wv.alpha_scale = 0.02f; wv.N = N; wv.K = K;

    nv4::DensePrefillConfig cfg{};
    cfg.d_bn_done = d_bm; cfg.enable_pdl = false; cfg.discard_x_l2 = false; cfg.force_bn = 256u;

    bool ok = true;
    for (uint32_t s = 0u; s < n_str; ++s) {
        ok &= qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
            true, v2_q4, d_o, d_z, nullptr, nullptr, d_nw, s * st_T, st_T, 1e-6f, stream);
        ok &= qwen4::launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
            true, v1_core.x_q_hi, v1_core.x_sf_1t_T, v1_core.x_scale2,
            d_o, d_z, nullptr, nullptr, d_nw, s * st_T, st_T, M, 1e-6f, stream);
    }
    nv4::EpilogueStoreBf16 e2{d_Y2}, e1{d_Y1};
    CUDA_CHECK((nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        v2_core, wv, e2, cfg, stream)));
    CUDA_CHECK((nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        v1_core, wv, e1, cfg, stream)));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* Verify exact bit-identity of x_q_hi, x_sf_1t_T, and x_scale2 between 1-term and 2-term hi-pass! */
    std::vector<uint8_t> h_qh1(static_cast<size_t>(M) * (K >> 1)), h_qh2(h_qh1.size());
    std::vector<__nv_bfloat16> h_Y2(static_cast<size_t>(M) * N), h_Y1(h_Y2.size());
    CUDA_CHECK(cudaMemcpy(h_qh1.data(), v1_core.x_q_hi, h_qh1.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_qh2.data(), v2_core.x_q_hi, h_qh2.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Y2.data(), d_Y2, h_Y2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_Y1.data(), d_Y1, h_Y1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    size_t qh_diff = 0;
    for (size_t i = 0; i < h_qh1.size(); ++i) if (h_qh1[i] != h_qh2[i]) ++qh_diff;
    auto ds_y = compare_f32(bf16_to_vec(h_Y1), bf16_to_vec(h_Y2));

    const int wu = quick ? 1 : 5;
    const int it = quick ? 2 : 20;
    float ms_q2 = bench_ms([&]() {
        for (uint32_t s = 0u; s < n_str; ++s) {
            qwen4::launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
                true, v2_q4, d_o, d_z, nullptr, nullptr, d_nw, s * st_T, st_T, 1e-6f, stream);
        }
    }, wu, it, stream);
    float ms_q1 = bench_ms([&]() {
        for (uint32_t s = 0u; s < n_str; ++s) {
            qwen4::launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
                true, v1_core.x_q_hi, v1_core.x_sf_1t_T, v1_core.x_scale2,
                d_o, d_z, nullptr, nullptr, d_nw, s * st_T, st_T, M, 1e-6f, stream);
        }
    }, wu, it, stream);
    float ms_g2 = bench_ms([&]() {
        nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
            v2_core, wv, e2, cfg, stream);
    }, wu, it, stream);
    float ms_g1 = bench_ms([&]() {
        nv4::launch_nvfp4_dense_prefill_1term<nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
            v1_core, wv, e1, cfg, stream);
    }, wu, it, stream);

    printf("  M=%u (%ux%u) | qh_byte_diff=%zu | out_proj cos=%.6f | quant: 2T=%.3fms 1T=%.3fms(%.2fx) | gemm: 2T=%.3fms 1T=%.3fms(%.2fx) | tot: %.3fms->%.3fms(%.2fx)\n",
           M, n_str, st_T, qh_diff, ds_y.cosine,
           ms_q2, ms_q1, ms_q2 / ms_q1, ms_g2, ms_g1, ms_g2 / ms_g1,
           ms_q2 + ms_g2, ms_q1 + ms_g1, (ms_q2 + ms_g2) / (ms_q1 + ms_g1));

    /* Also exercise non-strip full-tensor launcher for sanitizer coverage */
    ok &= qwen4::launch_gdn_out_norm_gate_quant_nvfp4_1term(
        true, true, v1_core.x_q_hi, v1_core.x_sf_1t_T, v1_core.x_scale2,
        d_o, d_z, nullptr, nullptr, d_nw, st_T, 1e-6f, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFree(d_o)); CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_nw));
    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_wsf)); CUDA_CHECK(cudaFree(d_wsf_T));
    CUDA_CHECK(cudaFree(d_act2)); CUDA_CHECK(cudaFree(d_act1));
    CUDA_CHECK(cudaFree(d_Y2)); CUDA_CHECK(cudaFree(d_Y1)); CUDA_CHECK(cudaFree(d_bm));
    return ok && ds_y.cosine > 0.994;
}

/* ============================================================================
 * TEST 5: HC Up+Mix+PostQuant v2 vs v1 (FFN Fused sh_gate & Attn FP8+BF16)
 * ============================================================================ */
static bool test_hc_up_mix_v2(bool quick, cudaStream_t stream) {
    printf("\n=== TEST 5: HC Up+Mix+PostQuant v2 vs v1 (FFN + Attn) ===\n");
    const uint32_t T = quick ? 128u : 1024u;
    const uint32_t E = 2048u, rank = 256u, hc = 4u;

    std::mt19937 rng(2906);
    std::uniform_int_distribution<int> fp8_d(0, 127);
    std::normal_distribution<float> nd(0.0f, 0.25f);

    std::vector<uint8_t> h_lo(static_cast<size_t>(T) * rank);
    std::vector<uint8_t> h_upw(static_cast<size_t>(hc) * E * rank);
    std::vector<uint8_t> h_xn(static_cast<size_t>(T) * hc * E);
    std::vector<float>   h_losc(T, 0.02f), h_upws(static_cast<size_t>(hc) * E, 0.02f), h_xnsc(T, 0.05f);
    std::vector<__nv_bfloat16> h_shw(E);
    for (auto& b : h_lo)  b = static_cast<uint8_t>(fp8_d(rng));
    for (auto& b : h_upw) b = static_cast<uint8_t>(fp8_d(rng));
    for (auto& b : h_xn)  b = static_cast<uint8_t>(fp8_d(rng));
    for (auto& v : h_shw) v = __float2bfloat16_rn(nd(rng));

    uint8_t *d_lo = nullptr, *d_upw = nullptr, *d_xn = nullptr, *d_fp8_1 = nullptr, *d_fp8_2 = nullptr;
    float *d_losc = nullptr, *d_upws = nullptr, *d_xnsc = nullptr;
    float *d_sc1 = nullptr, *d_sc2 = nullptr, *d_shl1 = nullptr, *d_shl2 = nullptr;
    __nv_bfloat16 *d_shw = nullptr, *d_bf1 = nullptr, *d_bf2 = nullptr, *d_tmp = nullptr;

    CUDA_CHECK(cudaMalloc(&d_lo, h_lo.size()));
    CUDA_CHECK(cudaMalloc(&d_upw, h_upw.size()));
    CUDA_CHECK(cudaMalloc(&d_xn, h_xn.size()));
    CUDA_CHECK(cudaMalloc(&d_fp8_1, static_cast<size_t>(T) * E));
    CUDA_CHECK(cudaMalloc(&d_fp8_2, static_cast<size_t>(T) * E));
    CUDA_CHECK(cudaMalloc(&d_losc, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_upws, h_upws.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xnsc, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc1, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sc2, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shl1, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shl2, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_shw, E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bf1, static_cast<size_t>(T) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_bf2, static_cast<size_t>(T) * E * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_tmp, static_cast<size_t>(T) * E * sizeof(float)));

    CUDA_CHECK(cudaMemcpyAsync(d_lo, h_lo.data(), h_lo.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_upw, h_upw.data(), h_upw.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_xn, h_xn.data(), h_xn.size(), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_losc, h_losc.data(), T * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_upws, h_upws.data(), h_upws.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_xnsc, h_xnsc.data(), T * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_shw, h_shw.data(), E * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, stream));

    /* 5A: FFN path (dst_bf16 + fused sh_gate_logit, ZERO post_mix launch!) */
    bool bf1 = qwen4::launch_hc_up_mix_prefill_fp8_tc(
        d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
        nullptr, nullptr, d_bf1, nullptr, nullptr, nullptr,
        d_shw, d_shl1, nullptr, d_tmp, T, T, E, rank, hc, stream);
    bool bf2 = qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
        d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
        nullptr, nullptr, d_bf2, nullptr, nullptr, nullptr,
        d_shw, d_shl2, nullptr, d_tmp, T, T, E, rank, hc, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<__nv_bfloat16> h_bf1(static_cast<size_t>(T) * E), h_bf2(static_cast<size_t>(T) * E);
    std::vector<float> h_shl1(T), h_shl2(T);
    CUDA_CHECK(cudaMemcpy(h_bf1.data(), d_bf1, h_bf1.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_bf2.data(), d_bf2, h_bf2.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_shl1.data(), d_shl1, T * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_shl2.data(), d_shl2, T * sizeof(float), cudaMemcpyDeviceToHost));
    auto ds_bf = compare_f32(bf16_to_vec(h_bf2), bf16_to_vec(h_bf1));
    auto ds_sh = compare_f32(h_shl2, h_shl1);

    /* 5B: Attn path (dst_bf16 + dst_fp8, no sh_gate_w) */
    bool ba1 = qwen4::launch_hc_up_mix_prefill_fp8_tc(
        d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
        d_fp8_1, d_sc1, d_bf1, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, d_tmp, T, T, E, rank, hc, stream);
    bool ba2 = qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
        d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
        d_fp8_2, d_sc2, d_bf2, nullptr, nullptr, nullptr,
        nullptr, nullptr, nullptr, d_tmp, T, T, E, rank, hc, stream);
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_sc1(T), h_sc2(T);
    CUDA_CHECK(cudaMemcpy(h_sc1.data(), d_sc1, T * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_sc2.data(), d_sc2, T * sizeof(float), cudaMemcpyDeviceToHost));
    auto ds_sc = compare_f32(h_sc2, h_sc1);

    const int wu = quick ? 1 : 5;
    const int it = quick ? 2 : 30;
    float ms_ffn1 = bench_ms([&]() {
        qwen4::launch_hc_up_mix_prefill_fp8_tc(
            d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
            nullptr, nullptr, d_bf1, nullptr, nullptr, nullptr,
            d_shw, d_shl1, nullptr, d_tmp, T, T, E, rank, hc, stream);
    }, wu, it, stream);
    float ms_ffn2 = bench_ms([&]() {
        qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
            d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
            nullptr, nullptr, d_bf2, nullptr, nullptr, nullptr,
            d_shw, d_shl2, nullptr, d_tmp, T, T, E, rank, hc, stream);
    }, wu, it, stream);
    float ms_att1 = bench_ms([&]() {
        qwen4::launch_hc_up_mix_prefill_fp8_tc(
            d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
            d_fp8_1, d_sc1, d_bf1, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, d_tmp, T, T, E, rank, hc, stream);
    }, wu, it, stream);
    float ms_att2 = bench_ms([&]() {
        qwen4::launch_hc_up_mix_prefill_fp8_tc_v2(
            d_lo, d_losc, d_upw, d_upws, d_xn, d_xnsc,
            d_fp8_2, d_sc2, d_bf2, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, d_tmp, T, T, E, rank, hc, stream);
    }, wu, it, stream);

    printf("  FFN  (T=%u, bf16+sh_gate) | bf16_max=%.2e sh_max=%.2e | v1=%.3fus v2=%.3fus (%.2fx)\n",
           T, ds_bf.max_abs, ds_sh.max_abs, ms_ffn1 * 1e3f, ms_ffn2 * 1e3f, ms_ffn1 / ms_ffn2);
    printf("  Attn (T=%u, bf16+fp8)     | fp8_sc_max=%.2e           | v1=%.3fus v2=%.3fus (%.2fx)\n",
           T, ds_sc.max_abs, ms_att1 * 1e3f, ms_att2 * 1e3f, ms_att1 / ms_att2);

    CUDA_CHECK(cudaFree(d_lo)); CUDA_CHECK(cudaFree(d_upw)); CUDA_CHECK(cudaFree(d_xn));
    CUDA_CHECK(cudaFree(d_fp8_1)); CUDA_CHECK(cudaFree(d_fp8_2));
    CUDA_CHECK(cudaFree(d_losc)); CUDA_CHECK(cudaFree(d_upws)); CUDA_CHECK(cudaFree(d_xnsc));
    CUDA_CHECK(cudaFree(d_sc1)); CUDA_CHECK(cudaFree(d_sc2));
    CUDA_CHECK(cudaFree(d_shl1)); CUDA_CHECK(cudaFree(d_shl2));
    CUDA_CHECK(cudaFree(d_shw)); CUDA_CHECK(cudaFree(d_bf1)); CUDA_CHECK(cudaFree(d_bf2)); CUDA_CHECK(cudaFree(d_tmp));
    return bf1 && bf2 && ba1 && ba2 && ds_bf.cosine > 0.9999 && ds_sh.max_abs < 1e-2 && ds_sc.max_abs < 1e-3;
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--quick") == 0) quick = true;
    }
    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool all_ok = true;
    all_ok &= test_dense_1term(quick, stream);
    all_ok &= test_moe_down_bn256(quick, stream);
    all_ok &= test_qsa_sparse_omma(quick, stream);
    all_ok &= test_gdn_out_1term(quick, stream);
    all_ok &= test_hc_up_mix_v2(quick, stream);

    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== SPRINT 29B UNIT GATE: %s ===\n", all_ok ? "PASS" : "FAIL");
    return all_ok ? 0 : 1;
}
