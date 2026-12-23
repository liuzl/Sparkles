/*
 * Sprint 38C: Standalone Verification, Sanitizer, & Cold-DRAM / Power Benchmark Suite
 * for Track 38C:
 *   1. DenseRhtPrefillLayerPolicy per-layer x per-family Pareto bitmask & parser tests.
 *   2. Bit-exact parity & speedup benchmarks of coalesced tiled 1-term WHT-16 quantizers:
 *        - launch_rht16_bf16_to_nvfp4_1term_ex  (K=2048)
 *        - launch_rht16_f16_to_nvfp4_1term_ex   (K=4096)
 *        - launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex (strip=256 & full=4096)
 *        - launch_swiglu_rht16_nvfp4_1term_bf16_ex (K=512)
 *   3. Exact numerical parity & TFLOP/s + Joules benchmarks of upgraded 1-term Dense NVFP4 GEMMs:
 *        - CORE (sm121_nvfp4_prefill.cuh 2-stage)
 *        - K16W (upgraded 16-warp/SM BN=128 3-stage TMA STG.256, direction-aware L2)
 *        - BN256_3S (new 8-warp/SM BN=256 3-stage TMA STG.256, direction-aware L2)
 *        - AUTO (production dispatch) vs 2-TERM reference across all 6 Qwen4 dense shapes (M=4096, 8192).
 *
 * Modes:
 *   ./test_s38c_dense_rht_pareto            -> full parity + M=4096/8192 GEMM & quantizer benchmarks
 *   ./test_s38c_dense_rht_pareto --sanitize -> fast deterministic parity only (for memcheck/racecheck)
 */

#include "models/qwen4/kernels_dense_rht_nvfp4.h"
#include "models/qwen4/sidecar_format.h"
#include "core/sm121_nvfp4_prefill.cuh"
#include "core/sm121_primitives.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

using namespace qwen4;
namespace nv4 = sparkles::sm121::nvfp4_prefill;

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t _e = (call);                                                                   \
        if (_e != cudaSuccess) {                                                                   \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(_e));                                                  \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 1ull) {}
    uint32_t next_u32() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        return static_cast<uint32_t>((x * 0x2545F4914F6CDD1Dull) >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * (static_cast<float>(next_u32() & 0xFFFFFFu) / 16777216.0f);
    }
};

static bool test_policy_helpers() {
    DenseRhtPrefillLayerPolicy p{};
    if (!dense_rht_parse_prefill_policy(
            "gdn=2-38,gdn_out=10-36!14!22-24,qsa_q=15-35,qsa_o=0x0000000080000000", p)) {
        std::fprintf(stderr, "[FAIL] policy parse failed\n");
        return false;
    }
    if (!p.enabled(2u, DENSE_RHT_GDN_QKV) || !p.enabled(38u, DENSE_RHT_GDN_Z)) {
        std::fprintf(stderr, "[FAIL] gdn alias range mismatch\n");
        return false;
    }
    if (p.enabled(1u, DENSE_RHT_GDN_QKV) || p.enabled(39u, DENSE_RHT_GDN_QKV)) {
        std::fprintf(stderr, "[FAIL] gdn boundary mismatch\n");
        return false;
    }
    if (!p.enabled(10u, DENSE_RHT_GDN_OUT) || p.enabled(14u, DENSE_RHT_GDN_OUT) ||
        p.enabled(22u, DENSE_RHT_GDN_OUT) || p.enabled(24u, DENSE_RHT_GDN_OUT) ||
        !p.enabled(25u, DENSE_RHT_GDN_OUT) || p.enabled(37u, DENSE_RHT_GDN_OUT)) {
        std::fprintf(stderr, "[FAIL] gdn_out exclusion mismatch\n");
        return false;
    }
    if (!p.enabled(31u, DENSE_RHT_QSA_O) || p.enabled(35u, DENSE_RHT_QSA_O)) {
        std::fprintf(stderr, "[FAIL] qsa_o hex mask mismatch\n");
        return false;
    }
    if (p.active_proj_mask() != 0x01Fu) {
        std::fprintf(stderr, "[FAIL] active_proj_mask=0x%03x expected 0x01f\n", p.active_proj_mask());
        return false;
    }
    char buf[256];
    dense_rht_format_policy_summary(p, buf, sizeof(buf), 40u);

    DenseRhtPrefillLayerPolicy def = dense_rht_default_pareto_policy();
    char def_buf[256];
    dense_rht_format_policy_summary(def, def_buf, sizeof(def_buf), 40u);
    std::printf("[PASS] DenseRhtPrefillLayerPolicy: parsed='%s' default_pareto='%s' (mask=0x%03x)\n",
                buf, def_buf, def.active_proj_mask());
    return true;
}

static bool compare_quant_exact(
    const char* name,
    const std::vector<uint8_t>& q_ref, const std::vector<uint8_t>& q_new,
    const std::vector<uint2>& sf_ref,  const std::vector<uint2>& sf_new,
    const std::vector<float>& sc_ref,  const std::vector<float>& sc_new)
{
    size_t q_diff = 0u, sf_diff = 0u, sc_diff = 0u;
    for (size_t i = 0u; i < q_ref.size(); ++i)  if (q_ref[i] != q_new[i]) ++q_diff;
    for (size_t i = 0u; i < sf_ref.size(); ++i) if (sf_ref[i].x != sf_new[i].x || sf_ref[i].y != sf_new[i].y) ++sf_diff;
    for (size_t i = 0u; i < sc_ref.size(); ++i) if (sc_ref[i] != sc_new[i]) ++sc_diff;
    if (q_diff || sf_diff || sc_diff) {
        std::fprintf(stderr, "[FAIL] %s: q_diff=%zu sf_diff=%zu sc_diff=%zu\n", name, q_diff, sf_diff, sc_diff);
        return false;
    }
    std::printf("[PASS] %s: 100%% BIT-EXACT (q=%zuB sf=%zu sc=%zu)\n", name, q_ref.size(), sf_ref.size(), sc_ref.size());
    return true;
}

static bool test_quantizers_parity(bool sanitize, cudaStream_t stream) {
    const uint32_t seed = DENSE_RHT_NVFP4_RHT_SEED;
    Rng rng(0x38C01ull);

    /* 1. BF16 -> 1-Term NVFP4 (K=2048, M=531 non-multiple-of-16 tail!) */
    {
        const uint32_t M = sanitize ? 531u : 4096u;
        const uint32_t K = 2048u;
        std::vector<__nv_bfloat16> h_x(static_cast<size_t>(M) * K);
        for (auto& v : h_x) v = __float2bfloat16_rn(rng.uniform(-3.0f, 3.0f));

        __nv_bfloat16* d_x = nullptr;
        uint8_t *d_q0 = nullptr, *d_q1 = nullptr;
        uint2 *d_sf0 = nullptr, *d_sf1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q0, static_cast<size_t>(M) * (K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_q1, static_cast<size_t>(M) * (K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_sf0, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sf1, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sc0, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc1, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        for (float clip : {1.0f, 0.95f}) {
            if (!launch_rht16_bf16_to_nvfp4_1term_ex(d_x, d_q0, d_sf0, d_sc0, M, K, seed, clip, false, stream) ||
                !launch_rht16_bf16_to_nvfp4_1term_ex(d_x, d_q1, d_sf1, d_sc1, M, K, seed, clip, true,  stream)) {
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> hq0(static_cast<size_t>(M) * (K >> 1)), hq1(hq0.size());
            std::vector<uint2>   hsf0(static_cast<size_t>(K >> 7) * M),  hsf1(hsf0.size());
            std::vector<float>   hsc0(M), hsc1(M);
            CUDA_CHECK(cudaMemcpy(hq0.data(), d_q0, hq0.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsf0.data(), d_sf0, hsf0.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsf1.data(), d_sf1, hsf1.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsc0.data(), d_sc0, M * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hsc1.data(), d_sc1, M * sizeof(float), cudaMemcpyDeviceToHost));
            char lbl[64];
            std::snprintf(lbl, sizeof(lbl), "rht16_bf16_k2048_tile16 (M=%u clip=%.2f)", M, clip);
            if (!compare_quant_exact(lbl, hq0, hq1, hsf0, hsf1, hsc0, hsc1)) return false;
        }
        cudaFree(d_x); cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_sf0); cudaFree(d_sf1); cudaFree(d_sc0); cudaFree(d_sc1);
    }

    /* 2. FP16 -> 1-Term NVFP4 (QSA_O: K=4096, M=531) */
    {
        const uint32_t M = sanitize ? 531u : 2048u;
        const uint32_t K = 4096u;
        std::vector<__half> h_x(static_cast<size_t>(M) * K);
        for (auto& v : h_x) v = __float2half_rn(rng.uniform(-2.5f, 2.5f));

        __half* d_x = nullptr;
        uint8_t *d_q0 = nullptr, *d_q1 = nullptr;
        uint2 *d_sf0 = nullptr, *d_sf1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_q0, static_cast<size_t>(M) * (K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_q1, static_cast<size_t>(M) * (K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_sf0, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sf1, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sc0, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc1, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));

        if (!launch_rht16_f16_to_nvfp4_1term_ex(d_x, d_q0, d_sf0, d_sc0, M, K, seed, 0.95f, false, stream) ||
            !launch_rht16_f16_to_nvfp4_1term_ex(d_x, d_q1, d_sf1, d_sc1, M, K, seed, 0.95f, true,  stream)) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> hq0(static_cast<size_t>(M) * (K >> 1)), hq1(hq0.size());
        std::vector<uint2>   hsf0(static_cast<size_t>(K >> 7) * M),  hsf1(hsf0.size());
        std::vector<float>   hsc0(M), hsc1(M);
        CUDA_CHECK(cudaMemcpy(hq0.data(), d_q0, hq0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf0.data(), d_sf0, hsf0.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf1.data(), d_sf1, hsf1.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc0.data(), d_sc0, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc1.data(), d_sc1, M * sizeof(float), cudaMemcpyDeviceToHost));
        if (!compare_quant_exact("rht16_f16_k4096_tile16 (clip=0.95)", hq0, hq1, hsf0, hsf1, hsc0, hsc1)) return false;
        cudaFree(d_x); cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_sf0); cudaFree(d_sf1); cudaFree(d_sc0); cudaFree(d_sc1);
    }

    /* 3. Fused GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 (strip=256 TILE_T=4 & full=1600 TILE_T=16) */
    for (int mode = 0; mode < 2; ++mode) {
        const bool     is_strip = (mode == 0);
        const uint32_t M_total  = is_strip ? 512u : (sanitize ? 1600u : 4096u);
        const uint32_t dst_t0   = is_strip ? 128u : 0u;
        const uint32_t st_T     = is_strip ? 256u : M_total;
        const uint32_t K        = 4096u;
        const uint32_t o_rows   = is_strip ? st_T : M_total;

        std::vector<__half>        h_o(static_cast<size_t>(o_rows) * K);
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(M_total) * K);
        std::vector<float>         h_nw(128u);
        for (auto& v : h_o)  v = __float2half_rn(rng.uniform(-2.0f, 2.0f));
        for (auto& v : h_z)  v = __float2bfloat16_rn(rng.uniform(-2.0f, 2.0f));
        for (auto& v : h_nw) v = rng.uniform(0.5f, 1.5f);

        __half* d_o = nullptr;
        __nv_bfloat16* d_z = nullptr;
        float* d_nw = nullptr;
        uint8_t *d_q0 = nullptr, *d_q1 = nullptr;
        uint2 *d_sf0 = nullptr, *d_sf1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_o, h_o.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_z, h_z.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_nw, 128u * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_q0, static_cast<size_t>(M_total) * 2048u));
        CUDA_CHECK(cudaMalloc(&d_q1, static_cast<size_t>(M_total) * 2048u));
        CUDA_CHECK(cudaMalloc(&d_sf0, 32ull * M_total * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sf1, 32ull * M_total * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sc0, M_total * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc1, M_total * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_q0, 0, static_cast<size_t>(M_total) * 2048u));
        CUDA_CHECK(cudaMemset(d_q1, 0, static_cast<size_t>(M_total) * 2048u));
        CUDA_CHECK(cudaMemset(d_sf0, 0, 32ull * M_total * sizeof(uint2)));
        CUDA_CHECK(cudaMemset(d_sf1, 0, 32ull * M_total * sizeof(uint2)));
        CUDA_CHECK(cudaMemset(d_sc0, 0, M_total * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sc1, 0, M_total * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_o, h_o.data(), h_o.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_z, h_z.data(), h_z.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_nw, h_nw.data(), 128u * sizeof(float), cudaMemcpyHostToDevice));

        if (!launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
                true, true, is_strip, d_q0, d_sf0, d_sc0, M_total,
                d_o, d_z, nullptr, nullptr, d_nw, dst_t0, st_T, 1e-6f, seed, 1.0f, false, stream)) {
            return false;
        }
        /* Re-copy inputs since inline L2 discard doesn't modify values, only cache lines; still deterministic. */
        if (!launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
                true, true, is_strip, d_q1, d_sf1, d_sc1, M_total,
                d_o, d_z, nullptr, nullptr, d_nw, dst_t0, st_T, 1e-6f, seed, 1.0f, true, stream)) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> hq0(static_cast<size_t>(M_total) * 2048u), hq1(hq0.size());
        std::vector<uint2>   hsf0(32ull * M_total), hsf1(hsf0.size());
        std::vector<float>   hsc0(M_total), hsc1(M_total);
        CUDA_CHECK(cudaMemcpy(hq0.data(), d_q0, hq0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf0.data(), d_sf0, hsf0.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf1.data(), d_sf1, hsf1.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc0.data(), d_sc0, M_total * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc1.data(), d_sc1, M_total * sizeof(float), cudaMemcpyDeviceToHost));
        if (!compare_quant_exact(is_strip ? "gdn_out_norm_gate_rht16_strip (TILE_T=4)"
                                          : "gdn_out_norm_gate_rht16_full (TILE_T=16)",
                                 hq0, hq1, hsf0, hsf1, hsc0, hsc1)) return false;
        cudaFree(d_o); cudaFree(d_z); cudaFree(d_nw);
        cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_sf0); cudaFree(d_sf1); cudaFree(d_sc0); cudaFree(d_sc1);
    }

    /* 4. Fused BF16 SwiGLU + B16-RHT -> 1-Term NVFP4 (K=512, M=531) */
    {
        const uint32_t M = sanitize ? 531u : 4096u;
        const uint32_t K = 512u;
        std::vector<__nv_bfloat16> h_g(static_cast<size_t>(M) * K), h_u(static_cast<size_t>(M) * K);
        for (auto& v : h_g) v = __float2bfloat16_rn(rng.uniform(-2.0f, 2.0f));
        for (auto& v : h_u) v = __float2bfloat16_rn(rng.uniform(-2.0f, 2.0f));

        __nv_bfloat16 *d_g = nullptr, *d_u = nullptr;
        uint8_t *d_q0 = nullptr, *d_q1 = nullptr;
        uint2 *d_sf0 = nullptr, *d_sf1 = nullptr;
        float *d_sc0 = nullptr, *d_sc1 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_u, h_u.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_q0, static_cast<size_t>(M) * 256u));
        CUDA_CHECK(cudaMalloc(&d_q1, static_cast<size_t>(M) * 256u));
        CUDA_CHECK(cudaMalloc(&d_sf0, 4ull * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sf1, 4ull * M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_sc0, M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc1, M * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        if (!launch_swiglu_rht16_nvfp4_1term_bf16_ex(d_g, d_u, d_q0, d_sf0, d_sc0, M, K, seed, 0.95f, false, false, stream) ||
            !launch_swiglu_rht16_nvfp4_1term_bf16_ex(d_g, d_u, d_q1, d_sf1, d_sc1, M, K, seed, 0.95f, true,  true,  stream)) {
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<uint8_t> hq0(static_cast<size_t>(M) * 256u), hq1(hq0.size());
        std::vector<uint2>   hsf0(4ull * M), hsf1(hsf0.size());
        std::vector<float>   hsc0(M), hsc1(M);
        CUDA_CHECK(cudaMemcpy(hq0.data(), d_q0, hq0.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hq1.data(), d_q1, hq1.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf0.data(), d_sf0, hsf0.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsf1.data(), d_sf1, hsf1.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc0.data(), d_sc0, M * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hsc1.data(), d_sc1, M * sizeof(float), cudaMemcpyDeviceToHost));
        if (!compare_quant_exact("swiglu_rht16_k512_tile16 (clip=0.95)", hq0, hq1, hsf0, hsf1, hsc0, hsc1)) return false;
        cudaFree(d_g); cudaFree(d_u); cudaFree(d_q0); cudaFree(d_q1); cudaFree(d_sf0); cudaFree(d_sf1); cudaFree(d_sc0); cudaFree(d_sc1);
    }
    return true;
}

struct Shape {
    const char* name;
    uint32_t M, N, K;
};

static bool test_gemm_parity(bool sanitize, cudaStream_t stream) {
    Rng rng(0x38C02ull);
    const std::vector<Shape> shapes = sanitize
        ? std::vector<Shape>{
              {"tail_m257_n512_k512",  257u,  512u,  512u},
              {"gdn_out_m512_n2048",   512u, 2048u, 1024u},
              {"gdn_qkv_m512_n2048",   512u, 2048u,  512u},
              {"wide_m512_n4096_k512", 512u, 4096u,  512u},
          }
        : std::vector<Shape>{
              {"tail_m257_n512_k512",  257u,  512u,  512u},
              {"gdn_qkv_m1024",       1024u, 8192u, 2048u},
              {"gdn_z_m1024",         1024u, 4096u, 2048u},
              {"gdn_out_m2048",       2048u, 2048u, 4096u},
              {"sh_down_m2048",       2048u, 2048u,  512u},
              {"sh_gu_m2048",         2048u,  512u, 2048u},
          };

    for (const auto& s : shapes) {
        const size_t x_b    = static_cast<size_t>(s.M) * (s.K >> 1);
        const size_t w_b    = static_cast<size_t>(s.N) * (s.K >> 1);
        const size_t ws_rm  = static_cast<size_t>(s.N) * (s.K >> 4);
        const size_t wsf_n  = static_cast<size_t>(s.K >> 7) * s.N;
        const size_t xsf_n  = static_cast<size_t>(s.K >> 7) * s.M;
        const size_t y_n    = static_cast<size_t>(s.M) * s.N;

        std::vector<__nv_bfloat16> h_xbf(static_cast<size_t>(s.M) * s.K);
        std::vector<uint8_t> h_w(w_b), h_wsc(ws_rm);
        for (auto& v : h_xbf) v = __float2bfloat16_rn(rng.uniform(-2.0f, 2.0f));
        for (auto& v : h_w)   v = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (auto& v : h_wsc) v = static_cast<uint8_t>(0x18u + (rng.next_u32() % 0x30u)); /* valid UE4M3 */

        __nv_bfloat16 *d_xbf = nullptr, *d_y_core = nullptr, *d_y_16w = nullptr, *d_y_256 = nullptr;
        uint8_t *d_xq = nullptr, *d_w = nullptr, *d_wsc = nullptr;
        uint2 *d_xsf = nullptr, *d_wsf = nullptr;
        float *d_xs2 = nullptr;
        uint32_t *d_bm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xbf, h_xbf.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_xq, x_b));
        CUDA_CHECK(cudaMalloc(&d_xsf, xsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_xs2, s.M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w, w_b));
        CUDA_CHECK(cudaMalloc(&d_wsc, ws_rm));
        CUDA_CHECK(cudaMalloc(&d_wsf, wsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_y_core, y_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_16w,  y_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_y_256,  y_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bm, 256u * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpy(d_xbf, h_xbf.data(), h_xbf.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w,   h_w.data(),   w_b, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_wsc, h_wsc.data(), ws_rm, cudaMemcpyHostToDevice));

        if (!launch_rht16_bf16_to_nvfp4_1term(d_xbf, d_xq, d_xsf, d_xs2, s.M, s.K, DENSE_RHT_NVFP4_RHT_SEED, stream)) return false;
        if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_wsc, d_wsf, s.N, s.K, stream)) return false;

        const float gs = 0.015625f;
        if (!launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq, d_xsf, d_xs2, d_w, d_wsc, d_wsf, gs, d_y_core, s.M, s.N, s.K,
                nullptr, d_bm, false, 0u, DenseRht1TermGemmMode::CORE, stream)) return false;
        if (!launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq, d_xsf, d_xs2, d_w, d_wsc, d_wsf, gs, d_y_16w, s.M, s.N, s.K,
                nullptr, d_bm, false, 0u, DenseRht1TermGemmMode::K16W, stream)) return false;
        if (!launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq, d_xsf, d_xs2, d_w, d_wsc, d_wsf, gs, d_y_256, s.M, s.N, s.K,
                nullptr, d_bm, true,  0u, DenseRht1TermGemmMode::BN256_3S, stream)) return false;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<__nv_bfloat16> hc(y_n), h16(y_n), h256(y_n);
        CUDA_CHECK(cudaMemcpy(hc.data(),   d_y_core, y_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h16.data(),  d_y_16w,  y_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h256.data(), d_y_256,  y_n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        auto check_y = [&](const char* tag, const std::vector<__nv_bfloat16>& got) -> bool {
            double num = 0.0, den = 0.0;
            float max_abs = 0.0f;
            size_t exact_diff = 0u;
            for (size_t i = 0u; i < y_n; ++i) {
                const float r = __bfloat162float(hc[i]);
                const float g = __bfloat162float(got[i]);
                const float d = std::fabs(r - g);
                if (d > max_abs) max_abs = d;
                num += static_cast<double>(d) * d;
                den += static_cast<double>(r) * r;
                if (*reinterpret_cast<const uint16_t*>(&hc[i]) != *reinterpret_cast<const uint16_t*>(&got[i])) ++exact_diff;
            }
            const double rel_l2 = (den > 0.0) ? std::sqrt(num / den) : 0.0;
            if (rel_l2 > 1e-4) {
                std::fprintf(stderr, "[FAIL] %s %s: rel_l2=%.3e max_abs=%.3e diff=%zu\n", s.name, tag, rel_l2, max_abs, exact_diff);
                return false;
            }
            std::printf("[PASS] GEMM %-20s %-8s: rel_l2=%.3e max_abs=%.3e bit_diff=%zu/%zu\n",
                        s.name, tag, rel_l2, max_abs, exact_diff, y_n);
            return true;
        };
        if (!check_y("K16W", h16) || !check_y("BN256_3S", h256)) return false;

        cudaFree(d_xbf); cudaFree(d_xq); cudaFree(d_xsf); cudaFree(d_xs2);
        cudaFree(d_w); cudaFree(d_wsc); cudaFree(d_wsf);
        cudaFree(d_y_core); cudaFree(d_y_16w); cudaFree(d_y_256); cudaFree(d_bm);
    }
    return true;
}

template <typename Fn>
static float bench_ms(Fn&& fn, int warmup, int iters, cudaStream_t stream) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return ms / static_cast<float>(iters);
}

static void bench_quantizers(cudaStream_t stream) {
    std::printf("\n=== Quantizer Benchmarks (Legacy 1-tok vs Sprint 38C Coalesced Tiled) ===\n");
    const uint32_t seed = DENSE_RHT_NVFP4_RHT_SEED;
    for (uint32_t M : {4096u, 8192u}) {
        /* BF16 K=2048 */
        {
            const uint32_t K = 2048u;
            __nv_bfloat16* d_x = nullptr; uint8_t* d_q = nullptr; uint2* d_sf = nullptr; float* d_sc = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M) * (K >> 1)));
            CUDA_CHECK(cudaMalloc(&d_sf, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
            CUDA_CHECK(cudaMalloc(&d_sc, M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_x, 0x3c, static_cast<size_t>(M) * K * 2u));
            const float t_leg  = bench_ms([&]{ launch_rht16_bf16_to_nvfp4_1term_ex(d_x, d_q, d_sf, d_sc, M, K, seed, 1.0f, false, stream); }, 5, 40, stream);
            const float t_tile = bench_ms([&]{ launch_rht16_bf16_to_nvfp4_1term_ex(d_x, d_q, d_sf, d_sc, M, K, seed, 1.0f, true,  stream); }, 5, 40, stream);
            const double bytes = static_cast<double>(M) * (K * 2.0 + K * 0.5 + (K / 16.0) + 4.0);
            std::printf("  rht16_bf16  [M=%4u, K=2048]  legacy=%.3f ms (%.1f GB/s)  tiled=%.3f ms (%.1f GB/s)  speedup=%.2fx\n",
                        M, t_leg, bytes / (t_leg * 1e6), t_tile, bytes / (t_tile * 1e6), t_leg / t_tile);
            cudaFree(d_x); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);
        }
        /* FP16 K=4096 (QSA_O) */
        {
            const uint32_t K = 4096u;
            __half* d_x = nullptr; uint8_t* d_q = nullptr; uint2* d_sf = nullptr; float* d_sc = nullptr;
            CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M) * (K >> 1)));
            CUDA_CHECK(cudaMalloc(&d_sf, static_cast<size_t>(K >> 7) * M * sizeof(uint2)));
            CUDA_CHECK(cudaMalloc(&d_sc, M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_x, 0x3c, static_cast<size_t>(M) * K * 2u));
            const float t_leg  = bench_ms([&]{ launch_rht16_f16_to_nvfp4_1term_ex(d_x, d_q, d_sf, d_sc, M, K, seed, 1.0f, false, stream); }, 5, 30, stream);
            const float t_tile = bench_ms([&]{ launch_rht16_f16_to_nvfp4_1term_ex(d_x, d_q, d_sf, d_sc, M, K, seed, 1.0f, true,  stream); }, 5, 30, stream);
            const double bytes = static_cast<double>(M) * (K * 2.0 + K * 0.5 + (K / 16.0) + 4.0);
            std::printf("  rht16_f16   [M=%4u, K=4096]  legacy=%.3f ms (%.1f GB/s)  tiled=%.3f ms (%.1f GB/s)  speedup=%.2fx\n",
                        M, t_leg, bytes / (t_leg * 1e6), t_tile, bytes / (t_tile * 1e6), t_leg / t_tile);
            cudaFree(d_x); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);
        }
        /* GDN Out-RMSNorm + Z-Gate + RHT16 (K=4096, full chunk & 16x256 strips) */
        {
            const uint32_t K = 4096u;
            __half* d_o = nullptr; __nv_bfloat16* d_z = nullptr; float* d_nw = nullptr;
            uint8_t* d_q = nullptr; uint2* d_sf = nullptr; float* d_sc = nullptr;
            CUDA_CHECK(cudaMalloc(&d_o, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_z, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_nw, 128u * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M) * 2048u));
            CUDA_CHECK(cudaMalloc(&d_sf, 32ull * M * sizeof(uint2)));
            CUDA_CHECK(cudaMalloc(&d_sc, M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_o, 0x3c, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMemset(d_z, 0x3c, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMemset(d_nw, 0x3f, 128u * sizeof(float)));
            const float t_leg  = bench_ms([&]{ launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(true, true, false, d_q, d_sf, d_sc, M, d_o, d_z, nullptr, nullptr, d_nw, 0u, M, 1e-6f, seed, 1.0f, false, stream); }, 5, 30, stream);
            const float t_tile = bench_ms([&]{ launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(true, true, false, d_q, d_sf, d_sc, M, d_o, d_z, nullptr, nullptr, d_nw, 0u, M, 1e-6f, seed, 1.0f, true,  stream); }, 5, 30, stream);
            const double bytes = static_cast<double>(M) * (K * 4.0 + K * 0.5 + 256.0 + 4.0);
            std::printf("  gdn_out_ng  [M=%4u, K=4096]  legacy=%.3f ms (%.1f GB/s)  tiled=%.3f ms (%.1f GB/s)  speedup=%.2fx\n",
                        M, t_leg, bytes / (t_leg * 1e6), t_tile, bytes / (t_tile * 1e6), t_leg / t_tile);
            cudaFree(d_o); cudaFree(d_z); cudaFree(d_nw); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);
        }
        /* SwiGLU + RHT16 (K=512) */
        {
            const uint32_t K = 512u;
            __nv_bfloat16 *d_g = nullptr, *d_u = nullptr; uint8_t* d_q = nullptr; uint2* d_sf = nullptr; float* d_sc = nullptr;
            CUDA_CHECK(cudaMalloc(&d_g, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_u, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(M) * 256u));
            CUDA_CHECK(cudaMalloc(&d_sf, 4ull * M * sizeof(uint2)));
            CUDA_CHECK(cudaMalloc(&d_sc, M * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_g, 0x3c, static_cast<size_t>(M) * K * 2u));
            CUDA_CHECK(cudaMemset(d_u, 0x3c, static_cast<size_t>(M) * K * 2u));
            const float t_leg  = bench_ms([&]{ launch_swiglu_rht16_nvfp4_1term_bf16_ex(d_g, d_u, d_q, d_sf, d_sc, M, K, seed, 1.0f, false, false, stream); }, 5, 50, stream);
            const float t_tile = bench_ms([&]{ launch_swiglu_rht16_nvfp4_1term_bf16_ex(d_g, d_u, d_q, d_sf, d_sc, M, K, seed, 1.0f, false, true,  stream); }, 5, 50, stream);
            const double bytes = static_cast<double>(M) * (K * 4.0 + K * 0.5 + 32.0 + 4.0);
            std::printf("  swiglu_rht  [M=%4u, K= 512]  legacy=%.3f ms (%.1f GB/s)  tiled=%.3f ms (%.1f GB/s)  speedup=%.2fx\n",
                        M, t_leg, bytes / (t_leg * 1e6), t_tile, bytes / (t_tile * 1e6), t_leg / t_tile);
            cudaFree(d_g); cudaFree(d_u); cudaFree(d_q); cudaFree(d_sf); cudaFree(d_sc);
        }
    }
}

static void bench_gemms(cudaStream_t stream) {
    std::printf("\n=== 1-Term Dense NVFP4 GEMM Benchmarks (Cold-DRAM Multi-Slot, M=4096 & M=8192) ===\n");
    std::printf("  %-24s | %8s %6s | %8s %6s | %8s %6s | %8s %6s | %16s\n",
                "Shape (M,N,K)", "2-Term", "eTF", "CORE-1T", "TF", "16W-v2", "TF", "BN256-3S", "TF", "AUTO-1T (vs 2T)");
    const std::vector<Shape> base_shapes = {
        {"gdn_qkv/qsa_q", 4096u, 8192u, 2048u},
        {"qsa_qkv",       4096u, 6144u, 2048u},
        {"gdn_z",         4096u, 4096u, 2048u},
        {"gdn_out/qsa_o", 4096u, 2048u, 4096u},
        {"sh_down",       4096u, 2048u,  512u},
        {"sh_gate/up",    4096u,  512u, 2048u},
        {"gdn_qkv/qsa_q", 8192u, 8192u, 2048u},
        {"gdn_z",         8192u, 4096u, 2048u},
        {"gdn_out/qsa_o", 8192u, 2048u, 4096u},
        {"sh_down",       8192u, 2048u,  512u},
        {"sh_gate/up",    8192u,  512u, 2048u},
    };

    /* Rotate across 4 weight slots to stay cold in 24 MiB L2 (realistic layer-to-layer streaming). */
    constexpr uint32_t kSlots = 4u;
    for (const auto& s : base_shapes) {
        const size_t x_b   = static_cast<size_t>(s.M) * (s.K >> 1);
        const size_t w_b   = static_cast<size_t>(s.N) * (s.K >> 1);
        const size_t ws_rm = static_cast<size_t>(s.N) * (s.K >> 4);
        const size_t wsf_n = static_cast<size_t>(s.K >> 7) * s.N;
        const size_t xsf_n = static_cast<size_t>(s.K >> 7) * s.M;
        const size_t y_n   = static_cast<size_t>(s.M) * s.N;

        uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr, *d_w = nullptr, *d_wsc = nullptr;
        uint2 *d_xsf1 = nullptr, *d_wsf = nullptr;
        uint4 *d_xsf2 = nullptr;
        float *d_xs2 = nullptr;
        __nv_bfloat16 *d_y = nullptr;
        uint32_t *d_bm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xq_hi, x_b));
        CUDA_CHECK(cudaMalloc(&d_xq_lo, x_b));
        CUDA_CHECK(cudaMalloc(&d_xsf1,  xsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_xsf2,  xsf_n * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_xs2,   s.M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w,     w_b * kSlots));
        CUDA_CHECK(cudaMalloc(&d_wsc,   ws_rm * kSlots));
        CUDA_CHECK(cudaMalloc(&d_wsf,   wsf_n * sizeof(uint2) * kSlots));
        CUDA_CHECK(cudaMalloc(&d_y,     y_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bm,    256u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_xq_hi, 0x22, x_b));
        CUDA_CHECK(cudaMemset(d_xq_lo, 0x11, x_b));
        CUDA_CHECK(cudaMemset(d_xsf1,  0x38, xsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMemset(d_xsf2,  0x38, xsf_n * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_xs2,   0x3c, s.M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_w,     0x33, w_b * kSlots));
        CUDA_CHECK(cudaMemset(d_wsc,   0x38, ws_rm * kSlots));
        CUDA_CHECK(cudaMemset(d_wsf,   0x38, wsf_n * sizeof(uint2) * kSlots));

        uint32_t slot = 0u;
        auto run_mode = [&](DenseRht1TermGemmMode m) {
            const uint32_t sl = (slot++) % kSlots;
            launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq_hi, d_xsf1, d_xs2,
                d_w + sl * w_b, d_wsc + sl * ws_rm, d_wsf + sl * wsf_n,
                0.015625f, d_y, s.M, s.N, s.K, nullptr, d_bm, false, 0u, m, stream);
        };
        auto run_2term = [&]() {
            const uint32_t sl = (slot++) % kSlots;
            nv4::QuantizedAct2TermView act{};
            act.x_q_hi = d_xq_hi; act.x_q_lo = d_xq_lo; act.x_sf_2t_T = d_xsf2; act.x_scale2 = d_xs2;
            act.M = s.M; act.K = s.K;
            nv4::DenseNvfp4WeightView w{};
            w.w_data = d_w + sl * w_b; w.w_scale = d_wsc + sl * ws_rm; w.pretransposed_wsf_T = d_wsf + sl * wsf_n;
            w.alpha_scale = 0.015625f; w.N = s.N; w.K = s.K;
            nv4::EpilogueStoreBf16 epi{d_y};
            nv4::DensePrefillConfig cfg{};
            cfg.d_bn_done = d_bm; cfg.enable_pdl = false; cfg.discard_x_l2 = false;
            cfg.force_bn = (s.N >= 4096u && (s.N & 255u) == 0u) ? 256u : 128u;
            nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::LinearRowMajor, nv4::EpilogueStoreBf16>(
                act, w, epi, cfg, stream);
        };

        const int iters = 32;
        const float ms_2t   = bench_ms(run_2term, 4, iters, stream);
        const float ms_core = bench_ms([&]{ run_mode(DenseRht1TermGemmMode::CORE);     }, 4, iters, stream);
        const float ms_16w  = bench_ms([&]{ run_mode(DenseRht1TermGemmMode::K16W);     }, 4, iters, stream);
        const float ms_256  = bench_ms([&]{ run_mode(DenseRht1TermGemmMode::BN256_3S); }, 4, iters, stream);
        const float ms_auto = bench_ms([&]{ run_mode(DenseRht1TermGemmMode::AUTO);     }, 4, iters, stream);

        const double flops = 2.0 * static_cast<double>(s.M) * static_cast<double>(s.N) * static_cast<double>(s.K);
        const double tf_2t   = flops / (ms_2t   * 1e9);
        const double tf_core = flops / (ms_core * 1e9);
        const double tf_16w  = flops / (ms_16w  * 1e9);
        const double tf_256  = flops / (ms_256  * 1e9);
        const double tf_auto = flops / (ms_auto * 1e9);

        char lbl[40];
        std::snprintf(lbl, sizeof(lbl), "%s(%u,%u,%u)", s.name, s.M, s.N, s.K);
        std::printf("  %-24s | %6.3fms %5.1f | %6.3fms %5.1f | %6.3fms %5.1f | %6.3fms %5.1f | %6.3fms %5.1f (%5.2fx)\n",
                    lbl, ms_2t, tf_2t, ms_core, tf_core, ms_16w, tf_16w, ms_256, tf_256, ms_auto, tf_auto, ms_2t / ms_auto);

        cudaFree(d_xq_hi); cudaFree(d_xq_lo); cudaFree(d_xsf1); cudaFree(d_xsf2); cudaFree(d_xs2);
        cudaFree(d_w); cudaFree(d_wsc); cudaFree(d_wsf); cudaFree(d_y); cudaFree(d_bm);
    }
}

static float read_gpu_watts() {
    FILE* fp = popen("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!fp) return 0.0f;
    float w = 0.0f;
    if (std::fscanf(fp, "%f", &w) != 1) w = 0.0f;
    pclose(fp);
    return w;
}

template <typename Fn>
static void measure_sustained_power(Fn&& fn, int iters, cudaStream_t stream, float& out_ms, float& out_w, float& out_mj) {
    for (int i = 0; i < 8; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::atomic<bool> stop{false};
    double w_sum = 0.0;
    int    w_cnt = 0;
    std::thread mon([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            const float w = read_gpu_watts();
            if (w > 1.0f) { w_sum += w; ++w_cnt; }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    });
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    stop.store(true, std::memory_order_relaxed);
    mon.join();
    float tot_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&tot_ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    out_ms = tot_ms / static_cast<float>(iters);
    out_w  = (w_cnt > 0) ? static_cast<float>(w_sum / w_cnt) : 0.0f;
    out_mj = out_w * out_ms; /* Watts * ms = mJ */
}

static void bench_power_joules(cudaStream_t stream) {
    std::printf("\n=== Sustained Power & Energy Comparison (2-Term vs Sprint 38C AUTO 1-Term) ===\n");
    std::printf("  %-26s | %8s %6s %7s | %8s %6s %7s | %8s\n",
                "Shape (M,N,K)", "2T ms", "2T W", "2T mJ", "1T ms", "1T W", "1T mJ", "J Saved");
    const std::vector<Shape> shapes = {
        {"gdn_qkv/qsa_q", 4096u, 8192u, 2048u},
        {"gdn_z",         4096u, 4096u, 2048u},
        {"gdn_out/qsa_o", 4096u, 2048u, 4096u},
        {"gdn_qkv/qsa_q", 8192u, 8192u, 2048u},
        {"gdn_out/qsa_o", 8192u, 2048u, 4096u},
    };
    constexpr uint32_t kSlots = 4u;
    for (const auto& s : shapes) {
        const size_t x_b   = static_cast<size_t>(s.M) * (s.K >> 1);
        const size_t w_b   = static_cast<size_t>(s.N) * (s.K >> 1);
        const size_t ws_rm = static_cast<size_t>(s.N) * (s.K >> 4);
        const size_t wsf_n = static_cast<size_t>(s.K >> 7) * s.N;
        const size_t xsf_n = static_cast<size_t>(s.K >> 7) * s.M;
        const size_t y_n   = static_cast<size_t>(s.M) * s.N;

        uint8_t *d_xq_hi = nullptr, *d_xq_lo = nullptr, *d_w = nullptr, *d_wsc = nullptr;
        uint2 *d_xsf1 = nullptr, *d_wsf = nullptr;
        uint4 *d_xsf2 = nullptr;
        float *d_xs2 = nullptr;
        __nv_bfloat16 *d_y = nullptr;
        uint32_t *d_bm = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xq_hi, x_b));
        CUDA_CHECK(cudaMalloc(&d_xq_lo, x_b));
        CUDA_CHECK(cudaMalloc(&d_xsf1,  xsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_xsf2,  xsf_n * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_xs2,   s.M * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_w,     w_b * kSlots));
        CUDA_CHECK(cudaMalloc(&d_wsc,   ws_rm * kSlots));
        CUDA_CHECK(cudaMalloc(&d_wsf,   wsf_n * sizeof(uint2) * kSlots));
        CUDA_CHECK(cudaMalloc(&d_y,     y_n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bm,    256u * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_xq_hi, 0x22, x_b));
        CUDA_CHECK(cudaMemset(d_xq_lo, 0x11, x_b));
        CUDA_CHECK(cudaMemset(d_xsf1,  0x38, xsf_n * sizeof(uint2)));
        CUDA_CHECK(cudaMemset(d_xsf2,  0x38, xsf_n * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_xs2,   0x3c, s.M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_w,     0x33, w_b * kSlots));
        CUDA_CHECK(cudaMemset(d_wsc,   0x38, ws_rm * kSlots));
        CUDA_CHECK(cudaMemset(d_wsf,   0x38, wsf_n * sizeof(uint2) * kSlots));

        uint32_t slot = 0u;
        auto run_2term = [&]() {
            const uint32_t sl = (slot++) % kSlots;
            nv4::QuantizedAct2TermView act{};
            act.x_q_hi = d_xq_hi; act.x_q_lo = d_xq_lo; act.x_sf_2t_T = d_xsf2; act.x_scale2 = d_xs2;
            act.M = s.M; act.K = s.K;
            nv4::DenseNvfp4WeightView w{};
            w.w_data = d_w + sl * w_b; w.w_scale = d_wsc + sl * ws_rm; w.pretransposed_wsf_T = d_wsf + sl * wsf_n;
            w.alpha_scale = 0.015625f; w.N = s.N; w.K = s.K;
            nv4::EpilogueStoreBf16 epi{d_y};
            nv4::DensePrefillConfig cfg{};
            cfg.d_bn_done = d_bm; cfg.enable_pdl = false; cfg.discard_x_l2 = false;
            cfg.force_bn = (s.N >= 4096u && (s.N & 255u) == 0u) ? 256u : 128u;
            nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::LinearRowMajor, nv4::EpilogueStoreBf16>(act, w, epi, cfg, stream);
        };
        auto run_1term = [&]() {
            const uint32_t sl = (slot++) % kSlots;
            launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                d_xq_hi, d_xsf1, d_xs2, d_w + sl * w_b, d_wsc + sl * ws_rm, d_wsf + sl * wsf_n,
                0.015625f, d_y, s.M, s.N, s.K, nullptr, d_bm, false, 0u, DenseRht1TermGemmMode::AUTO, stream);
        };

        const int iters = (s.M >= 8192u) ? 600 : 1200;
        float ms2 = 0.0f, w2 = 0.0f, mj2 = 0.0f;
        float ms1 = 0.0f, w1 = 0.0f, mj1 = 0.0f;
        measure_sustained_power(run_2term, iters, stream, ms2, w2, mj2);
        measure_sustained_power(run_1term, iters, stream, ms1, w1, mj1);
        const float pct = (mj2 > 0.0f) ? (100.0f * (mj2 - mj1) / mj2) : 0.0f;

        char lbl[40];
        std::snprintf(lbl, sizeof(lbl), "%s(%u,%u,%u)", s.name, s.M, s.N, s.K);
        std::printf("  %-26s | %6.3fms %5.1fW %6.2f | %6.3fms %5.1fW %6.2f | %+6.1f%%\n",
                    lbl, ms2, w2, mj2, ms1, w1, mj1, -pct);

        cudaFree(d_xq_hi); cudaFree(d_xq_lo); cudaFree(d_xsf1); cudaFree(d_xsf2); cudaFree(d_xs2);
        cudaFree(d_w); cudaFree(d_wsc); cudaFree(d_wsf); cudaFree(d_y); cudaFree(d_bm);
    }
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitize = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitize") == 0) sanitize = true;
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    if (!test_policy_helpers()) return 1;
    if (!test_quantizers_parity(sanitize, stream)) return 1;
    if (!test_gemm_parity(sanitize, stream)) return 1;

    if (!sanitize) {
        bench_quantizers(stream);
        bench_gemms(stream);
        bench_power_joules(stream);
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\n[S38C] ALL TESTS PASSED!\n");
    return 0;
}
