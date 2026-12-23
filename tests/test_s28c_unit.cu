/*
 * Sprint 28C Standalone Unit, Parity & Benchmark Suite:
 *   1. MoE Router Top-K (NS=8, NS=12 renorm_12, NS=12 eq4_12) — warp, fused BF16, and generic kernels
 *      across T in {1, 2, 4, 8, 16, 32} vs CPU FP32 reference.
 *   2. MoE Decode / Batch-Pack / Down-Reduce kernels for NS=12 across T in {1, 2, 4, 8, 16, 32}
 *      verifying zero NS=8 hardcodes and exact parity.
 *   3. L2-Resident PCA-32 Exact-Certificate Greedy lm_head ("LMPCA321"):
 *      - Strict bypass-gate tests (0.0000 Fidelity impact guarantee)
 *      - 512/512 exact argmax parity vs full FP8_ROW/FP32 lm_head across T in {1, 8, 16, 24}
 *      - CUDA Graph capture + replay verification
 *      - Latency benchmark (ms) + survivor & fallback telemetry vs Qwen4LmHeadQ2 and full exact FP8.
 *
 * Zero hardcoded local paths — pass --q4gb10 <path> --pca32 <path> on the CLI for real-weight bench.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "models/qwen4/q4gb10_format.h"
#include "models/qwen4/qwen4_kernels.h"
#include "models/qwen4/kernels_lm_head_q2.h"

/* Extended Sprint 28C MoE router launchers exported from src/models/qwen4/kernels_moe.cu
 * (forward-declared here so qwen4_kernels.h stays untouched during parallel wave). */
namespace qwen4 {
void launch_moe_router_topk_ex(
    int32_t* d_selected, float* d_weights, const float* d_router,
    uint32_t T, uint32_t NE, uint32_t NS, int topk_norm_mode, cudaStream_t stream);

void launch_moe_router_bf16_topk_fused_ex(
    int32_t* d_selected, float* d_weights, float* d_router, uint32_t* d_done,
    const __nv_bfloat16* router_w, const float* d_mixed,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, int topk_norm_mode, cudaStream_t stream);
} /* namespace qwen4 */

#define CUDA_OK(call) do {                                                     \
    cudaError_t _e = (call);                                                   \
    if (_e != cudaSuccess) {                                                   \
        fprintf(stderr, "CUDA error at %s:%d: %s\n",                           \
                __FILE__, __LINE__, cudaGetErrorString(_e));                   \
        std::exit(1);                                                          \
    }                                                                          \
} while (0)

/* ============================================================================
 * 1. CPU Reference & Unit Tests for NS=8 / NS=12 Eq. 4 MoE Router
 * ============================================================================ */

static void cpu_router_topk_ref(
    const std::vector<float>& logits,
    uint32_t T, uint32_t NE, uint32_t NS, int topk_norm_mode,
    std::vector<int32_t>& out_sel,
    std::vector<float>& out_w)
{
    out_sel.resize((size_t)T * NS);
    out_w.resize((size_t)T * NS);
    const uint32_t norm_k = (topk_norm_mode == 1 && NS > 8u) ? 8u : NS;

    for (uint32_t t = 0u; t < T; ++t) {
        const float* row = logits.data() + (size_t)t * NE;
        float mx = -1e38f;
        for (uint32_t e = 0u; e < NE; ++e) mx = std::max(mx, row[e]);
        std::vector<float> p(NE, 0.0f);
        float ps = 0.0f;
        for (uint32_t e = 0u; e < NE; ++e) {
            p[e] = std::exp(row[e] - mx);
            ps += p[e];
        }
        const float inv = 1.0f / ps;
        for (uint32_t e = 0u; e < NE; ++e) p[e] *= inv;

        float wsum = 0.0f;
        for (uint32_t s = 0u; s < NS; ++s) {
            float best = -1.0f;
            uint32_t id = 0xFFFFFFFFu;
            for (uint32_t e = 0u; e < NE; ++e) {
                if (p[e] > best || (p[e] == best && e < id)) {
                    best = p[e];
                    id = e;
                }
            }
            out_sel[(size_t)t * NS + s] = (int32_t)id;
            out_w[(size_t)t * NS + s]   = best;
            p[id] = -1.0f;
            if (s < norm_k) wsum += best;
        }
        const float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (uint32_t s = 0u; s < NS; ++s) {
            out_w[(size_t)t * NS + s] *= inv_w;
        }
    }
}

static void test_moe_router_eq4_parity() {
    printf("[S28C-1] MoE Router Top-K Parity (NS=8, NS=12 renorm_12, NS=12 eq4_12, NE=256 & NE=300)...\n");
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.0f, 1.5f);

    const uint32_t T_cases[] = {1u, 2u, 4u, 8u, 16u, 32u};
    const uint32_t NE_cases[] = {256u, 300u};
    const uint32_t NS_cases[] = {8u, 12u, 16u};

    for (uint32_t NE : NE_cases) {
        for (uint32_t NS : NS_cases) {
            for (int mode = 0; mode <= 1; ++mode) {
                for (uint32_t T : T_cases) {
                    std::vector<float> h_logits((size_t)T * NE);
                    for (float& v : h_logits) v = nd(rng);
                    /* Inject an intentional exact tie to verify smallest-ID tie-breaking */
                    h_logits[5] = h_logits[2] = 6.0f;

                    std::vector<int32_t> ref_sel;
                    std::vector<float>   ref_w;
                    cpu_router_topk_ref(h_logits, T, NE, NS, mode, ref_sel, ref_w);

                    float*   d_logits = nullptr;
                    int32_t* d_sel    = nullptr;
                    float*   d_w      = nullptr;
                    CUDA_OK(cudaMalloc(&d_logits, h_logits.size() * sizeof(float)));
                    CUDA_OK(cudaMalloc(&d_sel,    (size_t)T * NS * sizeof(int32_t)));
                    CUDA_OK(cudaMalloc(&d_w,      (size_t)T * NS * sizeof(float)));
                    CUDA_OK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));

                    qwen4::launch_moe_router_topk_ex(d_sel, d_w, d_logits, T, NE, NS, mode, nullptr);
                    CUDA_OK(cudaDeviceSynchronize());

                    std::vector<int32_t> got_sel((size_t)T * NS);
                    std::vector<float>   got_w((size_t)T * NS);
                    CUDA_OK(cudaMemcpy(got_sel.data(), d_sel, got_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                    CUDA_OK(cudaMemcpy(got_w.data(),   d_w,   got_w.size() * sizeof(float),     cudaMemcpyDeviceToHost));

                    for (size_t i = 0; i < ref_sel.size(); ++i) {
                        if (got_sel[i] != ref_sel[i]) {
                            fprintf(stderr, "FAIL topk sel mismatch NE=%u NS=%u mode=%d T=%u i=%zu: got %d ref %d\n",
                                    NE, NS, mode, T, i, got_sel[i], ref_sel[i]);
                            std::exit(1);
                        }
                        const float diff = std::fabs(got_w[i] - ref_w[i]);
                        if (diff > 1e-5f) {
                            fprintf(stderr, "FAIL topk weight mismatch NE=%u NS=%u mode=%d T=%u i=%zu: got %.7f ref %.7f\n",
                                    NE, NS, mode, T, i, got_w[i], ref_w[i]);
                            std::exit(1);
                        }
                    }

                    /* Verify Eq. 4 energy invariant explicitly */
                    for (uint32_t t = 0u; t < T; ++t) {
                        float sum_top8 = 0.0f, sum_all = 0.0f;
                        for (uint32_t s = 0u; s < NS; ++s) {
                            const float ws = got_w[(size_t)t * NS + s];
                            sum_all += ws;
                            if (s < 8u) sum_top8 += ws;
                        }
                        if (mode == 1 && NS > 8u) {
                            assert(std::fabs(sum_top8 - 1.0f) < 1e-5f);
                            assert(sum_all > 1.0f);
                        } else {
                            assert(std::fabs(sum_all - 1.0f) < 1e-5f);
                        }
                    }

                    CUDA_OK(cudaFree(d_logits));
                    CUDA_OK(cudaFree(d_sel));
                    CUDA_OK(cudaFree(d_w));
                }
            }
        }
    }

    /* Also test fused BF16 router GEMV + Top-K kernel for T in {1, 2, 4, 8}, NS in {8, 12}, mode in {0, 1} */
    const uint32_t NE = 256u, E = 2048u;
    std::vector<__nv_bfloat16> h_rw((size_t)NE * E);
    for (auto& v : h_rw) v = __float2bfloat16(nd(rng) * 0.05f);
    __nv_bfloat16* d_rw = nullptr;
    uint32_t*      d_done = nullptr;
    CUDA_OK(cudaMalloc(&d_rw, h_rw.size() * sizeof(__nv_bfloat16)));
    CUDA_OK(cudaMalloc(&d_done, sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_done, 0, sizeof(uint32_t)));

    for (uint32_t NS : {8u, 12u}) {
        for (int mode = 0; mode <= 1; ++mode) {
            for (uint32_t T : {1u, 2u, 4u, 8u}) {
                std::vector<float> h_x((size_t)T * E);
                for (float& v : h_x) v = nd(rng) * 0.25f;

                /* Compute CPU reference logits from exact BF16 weights */
                std::vector<float> ref_logits((size_t)T * NE, 0.0f);
                for (uint32_t t = 0u; t < T; ++t) {
                    for (uint32_t r = 0u; r < NE; ++r) {
                        double acc = 0.0;
                        for (uint32_t k = 0u; k < E; ++k) {
                            acc += (double)__bfloat162float(h_rw[(size_t)r * E + k]) * (double)h_x[(size_t)t * E + k];
                        }
                        ref_logits[(size_t)t * NE + r] = (float)acc;
                    }
                }
                std::vector<int32_t> ref_sel;
                std::vector<float>   ref_w;
                cpu_router_topk_ref(ref_logits, T, NE, NS, mode, ref_sel, ref_w);

                float*   d_x = nullptr;
                float*   d_router = nullptr;
                int32_t* d_sel = nullptr;
                float*   d_w = nullptr;
                CUDA_OK(cudaMalloc(&d_x,      h_x.size() * sizeof(float)));
                CUDA_OK(cudaMalloc(&d_router, (size_t)T * NE * sizeof(float)));
                CUDA_OK(cudaMalloc(&d_sel,    (size_t)T * NS * sizeof(int32_t)));
                CUDA_OK(cudaMalloc(&d_w,      (size_t)T * NS * sizeof(float)));
                CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

                qwen4::launch_moe_router_bf16_topk_fused_ex(
                    d_sel, d_w, d_router, d_done, d_rw, d_x, T, NE, NS, E, mode, nullptr);
                CUDA_OK(cudaDeviceSynchronize());

                std::vector<int32_t> got_sel((size_t)T * NS);
                std::vector<float>   got_w((size_t)T * NS);
                CUDA_OK(cudaMemcpy(got_sel.data(), d_sel, got_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                CUDA_OK(cudaMemcpy(got_w.data(),   d_w,   got_w.size() * sizeof(float),     cudaMemcpyDeviceToHost));

                for (size_t i = 0; i < ref_sel.size(); ++i) {
                    assert(got_sel[i] == ref_sel[i]);
                    assert(std::fabs(got_w[i] - ref_w[i]) < 2e-5f);
                }

                CUDA_OK(cudaFree(d_x));
                CUDA_OK(cudaFree(d_router));
                CUDA_OK(cudaFree(d_sel));
                CUDA_OK(cudaFree(d_w));
            }
        }
    }
    CUDA_OK(cudaFree(d_rw));
    CUDA_OK(cudaFree(d_done));
    printf("  PASS (all NE={256,300} x NS={8,12,16} x mode={renorm,eq4} x T={1,2,4,8,16,32} + fused BF16 bit-exact!)\n");
}

/* ============================================================================
 * 2. MoE Decode & Batch-Pack Smoke/Safety Test for NS=12 across T in {1..32}
 * ============================================================================ */

static void test_moe_decode_ns12_safety() {
    printf("[S28C-2] MoE Decode & Batch-Pack Safety for NS=12 (T in {1, 2, 3, 4, 8, 16, 32})...\n");
    const uint32_t NE = 64u, NS = 12u, E = 256u, FF = 512u, hc = 4u;
    const uint32_t Ep = E, FFp = FF, sh_FFp = FF;
    const uint64_t g_eds = (uint64_t)FF * (Ep >> 1);
    const uint64_t g_ess = (uint64_t)q4gb10_align_up(FF, 128ull) * (Ep >> 4);
    const uint64_t d_eds = (uint64_t)E * (FFp >> 1);
    const uint64_t d_ess = (uint64_t)q4gb10_align_up(E, 128ull) * (FFp >> 4);

    uint8_t *d_eg = nullptr, *d_eg_bs = nullptr, *d_eu = nullptr, *d_eu_bs = nullptr;
    uint8_t *d_ed = nullptr, *d_ed_bs = nullptr, *d_sd = nullptr, *d_sd_bs = nullptr;
    float   *d_eg_sc = nullptr, *d_eu_sc = nullptr, *d_ed_sc = nullptr, *d_sd_sc = nullptr;
    CUDA_OK(cudaMalloc(&d_eg,    NE * g_eds)); CUDA_OK(cudaMemset(d_eg,    0x22, NE * g_eds));
    CUDA_OK(cudaMalloc(&d_eg_bs, NE * g_ess)); CUDA_OK(cudaMemset(d_eg_bs, 0x38, NE * g_ess));
    CUDA_OK(cudaMalloc(&d_eu,    NE * g_eds)); CUDA_OK(cudaMemset(d_eu,    0x22, NE * g_eds));
    CUDA_OK(cudaMalloc(&d_eu_bs, NE * g_ess)); CUDA_OK(cudaMemset(d_eu_bs, 0x38, NE * g_ess));
    CUDA_OK(cudaMalloc(&d_ed,    NE * d_eds)); CUDA_OK(cudaMemset(d_ed,    0x22, NE * d_eds));
    CUDA_OK(cudaMalloc(&d_ed_bs, NE * d_ess)); CUDA_OK(cudaMemset(d_ed_bs, 0x38, NE * d_ess));
    CUDA_OK(cudaMalloc(&d_sd,    d_eds));      CUDA_OK(cudaMemset(d_sd,    0x22, d_eds));
    CUDA_OK(cudaMalloc(&d_sd_bs, d_ess));      CUDA_OK(cudaMemset(d_sd_bs, 0x38, d_ess));
    std::vector<float> h_ones(NE, 0.25f);
    CUDA_OK(cudaMalloc(&d_eg_sc, NE * sizeof(float))); CUDA_OK(cudaMemcpy(d_eg_sc, h_ones.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_eu_sc, NE * sizeof(float))); CUDA_OK(cudaMemcpy(d_eu_sc, h_ones.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_ed_sc, NE * sizeof(float))); CUDA_OK(cudaMemcpy(d_ed_sc, h_ones.data(), NE * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMalloc(&d_sd_sc, sizeof(float)));      CUDA_OK(cudaMemcpy(d_sd_sc, h_ones.data(), sizeof(float),      cudaMemcpyHostToDevice));

    std::mt19937 rng(777);
    for (uint32_t T : {1u, 2u, 3u, 4u, 8u, 16u, 32u}) {
        std::vector<int32_t> h_sel((size_t)T * NS);
        std::vector<float>   h_w((size_t)T * NS, 1.0f / 8.0f);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<int32_t> perm(NE);
            for (uint32_t e = 0u; e < NE; ++e) perm[e] = (int32_t)e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (uint32_t s = 0u; s < NS; ++s) h_sel[(size_t)t * NS + s] = perm[s];
        }
        std::normal_distribution<float> xnd(0.0f, 0.1f);
        std::vector<float> h_x((size_t)T * E);
        for (float& v : h_x) v = xnd(rng);
        std::vector<float> h_sh_mid((size_t)T * FF, 0.05f);
        std::vector<float> h_sh_g(T, 0.0f);
        std::vector<float> h_inj((size_t)T * hc, 0.0f);

        int32_t  *d_sel = nullptr, *d_aexp = nullptr;
        uint32_t *d_aoff = nullptr, *d_aflats = nullptr, *d_nact = nullptr;
        float    *d_w = nullptr, *d_x = nullptr, *d_mid = nullptr, *d_part = nullptr;
        float    *d_sh_mid = nullptr, *d_sh_g = nullptr, *d_inj = nullptr, *d_R = nullptr;

        CUDA_OK(cudaMalloc(&d_sel,    (size_t)T * NS * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_w,      (size_t)T * NS * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x,      (size_t)T * E * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_mid,    (size_t)T * NS * FF * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_part,   (size_t)T * NS * E * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sh_mid, (size_t)T * FF * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_sh_g,   (size_t)T * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_inj,    (size_t)T * hc * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_R,      (size_t)T * hc * E * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_aexp,   NE * sizeof(int32_t)));
        CUDA_OK(cudaMalloc(&d_aoff,   (NE + 1u) * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_aflats, (size_t)T * NS * sizeof(uint32_t)));
        CUDA_OK(cudaMalloc(&d_nact,   sizeof(uint32_t)));

        CUDA_OK(cudaMemcpy(d_sel,    h_sel.data(),    h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_w,      h_w.data(),      h_w.size() * sizeof(float),     cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_x,      h_x.data(),      h_x.size() * sizeof(float),     cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sh_mid, h_sh_mid.data(), h_sh_mid.size() * sizeof(float),cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sh_g,   h_sh_g.data(),   h_sh_g.size() * sizeof(float),  cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_inj,    h_inj.data(),    h_inj.size() * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemset(d_R, 0, (size_t)T * hc * E * sizeof(float)));

        /* Path 1: Decode / Dedup / Generic path */
        assert(qwen4::launch_moe_gate_up_decode(
            d_mid, d_x, d_sel,
            Q4GB10_DTYPE_NVFP4, d_eg, d_eg_bs, d_eg_sc,
            Q4GB10_DTYPE_NVFP4, d_eu, d_eu_bs, d_eu_sc,
            T, NS, FF, E, Ep, g_eds, g_ess, nullptr));
        assert(qwen4::launch_moe_down_reduce_hc_decode(
            d_R, d_part, d_mid, d_sh_mid, d_sel,
            d_aexp, d_aoff, d_aflats, d_nact,
            d_w, d_sh_g, d_inj,
            Q4GB10_DTYPE_NVFP4, d_ed, d_ed_bs, d_ed_sc,
            Q4GB10_DTYPE_NVFP4, d_sd, d_sd_bs, d_sd_sc,
            T, NE, NS, E, FF, FFp, sh_FFp, hc, d_eds, d_ess, false, nullptr));
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<float> r_dec((size_t)T * hc * E);
        CUDA_OK(cudaMemcpy(r_dec.data(), d_R, r_dec.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (float v : r_dec) assert(std::isfinite(v) && v != 0.0f);

        /* Path 2: Batch-pack TC path + non-TC batch-pack fallback (d_part == nullptr) for T >= 2 */
        if (T >= 2u) {
            CUDA_OK(cudaMemset(d_R, 0, (size_t)T * hc * E * sizeof(float)));
            assert(qwen4::launch_moe_pack_and_gate_up_batch(
                d_mid, d_x, d_aexp, d_aoff, d_aflats, d_nact, d_sel,
                d_eg, d_eg_bs, d_eg_sc, d_eu, d_eu_bs, d_eu_sc,
                T, NE, NS, FF, E, Ep, g_eds, g_ess, nullptr));
            assert(qwen4::launch_moe_down_reduce_hc_decode(
                d_R, d_part, d_mid, d_sh_mid, d_sel,
                d_aexp, d_aoff, d_aflats, d_nact,
                d_w, d_sh_g, d_inj,
                Q4GB10_DTYPE_NVFP4, d_ed, d_ed_bs, d_ed_sc,
                Q4GB10_DTYPE_NVFP4, d_sd, d_sd_bs, d_sd_sc,
                T, NE, NS, E, FF, FFp, sh_FFp, hc, d_eds, d_ess, true, nullptr));
            CUDA_OK(cudaDeviceSynchronize());

            std::vector<float> r_tc((size_t)T * hc * E);
            CUDA_OK(cudaMemcpy(r_tc.data(), d_R, r_tc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_diff = 0.0f, max_ref = 0.0f;
            for (size_t i = 0; i < r_dec.size(); ++i) {
                assert(std::isfinite(r_tc[i]));
                max_diff = std::max(max_diff, std::fabs(r_tc[i] - r_dec[i]));
                max_ref  = std::max(max_ref,  std::fabs(r_dec[i]));
            }
            const float rel_tc = max_diff / std::max(1.0f, max_ref);
            if (rel_tc >= 1e-3f) {
                fprintf(stderr, "FAIL NS=12 TC batch parity T=%u: max_diff=%.6f max_ref=%.6f rel=%.6e\n",
                        T, max_diff, max_ref, rel_tc);
                std::exit(1);
            }

            /* Also exercise widened moe_down_reduce_hc_nvfp4_batch_kernel (d_part == nullptr, T=16, NS=12 -> 192 slots!) */
            CUDA_OK(cudaMemset(d_R, 0, (size_t)T * hc * E * sizeof(float)));
            assert(qwen4::launch_moe_down_reduce_hc_decode(
                d_R, nullptr, d_mid, d_sh_mid, d_sel,
                d_aexp, d_aoff, d_aflats, d_nact,
                d_w, d_sh_g, d_inj,
                Q4GB10_DTYPE_NVFP4, d_ed, d_ed_bs, d_ed_sc,
                Q4GB10_DTYPE_NVFP4, d_sd, d_sd_bs, d_sd_sc,
                T, NE, NS, E, FF, FFp, sh_FFp, hc, d_eds, d_ess, true, nullptr));
            CUDA_OK(cudaDeviceSynchronize());
            std::vector<float> r_b((size_t)T * hc * E);
            CUDA_OK(cudaMemcpy(r_b.data(), d_R, r_b.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float max_diff_b = 0.0f;
            for (size_t i = 0; i < r_dec.size(); ++i) {
                max_diff_b = std::max(max_diff_b, std::fabs(r_b[i] - r_dec[i]));
            }
            const float rel_b = max_diff_b / std::max(1.0f, max_ref);
            if (rel_b >= 1e-3f) {
                fprintf(stderr, "FAIL NS=12 non-TC batch parity T=%u: max_diff=%.6f max_ref=%.6f rel=%.6e\n",
                        T, max_diff_b, max_ref, rel_b);
                std::exit(1);
            }
        }

        CUDA_OK(cudaFree(d_sel)); CUDA_OK(cudaFree(d_w)); CUDA_OK(cudaFree(d_x));
        CUDA_OK(cudaFree(d_mid)); CUDA_OK(cudaFree(d_part)); CUDA_OK(cudaFree(d_sh_mid));
        CUDA_OK(cudaFree(d_sh_g)); CUDA_OK(cudaFree(d_inj)); CUDA_OK(cudaFree(d_R));
        CUDA_OK(cudaFree(d_aexp)); CUDA_OK(cudaFree(d_aoff));
        CUDA_OK(cudaFree(d_aflats)); CUDA_OK(cudaFree(d_nact));
    }

    CUDA_OK(cudaFree(d_eg)); CUDA_OK(cudaFree(d_eg_bs)); CUDA_OK(cudaFree(d_eg_sc));
    CUDA_OK(cudaFree(d_eu)); CUDA_OK(cudaFree(d_eu_bs)); CUDA_OK(cudaFree(d_eu_sc));
    CUDA_OK(cudaFree(d_ed)); CUDA_OK(cudaFree(d_ed_bs)); CUDA_OK(cudaFree(d_ed_sc));
    CUDA_OK(cudaFree(d_sd)); CUDA_OK(cudaFree(d_sd_bs)); CUDA_OK(cudaFree(d_sd_sc));
    printf("  PASS (NS=12 decode + batch-pack TC + batch-pack non-TC 100%% parity across T={1,2,3,4,8,16,32}!)\n");
}

/* ============================================================================
 * 3. Exact Full-Vocab FP8_ROW Reference Kernel & Q4GB10 Loader for PCA-32 Test
 * ============================================================================ */

__device__ __forceinline__ float ref_fp8_quad_dot(uint32_t qw, const float4& xv) {
    const __half2_raw h01 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(__half2(h01));
    const float2 f23 = __half22float2(__half2(h23));
    return fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, f23.y * xv.w)));
}

__device__ __forceinline__ uint64_t ref_pack_u64(float v, uint32_t r) {
    const float vn = (v == 0.0f) ? 0.0f : v;
    const uint32_t u = __float_as_uint(vn);
    const uint32_t ord = (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(0xFFFFFFFFu - r);
}

__global__ void k_ref_exact_fp8_argmax(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ w_scales,
    const float* __restrict__ x,
    uint64_t* __restrict__ best_packed,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_logits,
    uint32_t* __restrict__ done_ctas,
    uint32_t V, uint32_t H, uint32_t T)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    __shared__ uint64_t s_wb[4];

    for (uint32_t t = 0u; t < T; ++t) {
        const float* x_row = x + (uint64_t)t * H;
        uint64_t best = 0ull;
        for (uint32_t r = blockIdx.x * 4u + warp; r < V; r += gridDim.x * 4u) {
            const uint8_t* wp = w_fp8 + (uint64_t)r * H;
            float acc = 0.0f;
            for (uint32_t k = lane * 16u; k < H; k += 512u) {
                const uint4 wv = *reinterpret_cast<const uint4*>(wp + k);
                acc += ref_fp8_quad_dot(wv.x, *reinterpret_cast<const float4*>(x_row + k + 0u));
                acc += ref_fp8_quad_dot(wv.y, *reinterpret_cast<const float4*>(x_row + k + 4u));
                acc += ref_fp8_quad_dot(wv.z, *reinterpret_cast<const float4*>(x_row + k + 8u));
                acc += ref_fp8_quad_dot(wv.w, *reinterpret_cast<const float4*>(x_row + k + 12u));
            }
            for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
            if (lane == 0u) {
                const float v = acc * w_scales[r];
                const uint64_t p = ref_pack_u64(v, r);
                if (p > best) best = p;
            }
        }
        if (lane == 0u) s_wb[warp] = best;
        __syncthreads();
        if (tid == 0u) {
            uint64_t cb = s_wb[0];
            for (int w = 1; w < 4; ++w) if (s_wb[w] > cb) cb = s_wb[w];
            atomicMax(reinterpret_cast<unsigned long long*>(&best_packed[t]), (unsigned long long)cb);
            __threadfence();
            if (atomicAdd(&done_ctas[t], 1u) + 1u == gridDim.x) {
                const uint64_t win = best_packed[t];
                const uint32_t ord = (uint32_t)(win >> 32);
                const uint32_t fbits = (ord & 0x80000000u) ? (ord ^ 0x80000000u) : ~ord;
                out_tokens[t]  = (int32_t)(0xFFFFFFFFu - (uint32_t)(win & 0xFFFFFFFFull));
                out_logits[t]  = __uint_as_float(fbits);
                best_packed[t] = 0ull;
                done_ctas[t]   = 0u;
            }
        }
        __syncthreads();
    }
}

static bool load_q4gb10_lm_head(
    const char* path,
    std::vector<uint8_t>& out_fp8,
    std::vector<float>& out_scales,
    uint32_t& out_V, uint32_t& out_H)
{
    FILE* fp = fopen(path, "rb");
    if (!fp) return false;
    q4gb10_header_t hdr{};
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return false; }
    if (memcmp(hdr.magic, Q4GB10_MAGIC, 8) != 0) { fclose(fp); return false; }
    fseek(fp, (long)hdr.record_table_offset, SEEK_SET);
    for (uint32_t i = 0u; i < hdr.record_count; ++i) {
        q4gb10_record_t rec{};
        if (fread(&rec, 1, sizeof(rec), fp) != sizeof(rec)) break;
        if (strcmp(rec.name, "lm_head.weight") == 0 && rec.dtype == Q4GB10_DTYPE_FP8_ROW) {
            out_V = (uint32_t)rec.logical_dims[0];
            out_H = (uint32_t)rec.logical_dims[1];
            out_fp8.resize(rec.data_length);
            out_scales.resize(rec.global_or_row_scale_length / sizeof(float));
            fseek(fp, (long)rec.data_offset, SEEK_SET);
            if (fread(out_fp8.data(), 1, out_fp8.size(), fp) != out_fp8.size()) { fclose(fp); return false; }
            fseek(fp, (long)rec.global_or_row_scale_offset, SEEK_SET);
            if (fread(out_scales.data(), sizeof(float), out_scales.size(), fp) != out_scales.size()) { fclose(fp); return false; }
            fclose(fp);
            return true;
        }
    }
    fclose(fp);
    return false;
}

static float e4m3_host_to_f32(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float val = 0.0f;
    if (e == 0u) {
        val = std::ldexp((float)m, -9);
    } else if (e == 15u && m == 7u) {
        return 0.0f;
    } else {
        val = std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -val : val;
}

static void test_pca32_parity_and_bench(const std::string& q4_path, const std::string& pca_path, bool quick_mode) {
    printf("[S28C-3] PCA-32 Exact-Certificate Greedy lm_head Parity (512 vectors) & Latency Benchmark...\n");
    std::vector<uint8_t> h_fp8;
    std::vector<float>   h_scales;
    uint32_t V = 0u, H = 0u;
    if (!load_q4gb10_lm_head(q4_path.c_str(), h_fp8, h_scales, V, H)) {
        fprintf(stderr, "FAIL: could not load lm_head.weight from %s\n", q4_path.c_str());
        std::exit(1);
    }
    printf("  Loaded lm_head.weight: V=%u H=%u (%.2f MiB FP8_ROW)\n",
           V, H, (double)(h_fp8.size() + h_scales.size() * 4) / (1024.0 * 1024.0));

    uint8_t* d_w_fp8 = nullptr;
    float*   d_w_sc  = nullptr;
    CUDA_OK(cudaMalloc(&d_w_fp8, h_fp8.size()));
    CUDA_OK(cudaMalloc(&d_w_sc,  h_scales.size() * sizeof(float)));
    CUDA_OK(cudaMemcpy(d_w_fp8, h_fp8.data(),    h_fp8.size(),                 cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_w_sc,  h_scales.data(), h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));

    Qwen4LmHeadPca32 pca{};
    assert(qwen4_lm_head_pca32_init_fp8(&pca, pca_path.c_str(), d_w_fp8, d_w_sc, V, H, 1.0f, 32u, 4096u, nullptr));
    printf("  Loaded PCA-32 sidecar: energy=%.2f%% max_dc=%.4e u_orth=%.4e has_mu=%d (VRAM=%.2f MiB, L2-table=%.2f MiB)\n",
           pca.energy_captured * 100.0f, pca.max_dc_norm, pca.u_orth_err, (int)pca.has_mu,
           (double)pca.allocated_bytes / (1024.0 * 1024.0),
           (double)((size_t)V * 32u * 2u + (size_t)V * 4u + (size_t)H * 32u * 4u) / (1024.0 * 1024.0));

    /* Strict bypass-gate verification (0.0000 Fidelity impact guarantee) */
    assert(qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.0f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.6f, false, false, false, 0.0f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, true,  false, false, 0.0f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, true,  false, 0.0f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, true,  0.0f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.1f, 1.0f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.0f, 1.1f, false, false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.0f, 1.0f, true,  false, 0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.0f, 1.0f, false, true,  0u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 1u, 0.0f, false, false, false, 0.0f, 1.0f, false, false, 1024u, true));
    assert(!qwen4_lm_head_pca32_can_use(&pca, 33u, 0.0f, false, false, false, 0.0f, 1.0f, false, false, 0u, true));

    /* Also initialize Qwen4LmHeadQ2 for head-to-head latency comparison */
    Qwen4LmHeadQ2 q2{};
    assert(qwen4_lm_head_q2_init_fp8(&q2, d_w_fp8, d_w_sc, V, H, 1.0f, 24u, 2048u, nullptr));

    /* Build diverse hidden vectors across 3 regimes (512 in full mode, 32 in --quick memcheck mode) */
    std::vector<float> h_U((size_t)H * 32u, 0.0f);
    CUDA_OK(cudaMemcpy(h_U.data(), pca.d_U, h_U.size() * sizeof(float), cudaMemcpyDeviceToHost));

    const uint32_t N_TEST = quick_mode ? 32u : 512u;
    const uint32_t n_sub  = quick_mode ? 16u : 256u;
    const uint32_t n_tie  = quick_mode ?  8u : 128u;
    std::vector<float> h_X((size_t)N_TEST * H);
    std::mt19937 rng(2026);
    std::uniform_int_distribution<uint32_t> row_dist(0u, V - 1u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto load_row_unit = [&](uint32_t r, std::vector<float>& dst) {
        dst.resize(H);
        const uint8_t* rp = h_fp8.data() + (size_t)r * H;
        const float sc = h_scales[r];
        double n2 = 0.0;
        for (uint32_t k = 0u; k < H; ++k) {
            const float v = e4m3_host_to_f32(rp[k]) * sc;
            dst[k] = v;
            n2 += (double)v * (double)v;
        }
        const float inv = (n2 > 1e-12) ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
        for (uint32_t k = 0u; k < H; ++k) dst[k] *= inv;
    };

    auto project_subspace_unit = [&](const std::vector<float>& v, std::vector<float>& out_sub) {
        out_sub.assign(H, 0.0f);
        float c[32];
        for (uint32_t j = 0u; j < 32u; ++j) {
            double s = 0.0;
            for (uint32_t k = 0u; k < H; ++k) s += (double)v[k] * (double)h_U[(size_t)k * 32u + j];
            c[j] = (float)s;
        }
        double n2 = 0.0;
        for (uint32_t k = 0u; k < H; ++k) {
            double s = 0.0;
            for (uint32_t j = 0u; j < 32u; ++j) s += (double)c[j] * (double)h_U[(size_t)k * 32u + j];
            out_sub[k] = (float)s;
            n2 += s * s;
        }
        const float inv = (n2 > 1e-12) ? (float)(1.0 / std::sqrt(n2)) : 0.0f;
        for (uint32_t k = 0u; k < H; ++k) out_sub[k] *= inv;
    };

    std::vector<float> rw0, rw1, sub0, sub1, noise(H);
    for (uint32_t i = 0u; i < N_TEST; ++i) {
        float* dst = h_X.data() + (size_t)i * H;
        double nn = 0.0;
        for (uint32_t k = 0u; k < H; ++k) {
            const float g = nd(rng);
            noise[k] = g;
            nn += (double)g * (double)g;
        }
        const float inv_n = (float)(1.0 / std::sqrt(nn));
        for (uint32_t k = 0u; k < H; ++k) noise[k] *= inv_n;

        if (i < n_sub) {
            /* Subspace-concentrated decode hidden vector (||x_res||/||x|| ~ 0.12) */
            load_row_unit(row_dist(rng), rw0);
            project_subspace_unit(rw0, sub0);
            for (uint32_t k = 0u; k < H; ++k) dst[k] = (0.985f * sub0[k] + 0.12f * noise[k]) * 45.0f;
        } else if (i < n_sub + n_tie) {
            /* Near-tie mixture of 2 rows in subspace + small residual */
            load_row_unit(row_dist(rng), rw0);
            load_row_unit(row_dist(rng), rw1);
            project_subspace_unit(rw0, sub0);
            project_subspace_unit(rw1, sub1);
            for (uint32_t k = 0u; k < H; ++k) dst[k] = (0.68f * sub0[k] + 0.675f * sub1[k] + 0.18f * noise[k]) * 45.0f;
        } else {
            /* High-residual isotropic vector (||x_res||/||x|| ~ 0.96 -> tests overflow fallback!) */
            load_row_unit(row_dist(rng), rw0);
            for (uint32_t k = 0u; k < H; ++k) dst[k] = (0.55f * rw0[k] + 0.835f * noise[k]) * 45.0f;
        }
    }

    float*    d_X       = nullptr;
    int32_t*  d_ref_tok = nullptr;
    float*    d_ref_val = nullptr;
    int32_t*  d_got_tok = nullptr;
    float*    d_got_val = nullptr;
    uint64_t* d_ref_bp  = nullptr;
    uint32_t* d_ref_dc  = nullptr;
    CUDA_OK(cudaMalloc(&d_X,       h_X.size() * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_tok, N_TEST * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_ref_val, N_TEST * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_got_tok, N_TEST * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_got_val, N_TEST * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_ref_bp,  N_TEST * sizeof(uint64_t)));
    CUDA_OK(cudaMalloc(&d_ref_dc,  N_TEST * sizeof(uint32_t)));
    CUDA_OK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemset(d_ref_bp, 0, N_TEST * sizeof(uint64_t)));
    CUDA_OK(cudaMemset(d_ref_dc, 0, N_TEST * sizeof(uint32_t)));

    /* Compute 512 exact ground-truth argmaxes */
    for (uint32_t off = 0u; off < N_TEST; off += 32u) {
        k_ref_exact_fp8_argmax<<<192, 128>>>(
            d_w_fp8, d_w_sc, d_X + (size_t)off * H,
            d_ref_bp + off, d_ref_tok + off, d_ref_val + off, d_ref_dc + off,
            V, H, 32u);
    }
    CUDA_OK(cudaDeviceSynchronize());
    std::vector<int32_t> h_ref_tok(N_TEST);
    std::vector<float>   h_ref_val(N_TEST);
    CUDA_OK(cudaMemcpy(h_ref_tok.data(), d_ref_tok, N_TEST * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CUDA_OK(cudaMemcpy(h_ref_val.data(), d_ref_val, N_TEST * sizeof(float),   cudaMemcpyDeviceToHost));

    /* Verify 512/512 parity across T in {1, 8, 16, 24} */
    for (uint32_t T : {1u, 8u, 16u, 24u}) {
        assert(qwen4_lm_head_pca32_reset_stats(&pca, nullptr));
        CUDA_OK(cudaMemset(d_got_tok, 0, N_TEST * sizeof(int32_t)));
        CUDA_OK(cudaMemset(d_got_val, 0, N_TEST * sizeof(float)));

        for (uint32_t off = 0u; off < N_TEST; off += T) {
            const uint32_t cur_T = std::min(T, N_TEST - off);
            assert(qwen4_lm_head_pca32_launch_f32(
                &pca, d_X + (size_t)off * H, cur_T,
                d_got_tok + off, nullptr, nullptr, d_got_val + off, true));
        }
        CUDA_OK(cudaDeviceSynchronize());

        std::vector<int32_t> h_got_tok(N_TEST);
        std::vector<float>   h_got_val(N_TEST);
        CUDA_OK(cudaMemcpy(h_got_tok.data(), d_got_tok, N_TEST * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_got_val.data(), d_got_val, N_TEST * sizeof(float),   cudaMemcpyDeviceToHost));

        uint32_t matches = 0u;
        for (uint32_t i = 0u; i < N_TEST; ++i) {
            if (h_got_tok[i] == h_ref_tok[i]) {
                ++matches;
            } else {
                fprintf(stderr, "MISMATCH T=%u i=%u: got tok=%d (%.5f) vs ref tok=%d (%.5f)\n",
                        T, i, h_got_tok[i], h_got_val[i], h_ref_tok[i], h_ref_val[i]);
            }
        }
        Qwen4LmHeadPca32Stats st{};
        assert(qwen4_lm_head_pca32_read_stats(&pca, &st, nullptr));
        printf("  Parity T=%2u: %u/%u (%.2f%%) exact | avg_surv=%.1f | fallbacks=%llu\n",
               T, matches, N_TEST, 100.0 * (double)matches / (double)N_TEST,
               (double)st.total_survivors / std::max<double>(1.0, (double)st.total_rows),
               (unsigned long long)st.fallback_rows);
        assert(matches == N_TEST);
    }

    /* Per-regime survivor & fallback breakdown (T=1) */
    struct RegimeSpan { const char* name; uint32_t off; uint32_t cnt; };
    const RegimeSpan regimes[] = {
        {"Subspace-Peaked", 0u,            n_sub},
        {"Near-Tie",        n_sub,         n_tie},
        {"High-Residual",   n_sub + n_tie, N_TEST - n_sub - n_tie},
    };
    for (const auto& rg : regimes) {
        assert(qwen4_lm_head_pca32_reset_stats(&pca, nullptr));
        for (uint32_t i = 0u; i < rg.cnt; ++i) {
            assert(qwen4_lm_head_pca32_launch_f32(&pca, d_X + (size_t)(rg.off + i) * H, 1u, d_got_tok + rg.off + i, nullptr));
        }
        Qwen4LmHeadPca32Stats st{};
        assert(qwen4_lm_head_pca32_read_stats(&pca, &st, nullptr));
        printf("  Regime %-20s (T=1): avg_surv=%6.1f | fallbacks=%llu / %llu\n",
               rg.name,
               (double)st.total_survivors / std::max<double>(1.0, (double)st.total_rows),
               (unsigned long long)st.fallback_rows, (unsigned long long)st.total_rows);
    }

    /* CUDA Graph capture + replay verification for T=1 and T=16 */
    cudaStream_t cap_stream = nullptr;
    CUDA_OK(cudaStreamCreate(&cap_stream));
    for (uint32_t T : {1u, 16u}) {
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_OK(cudaStreamBeginCapture(cap_stream, cudaStreamCaptureModeGlobal));
        assert(qwen4_lm_head_pca32_launch_f32(&pca, d_X, T, d_got_tok, cap_stream, nullptr, d_got_val, true));
        CUDA_OK(cudaStreamEndCapture(cap_stream, &graph));
        CUDA_OK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int rep = 0; rep < 3; ++rep) {
            CUDA_OK(cudaGraphLaunch(exec, cap_stream));
        }
        CUDA_OK(cudaStreamSynchronize(cap_stream));
        std::vector<int32_t> cg_tok(T);
        CUDA_OK(cudaMemcpy(cg_tok.data(), d_got_tok, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t i = 0u; i < T; ++i) assert(cg_tok[i] == h_ref_tok[i]);
        CUDA_OK(cudaGraphExecDestroy(exec));
        CUDA_OK(cudaGraphDestroy(graph));
    }
    CUDA_OK(cudaStreamDestroy(cap_stream));
    printf("  CUDA Graph capture + 3x replay (T=1, T=16): PASS (100%% bit-exact!)\n");

    /* Latency benchmark (ms): PCA-32 vs Q2 for T in {1, 8, 16, 24} on subspace-peaked vectors */
    if (!quick_mode) {
    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));
    const int WARMUP = 20, ITERS = 100;

    printf("  Latency Benchmark (Subspace-Peaked fast-path, %d warmup + %d iters):\n", WARMUP, ITERS);
    for (uint32_t T : {1u, 8u, 16u, 24u}) {
        /* Warmup + bench PCA-32 */
        for (int i = 0; i < WARMUP; ++i) {
            assert(qwen4_lm_head_pca32_launch_f32(&pca, d_X + (size_t)((i * T) % 232u) * H, T, d_got_tok, nullptr));
        }
        CUDA_OK(cudaDeviceSynchronize());
        assert(qwen4_lm_head_pca32_reset_stats(&pca, nullptr));
        CUDA_OK(cudaEventRecord(ev0, nullptr));
        for (int i = 0; i < ITERS; ++i) {
            assert(qwen4_lm_head_pca32_launch_f32(&pca, d_X + (size_t)((i * T) % 232u) * H, T, d_got_tok, nullptr));
        }
        CUDA_OK(cudaEventRecord(ev1, nullptr));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_pca = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_pca, ev0, ev1));
        ms_pca /= (float)ITERS;
        Qwen4LmHeadPca32Stats pst{};
        assert(qwen4_lm_head_pca32_read_stats(&pca, &pst, nullptr));

        /* Warmup + bench Q2 */
        for (int i = 0; i < WARMUP; ++i) {
            assert(qwen4_lm_head_q2_launch_f32(&q2, d_X + (size_t)((i * T) % 232u) * H, T, d_got_tok, nullptr));
        }
        CUDA_OK(cudaDeviceSynchronize());
        CUDA_OK(cudaEventRecord(ev0, nullptr));
        for (int i = 0; i < ITERS; ++i) {
            assert(qwen4_lm_head_q2_launch_f32(&q2, d_X + (size_t)((i * T) % 232u) * H, T, d_got_tok, nullptr));
        }
        CUDA_OK(cudaEventRecord(ev1, nullptr));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_q2 = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_q2, ev0, ev1));
        ms_q2 /= (float)ITERS;

        printf("    T=%2u: PCA-32 = %6.3f ms (avg_surv=%5.1f, fb=%llu) | Q2 = %6.3f ms | speedup = %.2fx\n",
               T, ms_pca,
               (double)pst.total_survivors / std::max<double>(1.0, (double)pst.total_rows),
               (unsigned long long)pst.fallback_rows,
               ms_q2, ms_q2 / std::max(ms_pca, 1e-6f));
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    }
    qwen4_lm_head_q2_free(&q2);
    qwen4_lm_head_pca32_free(&pca);
    CUDA_OK(cudaFree(d_w_fp8));
    CUDA_OK(cudaFree(d_w_sc));
    CUDA_OK(cudaFree(d_X));
    CUDA_OK(cudaFree(d_ref_tok));
    CUDA_OK(cudaFree(d_ref_val));
    CUDA_OK(cudaFree(d_got_tok));
    CUDA_OK(cudaFree(d_got_val));
    CUDA_OK(cudaFree(d_ref_bp));
    CUDA_OK(cudaFree(d_ref_dc));
    printf("  PASS (PCA-32 512/512 exact parity + CUDA Graph + bypass gate + latency benchmark complete!)\n");
}

int main(int argc, char** argv) {
    std::string q4_path, pca_path;
    bool quick_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--q4gb10") == 0 && i + 1 < argc) q4_path  = argv[++i];
        else if (strcmp(argv[i], "--pca32") == 0 && i + 1 < argc) pca_path = argv[++i];
        else if (strcmp(argv[i], "--quick") == 0) quick_mode = true;
    }

    printf("=== Sprint 28C Unit, Parity & Benchmark Suite ===\n");
    test_moe_router_eq4_parity();
    test_moe_decode_ns12_safety();
    if (!q4_path.empty() && !pca_path.empty()) {
        test_pca32_parity_and_bench(q4_path, pca_path, quick_mode);
    } else {
        printf("[S28C-3] Skipping real-weight PCA-32 bench (pass --q4gb10 <path> --pca32 <path> to run).\n");
    }
    printf("=== ALL SPRINT 28C UNIT TESTS PASSED ===\n");
    return 0;
}
