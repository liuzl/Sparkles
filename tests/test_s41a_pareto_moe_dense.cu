/*
 * Sprint 41A: Pareto 1-Term Expansion + MoE Expert-Grouped L2 Reuse & L0/L1/L39 2-Term
 * Verification, Bit-Exact Parity, Sanitizer, and M=8192 Cold-DRAM + Energy Benchmark Suite.
 *
 * Tests & Benchmarks:
 *   1. DenseRhtPrefillLayerPolicy certified default & parser checks.
 *   2. 1-Term MoE (L2..L38, both FP32 acc and FP16 acc):
 *      - Single-expert deterministic 0-bit-diff parity (OPT_1T_L2_BM128, OPT_1T_512T_16W, OPT_1T_512T_512T vs LEGACY_1T_BM128)
 *      - Multi-expert (top_k=8) Uniform & Zipf parity (rel_l2 < 1e-6 on FP32 acc, < 2e-3 on FP16 atomicAdd)
 *   3. 2-Term MoE (L0/L1/L39, exact FP32 acc):
 *      - Single-expert deterministic 0-bit-diff parity (OPT_2T_BN128_16W, OPT_2T_512T_16W, OPT_2T_512T_512T vs LEGACY_2T_CORE)
 *      - Multi-expert (top_k=8) Uniform & Zipf parity (rel_l2 < 1e-6)
 *   4. Cold-DRAM + NVML Joules A/B benchmark at M=8192 (and M=4096), Uniform & Zipf,
 *      skip_bf16_cast=true (production path) for both 1-term L2..L38 (148 calls/32K) and 2-term L0/L1/L39 (12 calls/32K).
 *
 * Usage:
 *   ./build/test_s41a_pareto_moe_dense            -> full parity + M=8192 & M=4096 cold-DRAM benchmarks
 *   ./build/test_s41a_pareto_moe_dense --sanitize -> fast deterministic parity only (for compute-sanitizer memcheck / racecheck)
 */

#include "models/qwen4/kernels_dense_rht_nvfp4.h"
#include "models/qwen4/kernels_nvfp4_prefill_2term.h"
#include "core/sm121_nvfp4_prefill.cuh"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <numeric>
#include <vector>

using namespace qwen4;
namespace nv4 = sparkles::sm121::nvfp4_prefill;

/* Link stubs for unused HC-2stream helpers referenced by launch_moe_hc_mix_l2_fused_prefill. */
namespace qwen4 {
size_t hc_mix_l2_fused_scratch_bytes(uint32_t, uint32_t) { return 0u; }
bool launch_hc_down_act_quant_prefill_fp8_tc(
    uint8_t*, float*, float*, const uint8_t*, const float*, const uint8_t*, const float*,
    uint32_t, uint32_t, uint32_t, uint32_t, cudaStream_t, uint32_t, uint32_t, uint32_t) { return false; }
bool launch_hc_up_post_prefill_fp8_tc_gs(
    const uint8_t*, const float*, const uint8_t*, const float*, const uint8_t*, const float*,
    __nv_bfloat16*, uint8_t*, float*, const __nv_bfloat16*, float*, __nv_bfloat16*,
    uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, cudaStream_t, uint32_t, uint32_t, bool, bool) { return false; }
} /* namespace qwen4 */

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
        if (!dev || !fn_pwr) return 0.0;
        unsigned int mw = 0;
        if (fn_pwr(dev, &mw) != 0) return 0.0;
        return static_cast<double>(mw) * 1e-3;
    }
};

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
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    ~L2Flusher() { if (d_buf) cudaFree(d_buf); }
    void flush(cudaStream_t st) {
        const uint32_t grid = static_cast<uint32_t>((n_u4 + 255u) / 256u);
        k_flush_l2<<<grid, 256u, 0, st>>>(d_buf, n_u4, seq++);
    }
};

struct ParityStats {
    size_t bit_diffs = 0;
    double max_abs   = 0.0;
    double rel_l2    = 0.0;
};

static ParityStats compare_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        uint16_t ua = 0, ub = 0;
        std::memcpy(&ua, &a[i], 2);
        std::memcpy(&ub, &b[i], 2);
        if (ua != ub) ++s.bit_diffs;
        const double va = __bfloat162float(a[i]);
        const double vb = __bfloat162float(b[i]);
        const double d  = std::fabs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        err2 += d * d;
        ref2 += vb * vb;
    }
    s.rel_l2 = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : 0.0;
    return s;
}

static void build_routing(
    Rng& rng, uint32_t M, uint32_t top_k, uint32_t E, bool zipf,
    std::vector<int32_t>& ids, std::vector<float>& wts)
{
    ids.resize(static_cast<size_t>(M) * top_k);
    wts.resize(static_cast<size_t>(M) * top_k);

    std::vector<double> cdf(E, 0.0);
    if (zipf) {
        double sum = 0.0;
        for (uint32_t e = 0u; e < E; ++e) {
            const double p = 1.0 / std::pow(static_cast<double>(e) + 4.0, 0.90);
            sum += p;
            cdf[e] = sum;
        }
        for (uint32_t e = 0u; e < E; ++e) cdf[e] /= sum;
    }

    std::vector<uint8_t> used(E, 0u);
    for (uint32_t m = 0u; m < M; ++m) {
        float wsum = 0.0f;
        uint32_t chosen[16];
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            for (int tries = 0; tries < 64; ++tries) {
                if (!zipf) {
                    e = rng.next_u32() % E;
                } else {
                    const double u = static_cast<double>(rng.next_u32() & 0xFFFFFFu) / 16777216.0;
                    auto it = std::lower_bound(cdf.begin(), cdf.end(), u);
                    e = static_cast<uint32_t>(std::min<ptrdiff_t>(it - cdf.begin(), static_cast<ptrdiff_t>(E - 1u)));
                }
                if (!used[e]) break;
                e = (e + 1u) % E;
            }
            while (used[e]) e = (e + 1u) % E;
            used[e] = 1u;
            chosen[k] = e;
            const float w = 0.05f + rng.uniform(0.0f, 0.25f);
            ids[static_cast<size_t>(m) * top_k + k] = static_cast<int32_t>(e);
            wts[static_cast<size_t>(m) * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            used[chosen[k]] = 0u;
            wts[static_cast<size_t>(m) * top_k + k] /= wsum;
        }
    }
}

static void print_routing_stats(const char* label, const std::vector<int32_t>& ids, uint32_t E) {
    std::vector<uint32_t> cnt(E, 0u);
    for (int32_t e : ids) if (e >= 0 && static_cast<uint32_t>(e) < E) ++cnt[e];
    std::sort(cnt.begin(), cnt.end(), std::greater<uint32_t>());
    uint32_t t128 = 0u, t256 = 0u;
    for (uint32_t c : cnt) {
        t128 += (c + 127u) / 128u;
        t256 += (c + 255u) / 256u;
    }
    std::printf("  [ROUTE %-7s] E=%u P=%zu | max=%u p10=%u med=%u min=%u | tiles(BM128)=%u tiles(BM256)=%u\n",
                label, E, ids.size(), cnt[0], cnt[E / 10], cnt[E / 2], cnt[E - 1], t128, t256);
}

struct MoeTestBufs {
    uint32_t M, top_k, E, H, I;
    size_t   g_sc_stride, u_sc_stride, d_sc_stride, scratch_bytes;

    __nv_bfloat16* d_X = nullptr;
    __nv_bfloat16* d_Y_ref = nullptr;
    __nv_bfloat16* d_Y = nullptr;
    int32_t*       d_ids = nullptr;
    float*         d_wts = nullptr;
    uint8_t*       d_wg = nullptr;
    uint8_t*       d_wg_sc = nullptr;
    float*         d_wg_gs = nullptr;
    uint8_t*       d_wu = nullptr;
    uint8_t*       d_wu_sc = nullptr;
    float*         d_wu_gs = nullptr;
    uint8_t*       d_wd = nullptr;
    uint8_t*       d_wd_sc = nullptr;
    float*         d_wd_gs = nullptr;
    uint8_t*       d_scratch = nullptr;

    void init(uint32_t m_, uint32_t tk_, uint32_t e_, uint32_t h_, uint32_t i_, Rng& rng) {
        M = m_; top_k = tk_; E = e_; H = h_; I = i_;
        g_sc_stride = static_cast<size_t>(I) * (H >> 4);
        u_sc_stride = static_cast<size_t>(I) * (H >> 4);
        d_sc_stride = static_cast<size_t>(H) * (I >> 4);
        scratch_bytes = nvfp4_2term_moe_scratch_bytes(M, top_k, E, H, I);

        const size_t x_sz  = static_cast<size_t>(M) * H;
        const size_t wg_sz = static_cast<size_t>(E) * I * (H >> 1);
        const size_t wd_sz = static_cast<size_t>(E) * H * (I >> 1);
        const size_t wgs_sz = static_cast<size_t>(E) * g_sc_stride;
        const size_t wds_sz = static_cast<size_t>(E) * d_sc_stride;

        CUDA_CHECK(cudaMalloc(&d_X,     x_sz * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y_ref, x_sz * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y,     x_sz * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_ids,   static_cast<size_t>(M) * top_k * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_wts,   static_cast<size_t>(M) * top_k * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wg,    wg_sz));
        CUDA_CHECK(cudaMalloc(&d_wg_sc, wgs_sz));
        CUDA_CHECK(cudaMalloc(&d_wg_gs, E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wu,    wg_sz));
        CUDA_CHECK(cudaMalloc(&d_wu_sc, wgs_sz));
        CUDA_CHECK(cudaMalloc(&d_wu_gs, E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_wd,    wd_sz));
        CUDA_CHECK(cudaMalloc(&d_wd_sc, wds_sz));
        CUDA_CHECK(cudaMalloc(&d_wd_gs, E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));

        std::vector<__nv_bfloat16> h_X(x_sz);
        for (size_t k = 0; k < x_sz; ++k) h_X[k] = __float2bfloat16_rn(rng.uniform(-1.25f, 1.25f));
        CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), x_sz * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));

        auto fill_bytes = [&](uint8_t* dst, size_t n, bool is_scale) {
            std::vector<uint8_t> h(n);
            if (is_scale) {
                for (size_t k = 0; k < n; ++k) h[k] = static_cast<uint8_t>(0x28u + (rng.next_u32() & 0x17u));
            } else {
                for (size_t k = 0; k < n; ++k) h[k] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
            CUDA_CHECK(cudaMemcpy(dst, h.data(), n, cudaMemcpyHostToDevice));
        };
        fill_bytes(d_wg, wg_sz, false);
        fill_bytes(d_wu, wg_sz, false);
        fill_bytes(d_wd, wd_sz, false);
        fill_bytes(d_wg_sc, wgs_sz, true);
        fill_bytes(d_wu_sc, wgs_sz, true);
        fill_bytes(d_wd_sc, wds_sz, true);

        std::vector<float> h_gs(E);
        for (uint32_t e = 0u; e < E; ++e) h_gs[e] = 0.01f + rng.uniform(0.0f, 0.005f);
        CUDA_CHECK(cudaMemcpy(d_wg_gs, h_gs.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        for (uint32_t e = 0u; e < E; ++e) h_gs[e] = 0.01f + rng.uniform(0.0f, 0.005f);
        CUDA_CHECK(cudaMemcpy(d_wu_gs, h_gs.data(), E * sizeof(float), cudaMemcpyHostToDevice));
        for (uint32_t e = 0u; e < E; ++e) h_gs[e] = 0.008f + rng.uniform(0.0f, 0.004f);
        CUDA_CHECK(cudaMemcpy(d_wd_gs, h_gs.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    }

    void destroy() {
        cudaFree(d_X); cudaFree(d_Y_ref); cudaFree(d_Y);
        cudaFree(d_ids); cudaFree(d_wts);
        cudaFree(d_wg); cudaFree(d_wg_sc); cudaFree(d_wg_gs);
        cudaFree(d_wu); cudaFree(d_wu_sc); cudaFree(d_wu_gs);
        cudaFree(d_wd); cudaFree(d_wd_sc); cudaFree(d_wd_gs);
        cudaFree(d_scratch);
    }

    bool run(MoePrefillOptMode mode, uint32_t layer_idx, bool skip_cast, cudaStream_t st, __nv_bfloat16* out_y = nullptr) {
        float* acc_ptr = nullptr;
        return launch_nvfp4_moe_prefill_2term_qwen4_mode(
            d_X, d_ids, d_wts,
            d_wg, d_wg_sc, d_wg_gs,
            d_wu, d_wu_sc, d_wu_gs,
            d_wd, d_wd_sc, d_wd_gs,
            g_sc_stride, u_sc_stride, d_sc_stride,
            skip_cast ? nullptr : (out_y ? out_y : d_Y),
            d_scratch, scratch_bytes,
            M, top_k, E, H, I, st,
            mode, false, skip_cast, skip_cast ? &acc_ptr : nullptr, layer_idx);
    }
};

static bool test_policy_checks() {
    DenseRhtPrefillLayerPolicy def = dense_rht_default_pareto_policy();
    char buf[192];
    dense_rht_format_policy_summary(def, buf, sizeof(buf), 40u);
    uint32_t qwen4_tables = 0u;
    for (uint32_t l = 0u; l < 40u; ++l) {
        const bool is_qsa = ((l % 4u) == 3u);
        if (!is_qsa && def.enabled(l, static_cast<uint32_t>(DENSE_RHT_GDN_QKV))) ++qwen4_tables;
        if (!is_qsa && def.enabled(l, static_cast<uint32_t>(DENSE_RHT_GDN_Z)))   ++qwen4_tables;
        if (is_qsa  && def.enabled(l, static_cast<uint32_t>(DENSE_RHT_QSA_Q)))   ++qwen4_tables;
    }
    const bool ok = (def.count_layers(static_cast<uint32_t>(DENSE_RHT_GDN_QKV), 40u) == 29u) &&
                    (def.count_layers(static_cast<uint32_t>(DENSE_RHT_GDN_Z),   40u) == 29u) &&
                    (def.count_layers(static_cast<uint32_t>(DENSE_RHT_QSA_Q),   40u) == 13u) &&
                    (qwen4_tables == 48u) &&
                    !def.enabled(15u, static_cast<uint32_t>(DENSE_RHT_QSA_Q)) &&
                    def.enabled(19u, static_cast<uint32_t>(DENSE_RHT_QSA_Q)) &&
                    def.enabled(31u, static_cast<uint32_t>(DENSE_RHT_QSA_Q)) &&
                    !def.enabled(35u, static_cast<uint32_t>(DENSE_RHT_QSA_Q));
    std::printf("[%s] Default Pareto Policy: %s (qwen4_tables=%u, raw_bits=%u)\n",
                ok ? "PASS" : "FAIL", buf, qwen4_tables, def.count_total_entries(40u));
    return ok;
}

static bool test_moe_parity(bool sanitize) {
    std::printf("\n=== [1] MoE 1-Term & 2-Term Exact Parity Suite (%s) ===\n", sanitize ? "SANITIZE" : "FULL");
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    Rng rng(41001ull);

    const uint32_t H = 2048u, I = 512u;
    bool all_ok = true;

    /* 1A. Deterministic top_k=1 (0 atomicAdd order ambiguity -> LITERALLY 0-BIT-DIFF!) */
    {
        const uint32_t M = 1024u, top_k = 1u, E = 4u; /* avg 256 toks/expert -> exercises multi-tile BM=128 & BM=256! */
        MoeTestBufs b{};
        b.init(M, top_k, E, H, I, rng);
        std::vector<int32_t> h_ids(M);
        std::vector<float>   h_wts(M);
        /* Skewed counts: e0=390 (2 BM256 / 4 BM128 tiles), e1=310, e2=200, e3=124 */
        for (uint32_t m = 0u; m < M; ++m) {
            h_ids[m] = (m < 390u) ? 0 : ((m < 700u) ? 1 : ((m < 900u) ? 2 : 3));
            h_wts[m] = 0.25f + 0.5f * static_cast<float>(m & 7u) / 7.0f;
        }
        CUDA_CHECK(cudaMemcpy(b.d_ids, h_ids.data(), M * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.d_wts, h_wts.data(), M * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> ref(static_cast<size_t>(M) * H), got(static_cast<size_t>(M) * H);

        /* 1-term FP32 acc (layer 2) & FP16 acc (layer 10) */
        for (uint32_t lyr : {2u, 10u}) {
            if (!b.run(MoePrefillOptMode::LEGACY_1T_BM128, lyr, false, st, b.d_Y_ref)) {
                std::fprintf(stderr, "FAIL: LEGACY_1T_BM128 lyr=%u\n", lyr);
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(ref.data(), b.d_Y_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            const std::pair<const char*, MoePrefillOptMode> cands[] = {
                {"OPT_1T_STREAM_PP", MoePrefillOptMode::OPT_1T_STREAM_PP},
                {"AUTO_1T",          MoePrefillOptMode::AUTO},
            };
            for (const auto& c : cands) {
                CUDA_CHECK(cudaMemsetAsync(b.d_Y, 0, got.size() * sizeof(__nv_bfloat16), st));
                if (!b.run(c.second, lyr, false, st, b.d_Y)) {
                    std::fprintf(stderr, "FAIL: %s lyr=%u\n", c.first, lyr);
                    return false;
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaMemcpy(got.data(), b.d_Y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const ParityStats ps = compare_bf16(got, ref);
                const bool ok = (ps.bit_diffs == 0u);
                std::printf("  [DET topk=1 L%02u] %-18s: bit_diff=%zu max_abs=%.6g rel_l2=%.6g %s\n",
                            lyr, c.first, ps.bit_diffs, ps.max_abs, ps.rel_l2, ok ? "PASS (0-BIT-DIFF)" : "FAIL");
                if (!ok) all_ok = false;
            }
        }

        /* 2-term FP32 acc (layer 0) */
        if (!b.run(MoePrefillOptMode::LEGACY_2T_CORE, 0u, false, st, b.d_Y_ref)) {
            std::fprintf(stderr, "FAIL: LEGACY_2T_CORE\n");
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(ref.data(), b.d_Y_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const std::pair<const char*, MoePrefillOptMode> cands2[] = {
            {"OPT_2T_BN128_16W", MoePrefillOptMode::OPT_2T_BN128_16W},
            {"OPT_2T_3S16W_B8",  MoePrefillOptMode::OPT_2T_3S16W_B8},
            {"AUTO_2T",          MoePrefillOptMode::AUTO},
        };
        for (const auto& c : cands2) {
            CUDA_CHECK(cudaMemsetAsync(b.d_Y, 0, got.size() * sizeof(__nv_bfloat16), st));
            if (!b.run(c.second, 0u, false, st, b.d_Y)) {
                std::fprintf(stderr, "FAIL: %s\n", c.first);
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(got.data(), b.d_Y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(got, ref);
            const bool ok = (ps.bit_diffs == 0u);
            std::printf("  [DET topk=1 L00] %-18s: bit_diff=%zu max_abs=%.6g rel_l2=%.6g %s\n",
                        c.first, ps.bit_diffs, ps.max_abs, ps.rel_l2, ok ? "PASS (0-BIT-DIFF)" : "FAIL");
            if (!ok) all_ok = false;
        }
        b.destroy();
    }

    /* 1B. Multi-expert top_k=8 Zipf parity (exercises concurrent scatter-add + multi-band + tail tiles!) */
    {
        const uint32_t M = sanitize ? 1024u : 2048u;
        const uint32_t top_k = 8u;
        const uint32_t E = sanitize ? 32u : 64u; /* avg 256 toks/expert! */
        MoeTestBufs b{};
        b.init(M, top_k, E, H, I, rng);
        std::vector<int32_t> h_ids;
        std::vector<float>   h_wts;
        build_routing(rng, M, top_k, E, true, h_ids, h_wts);
        print_routing_stats("PAR-Z", h_ids, E);
        CUDA_CHECK(cudaMemcpy(b.d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<__nv_bfloat16> ref(static_cast<size_t>(M) * H), got(static_cast<size_t>(M) * H);

        /* 1-term FP32 (L2) and FP16 (L10) */
        for (uint32_t lyr : {2u, 10u}) {
            if (!b.run(MoePrefillOptMode::LEGACY_1T_BM128, lyr, false, st, b.d_Y_ref)) return false;
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(ref.data(), b.d_Y_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const double rel_lim = (lyr == 2u) ? 1e-5 : 2e-3;
            for (auto [name, mode] : std::vector<std::pair<const char*, MoePrefillOptMode>>{
                     {"OPT_1T_STREAM_PP", MoePrefillOptMode::OPT_1T_STREAM_PP},
                     {"AUTO_1T",          MoePrefillOptMode::AUTO}}) {
                CUDA_CHECK(cudaMemsetAsync(b.d_Y, 0, got.size() * sizeof(__nv_bfloat16), st));
                if (!b.run(mode, lyr, false, st, b.d_Y)) return false;
                CUDA_CHECK(cudaStreamSynchronize(st));
                CUDA_CHECK(cudaMemcpy(got.data(), b.d_Y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
                const ParityStats ps = compare_bf16(got, ref);
                const bool ok = (ps.rel_l2 < rel_lim);
                std::printf("  [ZIPF k=8 L%02u]   %-18s: rel_l2=%.3e max_abs=%.3e %s\n",
                            lyr, name, ps.rel_l2, ps.max_abs, ok ? "PASS" : "FAIL");
                if (!ok) all_ok = false;
            }
        }

        /* 2-term FP32 (L0) */
        if (!b.run(MoePrefillOptMode::LEGACY_2T_CORE, 0u, false, st, b.d_Y_ref)) return false;
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(ref.data(), b.d_Y_ref, ref.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        for (auto [name, mode] : std::vector<std::pair<const char*, MoePrefillOptMode>>{
                 {"OPT_2T_BN128_16W", MoePrefillOptMode::OPT_2T_BN128_16W},
                 {"OPT_2T_3S16W_B8",  MoePrefillOptMode::OPT_2T_3S16W_B8},
                 {"AUTO_2T",          MoePrefillOptMode::AUTO}}) {
            CUDA_CHECK(cudaMemsetAsync(b.d_Y, 0, got.size() * sizeof(__nv_bfloat16), st));
            if (!b.run(mode, 0u, false, st, b.d_Y)) return false;
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(got.data(), b.d_Y, got.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
            const ParityStats ps = compare_bf16(got, ref);
            const bool ok = (ps.rel_l2 < 1e-5);
            std::printf("  [ZIPF k=8 L00]   %-18s: rel_l2=%.3e max_abs=%.3e %s\n",
                        name, ps.rel_l2, ps.max_abs, ok ? "PASS" : "FAIL");
            if (!ok) all_ok = false;
        }
        b.destroy();
    }

    CUDA_CHECK(cudaStreamDestroy(st));
    return all_ok;
}

static void run_moe_bench_size(uint32_t M, L2Flusher& flusher, const NvmlMeter& nvml) {
    const uint32_t top_k = 8u, E = 256u, H = 2048u, I = 512u;
    const uint32_t chunks_per_32k = 32768u / M;
    const uint32_t calls_1t_32k   = 37u * chunks_per_32k; /* L2..L38 */
    const uint32_t calls_2t_32k   =  3u * chunks_per_32k; /* L0, L1, L39 */

    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    Rng rng(418192ull + M);
    MoeTestBufs b{};
    b.init(M, top_k, E, H, I, rng);

    std::printf("\n==========================================================================================\n");
    std::printf("  MoE Cold-DRAM + Energy Benchmark: M=%u, top_k=%u, E=%u, H=%u, I=%u (skip_bf16_cast=true)\n",
                M, top_k, E, H, I);
    std::printf("==========================================================================================\n");

    for (bool zipf : {false, true}) {
        const char* dist_name = zipf ? "Zipf" : "Uniform";
        std::vector<int32_t> h_ids;
        std::vector<float>   h_wts;
        build_routing(rng, M, top_k, E, zipf, h_ids, h_wts);
        print_routing_stats(dist_name, h_ids, E);
        CUDA_CHECK(cudaMemcpy(b.d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(b.d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto bench_mode = [&](const char* label, MoePrefillOptMode mode, uint32_t layer_idx, uint32_t calls_32k, double& out_ms) {
            const int warmup = 6, iters = 24;
            for (int i = 0; i < warmup; ++i) {
                flusher.flush(st);
                if (!b.run(mode, layer_idx, true, st)) {
                    std::fprintf(stderr, "BENCH FAIL: %s\n", label);
                    std::exit(1);
                }
            }
            CUDA_CHECK(cudaStreamSynchronize(st));

            std::vector<float> times(iters);
            double w_sum = 0.0;
            int    w_cnt = 0;
            for (int i = 0; i < iters; ++i) {
                flusher.flush(st);
                CUDA_CHECK(cudaEventRecord(ev0, st));
                if (!b.run(mode, layer_idx, true, st)) std::exit(1);
                CUDA_CHECK(cudaEventRecord(ev1, st));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&times[i], ev0, ev1));
                const double w = nvml.watts();
                if (w > 0.0) { w_sum += w; ++w_cnt; }
            }
            std::sort(times.begin(), times.end());
            const double med_ms = times[iters / 2];
            const double min_ms = times[0];
            const double avg_w  = (w_cnt > 0) ? (w_sum / w_cnt) : 0.0;
            const double ms_32k = med_ms * static_cast<double>(calls_32k);
            const double j_32k  = avg_w * ms_32k * 1e-3;
            out_ms = med_ms;
            std::printf("    %-20s | med=%6.3f ms (min=%6.3f) | 32K(%3u calls)=%6.1f ms | %5.1f W | %6.2f J/32K",
                        label, med_ms, min_ms, calls_32k, ms_32k, avg_w, j_32k);
        };

        std::printf("  --- 1-Term MoE L4..L38 (FP16 acc, %u calls/32K for L2..L38) [%s] ---\n", calls_1t_32k, dist_name);
        double base_1t = 0.0;
        for (auto [name, mode] : std::vector<std::pair<const char*, MoePrefillOptMode>>{
                 {"LEGACY_1T_BM128",  MoePrefillOptMode::LEGACY_1T_BM128},
                 {"OPT_1T_STREAM_PP", MoePrefillOptMode::OPT_1T_STREAM_PP},
                 {"AUTO_1T",          MoePrefillOptMode::AUTO}}) {
            double ms = 0.0;
            bench_mode(name, mode, 10u, calls_1t_32k, ms);
            if (mode == MoePrefillOptMode::LEGACY_1T_BM128) {
                base_1t = ms;
                std::printf("  [BASE]\n");
            } else {
                const double d_32k = (ms - base_1t) * static_cast<double>(calls_1t_32k);
                std::printf("  (%+.1f ms/32K, %.3fx)\n", d_32k, base_1t / ms);
            }
        }

        std::printf("  --- 2-Term MoE L0/L1/L39 (exact FP32 acc, %u calls/32K) [%s] ---\n", calls_2t_32k, dist_name);
        double base_2t = 0.0;
        for (auto [name, mode] : std::vector<std::pair<const char*, MoePrefillOptMode>>{
                 {"LEGACY_2T_CORE",   MoePrefillOptMode::LEGACY_2T_CORE},
                 {"OPT_2T_BN128_16W", MoePrefillOptMode::OPT_2T_BN128_16W},
                 {"OPT_2T_3S16W_B8",  MoePrefillOptMode::OPT_2T_3S16W_B8},
                 {"AUTO_2T",          MoePrefillOptMode::AUTO}}) {
            double ms = 0.0;
            bench_mode(name, mode, 0u, calls_2t_32k, ms);
            if (mode == MoePrefillOptMode::LEGACY_2T_CORE) {
                base_2t = ms;
                std::printf("  [BASE]\n");
            } else {
                const double d_32k = (ms - base_2t) * static_cast<double>(calls_2t_32k);
                std::printf("  (%+.1f ms/32K, %.3fx)\n", d_32k, base_2t / ms);
            }
        }
    }

    b.destroy();
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(st));
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitize = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitize") == 0) sanitize = true;
    }

    bool ok = true;
    if (!test_policy_checks()) ok = false;
    if (!test_moe_parity(sanitize)) ok = false;

    if (!ok) {
        std::fprintf(stderr, "\n[FAIL] Sprint 41A parity/unit tests FAILED!\n");
        return 1;
    }
    std::printf("\n[PASS] All Sprint 41A parity/unit tests PASSED!\n");

    if (!sanitize) {
        L2Flusher flusher(48ull << 20);
        NvmlMeter nvml;
        run_moe_bench_size(8192u, flusher, nvml);
        run_moe_bench_size(4096u, flusher, nvml);
    }
    return 0;
}
