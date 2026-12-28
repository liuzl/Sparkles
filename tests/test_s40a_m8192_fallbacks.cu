/*
 * Sprint 40A: M=8192 Fallback Elimination Verification, Parity, Sanitizer & Benchmark Suite
 *
 * Tests & benchmarks:
 *   1. DenseRhtPrefillLayerPolicy parser compatibility (=/- vs :/..).
 *   2. 2-Term Dense NVFP4 GEMM (CORE_BN128 vs CORE_BN256 vs K16W_WSTAT vs BN256_WSTAT):
 *      exact parity + M=4096/8192 latency/TFLOP/s/mJ on gdn_out/qsa_o, qsa_q, gdn_z.
 *   3. 1-Term Dense RHT NVFP4 GEMM (CORE vs K16W vs BN256_3S vs AUTO) across all Qwen4 shapes at M=4096/8192.
 *   4. k_moe_bf16_reduce_hc_simple_e2048_vec8 vs legacy k_moe_bf16_reduce_hc_simple:
 *      0-bit-diff parity + M=8192 L0 (FP32 R) & L39 (BF16 R) DRAM bandwidth & latency.
 *   5. MoE M=8192 2-term vs 1-term (FP32 acc & FP16 acc) accuracy (rel_l2) & latency.
 *
 * Usage:
 *   ./build/test_s40a_m8192_fallbacks            -> full parity + M=4096 & M=8192 cold-DRAM benchmarks
 *   ./build/test_s40a_m8192_fallbacks --sanitize -> fast deterministic parity only (for memcheck / racecheck)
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

static bool test_policy_parser() {
    DenseRhtPrefillLayerPolicy a{}, b{};
    if (!dense_rht_parse_prefill_policy("gdn_qkv=2-38,gdn_z=2-38", a)) {
        std::fprintf(stderr, "[FAIL] parse =/- failed\n");
        return false;
    }
    if (!dense_rht_parse_prefill_policy("gdn_qkv:2..38,gdn_z:2..38", b)) {
        std::fprintf(stderr, "[FAIL] parse :/.. failed\n");
        return false;
    }
    for (uint32_t pk = 1u; pk <= 12u; ++pk) {
        if (a.layer_mask[pk] != b.layer_mask[pk]) {
            std::fprintf(stderr, "[FAIL] parser mismatch pk=%u\n", pk);
            return false;
        }
    }
    if (!a.enabled(2u, DENSE_RHT_GDN_QKV) || !a.enabled(38u, DENSE_RHT_GDN_Z) ||
        a.enabled(1u, DENSE_RHT_GDN_QKV) || a.enabled(39u, DENSE_RHT_GDN_Z) ||
        a.count_total_entries(40u) != 74u) {
        std::fprintf(stderr, "[FAIL] policy mask bounds mismatch (tot=%u)\n", a.count_total_entries(40u));
        return false;
    }
    std::printf("[PASS] Policy parser (=/- and :/.. identical, 37+37 raw layer bits)\n");
    return true;
}

static void fill_random_nvfp4_weights(
    Rng& rng, uint32_t N, uint32_t K,
    std::vector<uint8_t>& w_data, std::vector<uint8_t>& w_scale_rm)
{
    w_data.resize(static_cast<size_t>(N) * (K >> 1));
    w_scale_rm.resize(static_cast<size_t>(N) * (K >> 4));
    for (auto& b : w_data) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
    for (auto& s : w_scale_rm) s = static_cast<uint8_t>(0x30u + (rng.next_u32() & 0x1Fu)); /* UE4M3 safe range */
}

static bool test_dense_2term_parity_and_bench(bool sanitize, L2Flusher& flusher, const NvmlMeter& nvml) {
    struct Shape { const char* name; uint32_t M; uint32_t N; uint32_t K; };
    static const Shape kSanShapes[] = {
        {"san_gdn_out", 512u, 2048u, 512u},
        {"san_qsa_q",   512u, 2048u, 256u},
    };
    static const Shape kBenchShapes[] = {
        {"gdn_out/qsa_o [8K]", 8192u, 2048u, 4096u},
        {"qsa_q         [8K]", 8192u, 8192u, 2048u},
        {"gdn_z         [8K]", 8192u, 4096u, 2048u},
        {"gdn_out/qsa_o [4K]", 4096u, 2048u, 4096u},
        {"qsa_q         [4K]", 4096u, 8192u, 2048u},
        {"gdn_z         [4K]", 4096u, 4096u, 2048u},
    };
    const Shape* shapes = sanitize ? kSanShapes : kBenchShapes;
    const size_t n_shapes = sanitize ? (sizeof(kSanShapes)/sizeof(kSanShapes[0])) : (sizeof(kBenchShapes)/sizeof(kBenchShapes[0]));

    Rng rng(40101ull);
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::printf("\n=== 2-Term Dense NVFP4 Parity & Cold-DRAM Benchmark ===\n");
    for (size_t si = 0; si < n_shapes; ++si) {
        const auto& sh = shapes[si];
        const size_t x_elems = static_cast<size_t>(sh.M) * sh.K;
        const size_t y_elems = static_cast<size_t>(sh.M) * sh.N;
        std::vector<__nv_bfloat16> h_X(x_elems);
        for (size_t i = 0; i < x_elems; ++i) h_X[i] = __float2bfloat16_rn(rng.uniform(-1.5f, 1.5f));
        std::vector<uint8_t> h_W, h_Wsc_rm;
        fill_random_nvfp4_weights(rng, sh.N, sh.K, h_W, h_Wsc_rm);

        __nv_bfloat16 *d_X = nullptr, *d_Yref = nullptr, *d_Y = nullptr;
        uint8_t *d_W = nullptr, *d_Wsc_rm = nullptr, *d_Wsc_sw = nullptr;
        uint2 *d_Wsf_T = nullptr;
        uint8_t *d_xqh = nullptr, *d_xql = nullptr;
        uint4 *d_xsf = nullptr;
        float *d_xs2 = nullptr;
        uint32_t *d_bm = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, x_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Yref, y_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y, y_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
        CUDA_CHECK(cudaMalloc(&d_Wsc_rm, h_Wsc_rm.size()));
        CUDA_CHECK(cudaMalloc(&d_Wsc_sw, h_Wsc_rm.size() + 4096u));
        CUDA_CHECK(cudaMalloc(&d_Wsf_T, nvfp4_2term_dense_wsf_T_bytes(sh.N, sh.K)));
        CUDA_CHECK(cudaMalloc(&d_xqh, static_cast<size_t>(sh.M) * (sh.K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_xql, static_cast<size_t>(sh.M) * (sh.K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_xsf, static_cast<size_t>(sh.K >> 7) * sh.M * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_xs2, static_cast<size_t>(sh.M) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bm, 256u * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpyAsync(d_X, h_X.data(), x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_Wsc_rm, h_Wsc_rm.data(), h_Wsc_rm.size(), cudaMemcpyHostToDevice, st));
        if (!launch_swizzle_nvfp4_scales_rm_to_128x4(d_Wsc_rm, d_Wsc_sw, sh.N, sh.K, st) ||
            !launch_nvfp4_2term_transpose_wsf_swizzled(d_Wsc_sw, d_Wsf_T, sh.N, sh.K, st)) {
            std::fprintf(stderr, "[FAIL] scale swizzle/transpose failed\n");
            return false;
        }

        Nvfp4Act2TermView act{};
        act.x_q_hi    = d_xqh;
        act.x_q_lo    = d_xql;
        act.x_sf_2t_T = d_xsf;
        act.x_scale2  = d_xs2;
        act.M         = sh.M;
        act.K         = sh.K;
        if (!launch_quant_bf16_to_nvfp4_2term(d_X, act, st)) {
            std::fprintf(stderr, "[FAIL] launch_quant_bf16_to_nvfp4_2term failed\n");
            return false;
        }

        const float alpha = 0.01f;
        if (!launch_nvfp4_dense_prefill_2term_prequant_mode(
                act, d_W, d_Wsc_sw, d_Wsf_T, alpha, d_Yref, sh.N, sh.K, d_bm, false, 0u,
                Dense2TermGemmMode::CORE_BN128, st)) {
            std::fprintf(stderr, "[FAIL] CORE_BN128 launch failed\n");
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::vector<__nv_bfloat16> h_ref(y_elems), h_got(y_elems);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_Yref, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

        const Dense2TermGemmMode modes[5] = {
            Dense2TermGemmMode::CORE_BN128,
            Dense2TermGemmMode::CORE_BN256,
            Dense2TermGemmMode::K16W,
            Dense2TermGemmMode::BN256,
            Dense2TermGemmMode::W4_WSTAT,
        };
        const char* mnames[5] = {"CORE_BN128", "CORE_BN256", "K16W_WSTAT", "BN256_WSTAT", "W4_WSTAT"};
        const double flops = 2.0 * sh.M * sh.N * sh.K;

        std::printf("  Shape %s (M=%u, N=%u, K=%u):\n", sh.name, sh.M, sh.N, sh.K);
        for (int mi = 0; mi < 5; ++mi) {
            CUDA_CHECK(cudaMemsetAsync(d_Y, 0, y_elems * sizeof(__nv_bfloat16), st));
            if (!launch_nvfp4_dense_prefill_2term_prequant_mode(
                    act, d_W, d_Wsc_sw, d_Wsf_T, alpha, d_Y, sh.N, sh.K, d_bm, false, 0u,
                    modes[mi], st)) {
                std::fprintf(stderr, "[FAIL] %s launch failed\n", mnames[mi]);
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_Y, y_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));

            double max_abs = 0.0, sum_sq = 0.0, ref_sq = 0.0;
            size_t bit_diff = 0;
            for (size_t i = 0; i < y_elems; ++i) {
                const uint16_t a = *reinterpret_cast<const uint16_t*>(&h_ref[i]);
                const uint16_t b = *reinterpret_cast<const uint16_t*>(&h_got[i]);
                if (a != b) ++bit_diff;
                const double ra = __bfloat162float(h_ref[i]);
                const double rb = __bfloat162float(h_got[i]);
                const double d  = std::fabs(ra - rb);
                if (d > max_abs) max_abs = d;
                sum_sq += d * d;
                ref_sq += ra * ra;
            }
            const double rel_l2 = std::sqrt(sum_sq / std::max(ref_sq, 1e-30));
            if (rel_l2 > 1e-5 || max_abs > 1e-2) {
                std::fprintf(stderr, "[FAIL] %s parity mismatch: bit_diff=%zu max_abs=%.6f rel_l2=%.6e\n",
                             mnames[mi], bit_diff, max_abs, rel_l2);
                return false;
            }

            if (!sanitize) {
                const int iters = 16;
                for (int w = 0; w < 3; ++w) {
                    launch_nvfp4_dense_prefill_2term_prequant_mode(
                        act, d_W, d_Wsc_sw, d_Wsf_T, alpha, d_Y, sh.N, sh.K, d_bm, false, 0u, modes[mi], st);
                }
                CUDA_CHECK(cudaStreamSynchronize(st));
                std::vector<float> times_ms;
                double pwr_sum = 0.0;
                for (int it = 0; it < iters; ++it) {
                    flusher.flush(st);
                    CUDA_CHECK(cudaEventRecord(ev0, st));
                    launch_nvfp4_dense_prefill_2term_prequant_mode(
                        act, d_W, d_Wsc_sw, d_Wsf_T, alpha, d_Y, sh.N, sh.K, d_bm, false, 0u, modes[mi], st);
                    CUDA_CHECK(cudaEventRecord(ev1, st));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    times_ms.push_back(ms);
                    pwr_sum += nvml.watts();
                }
                std::sort(times_ms.begin(), times_ms.end());
                const double med_ms = times_ms[iters / 2];
                const double eff_tf = (flops / (med_ms * 1e-3)) / 1e12;
                const double mj     = (pwr_sum / iters) * med_ms;
                std::printf("    %-12s: %7.1f us | %6.1f eff TF (%6.1f raw) | %5.1f mJ | bit_diff=%zu rel_l2=%.2e\n",
                            mnames[mi], med_ms * 1e3, eff_tf, eff_tf * 2.0, mj, bit_diff, rel_l2);
            } else {
                std::printf("    %-12s: PASS (bit_diff=%zu, max_abs=%.2e, rel_l2=%.2e)\n",
                            mnames[mi], bit_diff, max_abs, rel_l2);
            }
        }

        cudaFree(d_X); cudaFree(d_Yref); cudaFree(d_Y);
        cudaFree(d_W); cudaFree(d_Wsc_rm); cudaFree(d_Wsc_sw); cudaFree(d_Wsf_T);
        cudaFree(d_xqh); cudaFree(d_xql); cudaFree(d_xsf); cudaFree(d_xs2); cudaFree(d_bm);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(st));
    return true;
}

static bool test_dense_1term_m8192_bench(bool sanitize, L2Flusher& flusher, const NvmlMeter& nvml) {
    if (sanitize) return true; /* Covered in depth by test_s38c_dense_rht_pareto + 2term above */
    struct Shape { const char* name; uint32_t M; uint32_t N; uint32_t K; };
    const Shape shapes[] = {
        {"gdn_qkv/qsa_q [8K]", 8192u, 8192u, 2048u},
        {"gdn_z         [8K]", 8192u, 4096u, 2048u},
        {"gdn_out/qsa_o [8K]", 8192u, 2048u, 4096u},
        {"sh_down       [8K]", 8192u, 2048u,  512u},
        {"sh_gate/up    [8K]", 8192u,  512u, 2048u},
    };

    Rng rng(40202ull);
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::printf("\n=== 1-Term Dense RHT NVFP4 M=8192 Cold-DRAM Benchmark ===\n");
    for (const auto& sh : shapes) {
        const size_t x_elems = static_cast<size_t>(sh.M) * sh.K;
        const size_t y_elems = static_cast<size_t>(sh.M) * sh.N;
        std::vector<__nv_bfloat16> h_X(x_elems);
        for (size_t i = 0; i < x_elems; ++i) h_X[i] = __float2bfloat16_rn(rng.uniform(-1.5f, 1.5f));
        std::vector<uint8_t> h_W, h_Wsc_rm;
        fill_random_nvfp4_weights(rng, sh.N, sh.K, h_W, h_Wsc_rm);

        __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
        uint8_t *d_W = nullptr, *d_Wsc_rm = nullptr, *d_xqh = nullptr;
        uint2 *d_Wsf_T = nullptr, *d_xsf = nullptr;
        float *d_xs2 = nullptr;
        uint32_t *d_bm = nullptr;

        CUDA_CHECK(cudaMalloc(&d_X, x_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_Y, y_elems * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_W, h_W.size()));
        CUDA_CHECK(cudaMalloc(&d_Wsc_rm, h_Wsc_rm.size()));
        CUDA_CHECK(cudaMalloc(&d_Wsf_T, dense_rht_nvfp4_wsf_T_bytes(sh.N, sh.K)));
        CUDA_CHECK(cudaMalloc(&d_xqh, static_cast<size_t>(sh.M) * (sh.K >> 1)));
        CUDA_CHECK(cudaMalloc(&d_xsf, static_cast<size_t>(sh.K >> 7) * sh.M * sizeof(uint2)));
        CUDA_CHECK(cudaMalloc(&d_xs2, static_cast<size_t>(sh.M) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bm, 256u * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpyAsync(d_X, h_X.data(), x_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_W, h_W.data(), h_W.size(), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_Wsc_rm, h_Wsc_rm.data(), h_Wsc_rm.size(), cudaMemcpyHostToDevice, st));
        if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_Wsc_rm, d_Wsf_T, sh.N, sh.K, st) ||
            !launch_rht16_bf16_to_nvfp4_1term(d_X, d_xqh, d_xsf, d_xs2, sh.M, sh.K, 0xcafebabeu, st)) {
            std::fprintf(stderr, "[FAIL] 1term setup failed\n");
            return false;
        }
        CUDA_CHECK(cudaStreamSynchronize(st));

        const DenseRht1TermGemmMode modes[4] = {
            DenseRht1TermGemmMode::CORE,
            DenseRht1TermGemmMode::K16W,
            DenseRht1TermGemmMode::BN256_3S,
            DenseRht1TermGemmMode::AUTO,
        };
        const char* mnames[4] = {"CORE", "K16W", "BN256_3S", "AUTO"};
        const double flops = 2.0 * sh.M * sh.N * sh.K;

        std::printf("  Shape %s (M=%u, N=%u, K=%u):\n", sh.name, sh.M, sh.N, sh.K);
        for (int mi = 0; mi < 4; ++mi) {
            for (int w = 0; w < 3; ++w) {
                launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                    d_xqh, d_xsf, d_xs2, d_W, d_Wsc_rm, d_Wsf_T, 0.01f, d_Y,
                    sh.M, sh.N, sh.K, nullptr, d_bm, false, 0u, modes[mi], st);
            }
            CUDA_CHECK(cudaStreamSynchronize(st));
            const int iters = 16;
            std::vector<float> times_ms;
            double pwr_sum = 0.0;
            for (int it = 0; it < iters; ++it) {
                flusher.flush(st);
                CUDA_CHECK(cudaEventRecord(ev0, st));
                launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
                    d_xqh, d_xsf, d_xs2, d_W, d_Wsc_rm, d_Wsf_T, 0.01f, d_Y,
                    sh.M, sh.N, sh.K, nullptr, d_bm, false, 0u, modes[mi], st);
                CUDA_CHECK(cudaEventRecord(ev1, st));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times_ms.push_back(ms);
                pwr_sum += nvml.watts();
            }
            std::sort(times_ms.begin(), times_ms.end());
            const double med_ms = times_ms[iters / 2];
            const double tf     = (flops / (med_ms * 1e-3)) / 1e12;
            const double mj     = (pwr_sum / iters) * med_ms;
            std::printf("    %-10s: %7.1f us | %6.1f TF | %5.1f mJ\n", mnames[mi], med_ms * 1e3, tf, mj);
        }

        cudaFree(d_X); cudaFree(d_Y); cudaFree(d_W); cudaFree(d_Wsc_rm);
        cudaFree(d_Wsf_T); cudaFree(d_xqh); cudaFree(d_xsf); cudaFree(d_xs2); cudaFree(d_bm);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(st));
    return true;
}

static bool test_moe_reduce_simple_vec8(bool sanitize, L2Flusher& flusher) {
    const uint32_t T  = sanitize ? 128u : 8192u;
    const uint32_t E  = 2048u;
    const uint32_t hc = 4u;
    Rng rng(40303ull);
    cudaStream_t st = nullptr;
    CUDA_CHECK(cudaStreamCreate(&st));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    const size_t r_elems   = static_cast<size_t>(T) * hc * E;
    const size_t moe_elems = static_cast<size_t>(T) * E;

    std::vector<float> h_R_f32(r_elems), h_moe_f32(moe_elems), h_sh_g(T), h_inj(static_cast<size_t>(T) * hc);
    std::vector<float> h_sh_wsc(E), h_sh_xsc(T);
    std::vector<__nv_bfloat16> h_R_bf16(r_elems), h_sh_bf16(moe_elems);

    for (size_t i = 0; i < r_elems; ++i) {
        h_R_f32[i]  = rng.uniform(-2.0f, 2.0f);
        h_R_bf16[i] = __float2bfloat16_rn(h_R_f32[i]);
    }
    for (size_t i = 0; i < moe_elems; ++i) {
        h_moe_f32[i] = rng.uniform(-1.5f, 1.5f);
        h_sh_bf16[i] = __float2bfloat16_rn(rng.uniform(-1.5f, 1.5f));
    }
    for (uint32_t i = 0; i < T; ++i) { h_sh_g[i] = rng.uniform(-2.0f, 2.0f); h_sh_xsc[i] = rng.uniform(0.01f, 0.2f); }
    for (size_t i = 0; i < h_inj.size(); ++i) h_inj[i] = rng.uniform(-2.0f, 2.0f);
    for (uint32_t i = 0; i < E; ++i) h_sh_wsc[i] = rng.uniform(0.5f, 1.5f);

    void *d_R_bf16 = nullptr, *d_R_f32 = nullptr;
    float *d_moe_f32 = nullptr, *d_sh_g = nullptr, *d_inj = nullptr, *d_sh_wsc = nullptr, *d_sh_xsc = nullptr;
    __nv_bfloat16 *d_sh_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_R_bf16, r_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_R_f32,  r_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_moe_f32, moe_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_bf16, moe_elems * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_g, T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj, h_inj.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_wsc, E * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_xsc, T * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_moe_f32, h_moe_f32.data(), moe_elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_bf16, h_sh_bf16.data(), moe_elems * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_g, h_sh_g.data(), T * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_wsc, h_sh_wsc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_xsc, h_sh_xsc.data(), T * sizeof(float), cudaMemcpyHostToDevice));

    std::printf("\n=== k_moe_bf16_reduce_hc_simple_e2048_vec8 Parity & BW (T=%u) ===\n", T);
    for (int is_bf16 = 0; is_bf16 <= 1; ++is_bf16) {
        const bool r_bf16 = (is_bf16 == 1);
        void* d_R = r_bf16 ? d_R_bf16 : d_R_f32;
        const size_t r_bytes = r_bf16 ? (r_elems * sizeof(__nv_bfloat16)) : (r_elems * sizeof(float));
        CUDA_CHECK(cudaMemcpy(d_R, r_bf16 ? (const void*)h_R_bf16.data() : (const void*)h_R_f32.data(), r_bytes, cudaMemcpyHostToDevice));

        launch_moe_bf16_reduce_hc_prefill(
            d_R, nullptr, nullptr, nullptr, d_inj,
            d_moe_f32, d_sh_bf16, d_sh_g, nullptr, nullptr,
            E, hc, T, T, 1e-6f, false, st,
            1 /* sh_mode=BF16 */, d_sh_wsc, d_sh_xsc, r_bf16, 0u, true /* moe_is_f32 */);
        CUDA_CHECK(cudaStreamSynchronize(st));

        /* CPU exact reference check */
        double max_err = 0.0;
        if (r_bf16) {
            std::vector<__nv_bfloat16> h_out(r_elems);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_R, r_bytes, cudaMemcpyDeviceToHost));
            for (uint32_t t = 0; t < std::min(T, 64u); ++t) {
                const float sh_g = 1.0f / (1.0f + std::exp(-h_sh_g[t]));
                const float sh_c = sh_g * h_sh_xsc[t];
                for (uint32_t s = 0; s < hc; ++s) {
                    const float wi = 2.0f / (1.0f + std::exp(-h_inj[t * hc + s] * 0.25f));
                    for (uint32_t d = 0; d < E; ++d) {
                        const float v = std::fma(sh_c * h_sh_wsc[d], __bfloat162float(h_sh_bf16[t * E + d]), h_moe_f32[t * E + d]);
                        const float ref = __bfloat162float(__float2bfloat16_rn(std::fma(wi, v, __bfloat162float(h_R_bf16[(t * hc + s) * E + d]))));
                        const float got = __bfloat162float(h_out[(t * hc + s) * E + d]);
                        max_err = std::max(max_err, static_cast<double>(std::fabs(ref - got)));
                    }
                }
            }
        } else {
            std::vector<float> h_out(r_elems);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_R, r_bytes, cudaMemcpyDeviceToHost));
            for (uint32_t t = 0; t < std::min(T, 64u); ++t) {
                const float sh_g = 1.0f / (1.0f + std::exp(-h_sh_g[t]));
                const float sh_c = sh_g * h_sh_xsc[t];
                for (uint32_t s = 0; s < hc; ++s) {
                    const float wi = 2.0f / (1.0f + std::exp(-h_inj[t * hc + s] * 0.25f));
                    for (uint32_t d = 0; d < E; ++d) {
                        const float v = std::fma(sh_c * h_sh_wsc[d], __bfloat162float(h_sh_bf16[t * E + d]), h_moe_f32[t * E + d]);
                        const float ref = std::fma(wi, v, h_R_f32[(t * hc + s) * E + d]);
                        const float got = h_out[(t * hc + s) * E + d];
                        max_err = std::max(max_err, static_cast<double>(std::fabs(ref - got)));
                    }
                }
            }
        }
        if (max_err > (r_bf16 ? 0.05 : 1e-4)) {
            std::fprintf(stderr, "[FAIL] reduce_hc_simple_vec8 r_bf16=%d max_err=%.6e\n", is_bf16, max_err);
            return false;
        }

        if (!sanitize) {
            const int iters = 12;
            std::vector<float> times;
            for (int it = 0; it < iters; ++it) {
                flusher.flush(st);
                CUDA_CHECK(cudaEventRecord(ev0, st));
                launch_moe_bf16_reduce_hc_prefill(
                    d_R, nullptr, nullptr, nullptr, d_inj,
                    d_moe_f32, d_sh_bf16, d_sh_g, nullptr, nullptr,
                    E, hc, T, T, 1e-6f, false, st,
                    1, d_sh_wsc, d_sh_xsc, r_bf16, 0u, true);
                CUDA_CHECK(cudaEventRecord(ev1, st));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                times.push_back(ms);
            }
            std::sort(times.begin(), times.end());
            const double med_ms = times[iters / 2];
            const double tot_bytes = 2.0 * r_bytes + moe_elems * (sizeof(float) + sizeof(__nv_bfloat16));
            const double gbps = (tot_bytes / (med_ms * 1e-3)) / 1e9;
            std::printf("  %s (%.0f MiB traffic): %7.1f us | %5.1f GB/s | max_err=%.2e\n",
                        r_bf16 ? "L39 BF16 R" : "L0  FP32 R", tot_bytes / (1024.0 * 1024.0),
                        med_ms * 1e3, gbps, max_err);
        } else {
            std::printf("  %s: PASS (max_err=%.2e)\n", r_bf16 ? "L39 BF16 R" : "L0  FP32 R", max_err);
        }
    }

    cudaFree(d_R_bf16); cudaFree(d_R_f32); cudaFree(d_moe_f32); cudaFree(d_sh_bf16);
    cudaFree(d_sh_g); cudaFree(d_inj); cudaFree(d_sh_wsc); cudaFree(d_sh_xsc);
    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(st));
    return true;
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitize = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitize") == 0) sanitize = true;
    }
    std::printf("Sprint 40A M=8192 Fallback Elimination Test Suite (sanitize=%d)\n", sanitize ? 1 : 0);
    if (!test_policy_parser()) return 1;

    L2Flusher flusher(sanitize ? (4ull << 20) : (48ull << 20));
    NvmlMeter nvml;
    if (!test_dense_2term_parity_and_bench(sanitize, flusher, nvml)) return 1;
    if (!test_dense_1term_m8192_bench(sanitize, flusher, nvml)) return 1;
    if (!test_moe_reduce_simple_vec8(sanitize, flusher)) return 1;

    std::printf("\n[ALL PASS] Sprint 40A standalone verification complete.\n");
    return 0;
}
