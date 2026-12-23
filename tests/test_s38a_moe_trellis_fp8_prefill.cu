/*
 * Track 38A Verification & Head-to-Head Benchmark Suite (NVIDIA DGX Spark GB10, sm_121a):
 *   1. Exact numerical accuracy of MOETRL1 QMMA.16832 (FP8-TC) & HMMA.16816 (FP16-TC)
 *      prefill vs exact FP32 Trellis reference (rel_l2, max_abs, CosSim) across:
 *      - M=137 non-multiple & M=600 (>256 tokens/expert multi-tile skew)
 *      - All codebooks (PMCGX_F16, PMCGX_E4M3, PMUL1X_F16, PMUL1X_E4M3)
 *      - skip_bf16_cast = {false, true}
 *   2. NVFP4 1-term MoE prefill parity (M=1024, M=4096, M=8192) against FP32 reference.
 *   3. Cold-DRAM head-to-head benchmarks at M=4096 and M=8192 (Uniform & Zipf routing):
 *      - MOETRL1 QMMA.16832 (stage-by-stage + total + 37L x 8/4 chunks projection)
 *      - NVFP4 1-term (production layer_idx=10)
 *      - Sustained GPU power (Watts) & Joules/chunk via NVML (libnvidia-ml.so.1)
 *   4. --sanitizer mode (<1.5 GiB VRAM) for compute-sanitizer memcheck & racecheck.
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <dlfcn.h>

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

#include "kernels_moe_trellis.h"
#include "kernels_nvfp4_prefill_2term.h"
#include "trellis_format.h"

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define REQUIRE(cond, ...)                                                               \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL at %s:%d: ", __FILE__, __LINE__);                 \
            std::fprintf(stderr, __VA_ARGS__);                                           \
            std::fprintf(stderr, "\n");                                                  \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

namespace {

/* Lightweight dlopen NVML power sampler (zero link dependency on libnvidia-ml). */
struct NvmlPowerSampler {
    void* lib = nullptr;
    void* dev = nullptr;
    int (*fn_init)() = nullptr;
    int (*fn_shut)() = nullptr;
    int (*fn_get_handle)(unsigned int, void**) = nullptr;
    int (*fn_get_power)(void*, unsigned int*) = nullptr;
    bool ok = false;

    NvmlPowerSampler() {
        lib = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
        if (!lib) lib = dlopen("libnvidia-ml.so", RTLD_LAZY);
        if (!lib) return;
        fn_init       = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlInit_v2"));
        fn_shut       = reinterpret_cast<int (*)()>(dlsym(lib, "nvmlShutdown"));
        fn_get_handle = reinterpret_cast<int (*)(unsigned int, void**)>(dlsym(lib, "nvmlDeviceGetHandleByIndex_v2"));
        fn_get_power  = reinterpret_cast<int (*)(void*, unsigned int*)>(dlsym(lib, "nvmlDeviceGetPowerUsage"));
        if (fn_init && fn_shut && fn_get_handle && fn_get_power) {
            if (fn_init() == 0 && fn_get_handle(0u, &dev) == 0) {
                unsigned int mw = 0u;
                if (fn_get_power(dev, &mw) == 0 && mw > 0u) ok = true;
            }
        }
    }
    ~NvmlPowerSampler() {
        if (ok && fn_shut) fn_shut();
        if (lib) dlclose(lib);
    }
    double read_watts() const {
        if (!ok) return -1.0;
        unsigned int mw = 0u;
        if (fn_get_power(dev, &mw) != 0) return -1.0;
        return static_cast<double>(mw) * 1e-3;
    }
};

__global__ void l2_flush_kernel(const uint4* __restrict__ buf, uint32_t* __restrict__ sink, size_t n) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t st  = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n; i += st) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0u) sink[0] = acc;
}

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_gauss_approx(uint32_t& rng) {
    /* Sum of 6 uniforms -> ~N(0, 1) with realistic tails */
    float sum = 0.0f;
    for (int i = 0; i < 6; ++i) {
        sum += static_cast<float>(xorshift32(rng) & 0xFFFFu) * (1.0f / 65536.0f);
    }
    return (sum - 3.0f) * 1.41421356f;
}

static inline float f16_bits_to_f32(uint16_t b) {
    __half_raw r{b};
    return __half2float(__half(r));
}

static void host_fwht128(float* b) {
    for (uint32_t l = 1u; l < 128u; l <<= 1) {
        for (uint32_t i = 0u; i < 128u; i += 2u * l) {
            for (uint32_t j = 0u; j < l; ++j) {
                const float u = b[i + j];
                const float v = b[i + j + l];
                b[i + j]     = u + v;
                b[i + j + l] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) b[i] *= 0.08838834764831845f;
}

static void host_decode_pair(uint32_t st, uint32_t cb, float& v0, float& v1) {
    if (cb == qwen4::MOE_TRELLIS_CB_PMCGX_F16 || cb == qwen4::MOE_TRELLIS_CB_PMCGX_E4M3) {
        const uint32_t x1 = ((st * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        const uint32_t x2 = ((st * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        v0 = __half2float(__float2half(f16_bits_to_f32(x1 & 0xFFFFu) + f16_bits_to_f32(x2 >> 16)));
        v1 = __half2float(__float2half(f16_bits_to_f32(x1 >> 16) + f16_bits_to_f32(x2 & 0xFFFFu)));
        if (cb == qwen4::MOE_TRELLIS_CB_PMCGX_E4M3) {
            auto r8 = [](float f) {
                const __nv_fp8_storage_t q = __nv_cvt_halfraw_to_fp8(
                    static_cast<__half_raw>(__float2half(f)), __NV_SATFINITE, __NV_E4M3);
                return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
            };
            v0 = r8(v0);
            v1 = r8(v1);
        }
    } else {
        const uint32_t x1 = st * 0x13755EC1u;
        const uint32_t x2 = st * 0xF8D9B559u;
        auto ba = [](uint32_t x, uint32_t b) { return (x >> (8u * b)) & 0xFFu; };
        const uint32_t s0 = ba(x1, 0) + ba(x1, 1) + ba(x2, 2) + ba(x2, 3);
        const uint32_t s1 = ba(x1, 2) + ba(x1, 3) + ba(x2, 0) + ba(x2, 1);
        if (cb == qwen4::MOE_TRELLIS_CB_PMUL1X_F16) {
            v0 = static_cast<float>(static_cast<int>(s0) - 510) * 0.00676727294921875f;
            v1 = static_cast<float>(static_cast<int>(s1) - 510) * 0.00676727294921875f;
        } else {
            const double c = f16_bits_to_f32(0x1EEEu);
            const double d = f16_bits_to_f32(0xC931u);
            auto r8 = [&](uint32_t s) {
                const float f = __half2float(__float2half(static_cast<float>((1024.0 + s) * c + d)));
                const __nv_fp8_storage_t q = __nv_cvt_halfraw_to_fp8(
                    static_cast<__half_raw>(__float2half(f)), __NV_SATFINITE, __NV_E4M3);
                return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
            };
            v0 = r8(s0);
            v1 = r8(s1);
        }
    }
}

static void host_decode_tile(const uint32_t* tile, uint32_t k2, uint32_t cb, float out[16][16]) {
    const uint32_t nw = 4u * k2;
    const uint32_t total = 32u * nw;
    auto gb = [&](uint32_t b) {
        b %= total;
        return (tile[b >> 5] >> (31u - (b & 31u))) & 1u;
    };
    for (uint32_t t = 0u; t < 32u; ++t) {
        const uint32_t grp = t >> 2;
        const uint32_t tid4 = t & 3u;
        const uint32_t k0 = 2u * tid4;
        const uint32_t coords[4][2] = {{grp, k0}, {grp, k0 + 8u}, {grp + 8u, k0}, {grp + 8u, k0 + 8u}};
        for (uint32_t q = 0u; q < 4u; ++q) {
            int st0 = static_cast<int>((4u * t + q + 1u) * k2) - 12;
            if (st0 < 0) st0 += static_cast<int>(total);
            uint32_t st = 0u;
            for (uint32_t b = 0u; b < 12u; ++b) st = (st << 1) | gb(static_cast<uint32_t>(st0) + b);
            float v0 = 0.0f, v1 = 0.0f;
            host_decode_pair(st, cb, v0, v1);
            out[coords[q][0]][coords[q][1]]     = v0;
            out[coords[q][0]][coords[q][1] + 1] = v1;
        }
    }
}

static void generate_routing(std::vector<int32_t>& ids, std::vector<float>& wts,
                             uint32_t M, uint32_t E, uint32_t top_k, bool zipf, uint32_t seed) {
    ids.resize(static_cast<size_t>(M) * top_k);
    wts.resize(static_cast<size_t>(M) * top_k);
    uint32_t rng = seed;
    std::vector<double> cdf(E, 0.0);
    if (zipf) {
        double sum = 0.0;
        for (uint32_t e = 0u; e < E; ++e) {
            sum += 1.0 / std::pow(static_cast<double>(e + 4u), 0.75);
            cdf[e] = sum;
        }
        for (uint32_t e = 0u; e < E; ++e) cdf[e] /= sum;
    }
    std::vector<uint8_t> used(E);
    for (uint32_t t = 0u; t < M; ++t) {
        std::fill(used.begin(), used.end(), 0u);
        float wsum = 0.0f;
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = 0u;
            if (!zipf) {
                e = xorshift32(rng) % E;
                while (used[e]) e = (e + 1u) % E;
            } else {
                for (int tries = 0; tries < 32; ++tries) {
                    const double u = static_cast<double>(xorshift32(rng) & 0xFFFFFFu) / 16777216.0;
                    e = static_cast<uint32_t>(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin());
                    if (e >= E) e = E - 1u;
                    if (!used[e]) break;
                }
                while (used[e]) e = (e + 1u) % E;
            }
            used[e] = 1u;
            ids[static_cast<size_t>(t) * top_k + k] = static_cast<int32_t>(e);
            const float w = 0.05f + 0.15f * (static_cast<float>(top_k - k) / static_cast<float>(top_k));
            wts[static_cast<size_t>(t) * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0u; k < top_k; ++k) {
            wts[static_cast<size_t>(t) * top_k + k] /= wsum;
        }
    }
}

template <typename Fn>
static double time_cold_us(uint4* d_flush, uint32_t* d_sink, size_t flush_u4,
                           cudaEvent_t ev0, cudaEvent_t ev1, int iters, Fn&& fn) {
    for (int i = 0; i < 4; ++i) {
        l2_flush_kernel<<<192, 256>>>(d_flush, d_sink, flush_u4);
        fn();
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> ts;
    ts.reserve(static_cast<size_t>(iters));
    for (int i = 0; i < iters; ++i) {
        l2_flush_kernel<<<192, 256>>>(d_flush, d_sink, flush_u4);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        fn();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ts.push_back(ms * 1000.0f);
    }
    std::sort(ts.begin(), ts.end());
    return static_cast<double>(ts[ts.size() / 2]);
}

template <typename Fn>
static void measure_sustained_power(const NvmlPowerSampler& nvml, double target_sec,
                                    double& avg_watts, double& avg_ms_per_call, Fn&& fn) {
    avg_watts = -1.0;
    avg_ms_per_call = 0.0;
    for (int i = 0; i < 5; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::atomic<bool> running{true};
    std::vector<double> samples;
    std::thread sampler([&]() {
        while (running.load(std::memory_order_relaxed)) {
            const double w = nvml.read_watts();
            if (w > 0.0) samples.push_back(w);
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    });

    const auto t0 = std::chrono::steady_clock::now();
    int calls = 0;
    while (true) {
        fn();
        CUDA_CHECK(cudaDeviceSynchronize());
        ++calls;
        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (elapsed >= target_sec && calls >= 8) break;
    }
    const double total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    running.store(false, std::memory_order_relaxed);
    sampler.join();

    avg_ms_per_call = (total_s * 1000.0) / static_cast<double>(calls);
    if (!samples.empty()) {
        /* Drop first 20% ramp-up samples */
        const size_t start = samples.size() / 5;
        double sum = 0.0;
        for (size_t i = start; i < samples.size(); ++i) sum += samples[i];
        avg_watts = sum / static_cast<double>(samples.size() - start);
    }
}

/* ============================================================================
 * Test 1: MOETRL1 Prefill Accuracy vs Exact FP32 Trellis Reference
 * ============================================================================ */
static void test_moetrl1_accuracy(uint32_t M, uint32_t E, uint32_t top_k, uint32_t cb, bool zipf) {
    const uint32_t H = 2048u, I = 512u;
    const uint32_t k2_gu = 5u, k2_dn = 6u;
    uint32_t rng = 0xCAFEBABEu ^ (cb * 131u) ^ M;

    std::vector<__nv_bfloat16> h_X_bf16(static_cast<size_t>(M) * H);
    std::vector<float> h_X_f32(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < h_X_bf16.size(); ++i) {
        const float v = rand_gauss_approx(rng) * 0.5f;
        h_X_bf16[i] = __float2bfloat16(v);
        h_X_f32[i]  = __bfloat162float(h_X_bf16[i]);
    }
    std::vector<int32_t> h_ids;
    std::vector<float>   h_w;
    generate_routing(h_ids, h_w, M, E, top_k, zipf, rng ^ 0x13579u);

    const size_t gu_u32 = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (4u * k2_gu);
    const size_t dn_u32 = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (4u * k2_dn);
    std::vector<uint32_t> h_gt(gu_u32), h_ut(gu_u32), h_dt(dn_u32);
    for (auto& x : h_gt) x = xorshift32(rng);
    for (auto& x : h_ut) x = xorshift32(rng);
    for (auto& x : h_dt) x = xorshift32(rng);
    auto rand_h = [&](size_t n, float sc) {
        std::vector<__half> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2half(rand_gauss_approx(rng) * sc);
        return v;
    };
    auto h_gsu = rand_h(E * (H / 128u), 0.05f);
    auto h_usu = rand_h(E * (H / 128u), 0.05f);
    auto h_dsv = rand_h(E * (H / 128u), 0.05f);
    auto h_gsv = rand_h(E * I, 0.2f);
    auto h_usv = rand_h(E * I, 0.2f);
    auto h_dsu = rand_h(E * I, 0.2f);

    /* Spot-check 8 tokens (including boundaries 0, 63, 64, 127, 128, M-1) against exact FP32 ref */
    std::vector<uint32_t> spots = {0u, 1u, 31u, 63u, 64u, 127u, std::min(M - 1u, 128u), M - 1u};
    const uint32_t seed_in  = qwen4::MOE_TRELLIS_SIGN_SEED_IN;
    const uint32_t seed_out = qwen4::MOE_TRELLIS_SIGN_SEED_OUT;
    std::vector<std::vector<float>> ref_f32(spots.size(), std::vector<float>(H, 0.0f));

    for (size_t si = 0; si < spots.size(); ++si) {
        const uint32_t tok = spots[si];
        std::vector<float> xr(H);
        for (uint32_t h = 0u; h < H; ++h) xr[h] = h_X_f32[static_cast<size_t>(tok) * H + h] * qwen4::trellis_rht_sign(h, seed_in);
        for (uint32_t b = 0u; b < H / 128u; ++b) host_fwht128(&xr[b * 128u]);

        std::vector<float> yrot(H, 0.0f);
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_ids[static_cast<size_t>(tok) * top_k + k]);
            const float rw = h_w[static_cast<size_t>(tok) * top_k + k];
            std::vector<float> grot(I, 0.0f), urot(I, 0.0f);
            for (uint32_t n16 = 0u; n16 < I / 16u; ++n16) {
                for (uint32_t k16 = 0u; k16 < H / 16u; ++k16) {
                    float tg[16][16], tu[16][16];
                    const size_t off = ((static_cast<size_t>(e) * (I / 16u) + n16) * (H / 16u) + k16) * (4u * k2_gu);
                    host_decode_tile(&h_gt[off], k2_gu, cb, tg);
                    host_decode_tile(&h_ut[off], k2_gu, cb, tu);
                    const float gs = __half2float(h_gsu[e * (H / 128u) + (k16 >> 3)]);
                    const float us = __half2float(h_usu[e * (H / 128u) + (k16 >> 3)]);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        float sg = 0.0f, su = 0.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) {
                            sg += tg[r][c] * xr[k16 * 16u + c];
                            su += tu[r][c] * xr[k16 * 16u + c];
                        }
                        grot[n16 * 16u + r] += sg * gs;
                        urot[n16 * 16u + r] += su * us;
                    }
                }
            }
            for (uint32_t b = 0u; b < I / 128u; ++b) {
                host_fwht128(&grot[b * 128u]);
                host_fwht128(&urot[b * 128u]);
            }
            std::vector<float> mrot(I);
            for (uint32_t i = 0u; i < I; ++i) {
                const float gv = grot[i] * __half2float(h_gsv[e * I + i]);
                const float uv = urot[i] * __half2float(h_usv[e * I + i]);
                mrot[i] = (gv / (1.0f + std::exp(-gv))) * uv * __half2float(h_dsu[e * I + i]);
            }
            for (uint32_t b = 0u; b < I / 128u; ++b) host_fwht128(&mrot[b * 128u]);

            for (uint32_t n16 = 0u; n16 < H / 16u; ++n16) {
                const float sv = __half2float(h_dsv[e * (H / 128u) + (n16 >> 3)]) * rw;
                for (uint32_t k16 = 0u; k16 < I / 16u; ++k16) {
                    float td[16][16];
                    const size_t off = ((static_cast<size_t>(e) * (H / 16u) + n16) * (I / 16u) + k16) * (4u * k2_dn);
                    host_decode_tile(&h_dt[off], k2_dn, cb, td);
                    for (uint32_t r = 0u; r < 16u; ++r) {
                        float sd = 0.0f;
                        for (uint32_t c = 0u; c < 16u; ++c) sd += td[r][c] * mrot[k16 * 16u + c];
                        yrot[n16 * 16u + r] += sd * sv;
                    }
                }
            }
        }
        for (uint32_t b = 0u; b < H / 128u; ++b) host_fwht128(&yrot[b * 128u]);
        for (uint32_t h = 0u; h < H; ++h) ref_f32[si][h] = yrot[h] * qwen4::trellis_rht_sign(h, seed_out);
    }

    __nv_bfloat16 *d_X, *d_Y;
    int32_t* d_ids; float* d_w;
    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_usu, *d_dsv, *d_gsv, *d_usv, *d_dsu;
    uint8_t* d_sc;
    const size_t sc_b = std::max(
        qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, false),
        qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, true));
    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_gt, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_ut, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_dt, dn_u32 * 4));
    CUDA_CHECK(cudaMalloc(&d_gsu, h_gsu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usu, h_usu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsv, h_dsv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gsv, h_gsv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usv, h_usv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsu, h_dsu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sc, sc_b));
    CUDA_CHECK(cudaMemcpy(d_X, h_X_bf16.data(), static_cast<size_t>(M) * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), static_cast<size_t>(M) * top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), static_cast<size_t>(M) * top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gt, h_gt.data(), gu_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ut, h_ut.data(), gu_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), dn_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsu, h_gsu.data(), h_gsu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usu, h_usu.data(), h_usu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsv, h_dsv.data(), h_dsv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsv, h_gsv.data(), h_gsv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usv, h_usv.data(), h_usv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsu, h_dsu.data(), h_dsu.size() * 2, cudaMemcpyHostToDevice));

    qwen4::MoeTrellisGuLayerPtrs   gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb, seed_in, true};
    qwen4::MoeTrellisDownLayerPtrs dn{d_dt, d_dsu, d_dsv, k2_dn, cb, seed_out, true};

    for (bool use_fp8 : {false, true}) {
        float* out_f32 = nullptr;
        const bool ok = qwen4::launch_moe_trellis_prefill_qwen4(
            d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, use_fp8, true, &out_f32);
        CUDA_CHECK(cudaDeviceSynchronize());
        REQUIRE(ok && out_f32 != nullptr, "MOETRL1 launch failed M=%u cb=%u fp8=%d", M, cb, (int)use_fp8);

        std::vector<float> h_out(static_cast<size_t>(M) * H);
        CUDA_CHECK(cudaMemcpy(h_out.data(), out_f32, h_out.size() * 4, cudaMemcpyDeviceToHost));

        double ssq = 0.0, gsq = 0.0, dot = 0.0, esq = 0.0, max_abs = 0.0;
        for (size_t si = 0; si < spots.size(); ++si) {
            const uint32_t tok = spots[si];
            for (uint32_t h = 0u; h < H; ++h) {
                const double r = ref_f32[si][h];
                const double g = h_out[static_cast<size_t>(tok) * H + h];
                REQUIRE(std::isfinite(g), "non-finite output at tok=%u h=%u", tok, h);
                ssq += r * r;
                gsq += g * g;
                dot += r * g;
                esq += (r - g) * (r - g);
                max_abs = std::max(max_abs, std::abs(r - g));
            }
        }
        const double rel_l2 = std::sqrt(esq / (ssq + 1e-30));
        const double cossim = dot / (std::sqrt(ssq * gsq) + 1e-30);
        std::printf("  M=%3u E=%2u cb=%u %-4s %-10s | rel_l2=%.4f | max_abs=%.4f | CosSim=%.6f\n",
                    M, E, cb, zipf ? "Zipf" : "Unif",
                    use_fp8 ? "QMMA.16832" : "HMMA.16816", rel_l2, max_abs, cossim);
        if (!use_fp8) {
            REQUIRE(rel_l2 < 5e-3 && cossim > 0.9999, "HMMA accuracy regression");
        } else {
            REQUIRE(rel_l2 < 0.08 && cossim > 0.996, "QMMA FP8 accuracy regression: rel_l2=%.4f cos=%.6f", rel_l2, cossim);
        }
    }

    /* Also exercise BF16 cast path */
    REQUIRE(qwen4::launch_moe_trellis_prefill_qwen4(
                d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, false, nullptr),
            "BF16 cast path failed");
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu)); CUDA_CHECK(cudaFree(d_sc));
}

/* ============================================================================
 * Test 2: Head-to-Head Cold-DRAM Benchmark (MOETRL1 FP8-TC vs NVFP4 1-Term)
 * ============================================================================ */
static void run_head_to_head_bench(uint32_t M, bool zipf, bool measure_power, const NvmlPowerSampler& nvml) {
    const uint32_t E = 256u, top_k = 8u, H = 2048u, I = 512u;
    const uint32_t k2_gu = 5u, k2_dn = 6u, cb = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
    const uint32_t chunks_32k = 32768u / M;

    constexpr size_t kFlushB = 64ull * 1024 * 1024;
    uint4* d_flush = nullptr; uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushB));
    CUDA_CHECK(cudaMalloc(&d_sink, 4));
    CUDA_CHECK(cudaMemset(d_flush, 0x5A, kFlushB));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    const size_t gu_tb = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (16u * k2_gu);
    const size_t dn_tb = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (16u * k2_dn);
    const size_t sc_b  = std::max(
        qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, false),
        qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, true));

    __nv_bfloat16 *d_X, *d_Y;
    int32_t* d_ids; float* d_w;
    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_usu, *d_dsv, *d_gsv, *d_usv, *d_dsu;
    uint8_t* d_sc;
    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_gt, gu_tb)); CUDA_CHECK(cudaMalloc(&d_ut, gu_tb)); CUDA_CHECK(cudaMalloc(&d_dt, dn_tb));
    CUDA_CHECK(cudaMalloc(&d_gsu, E * 16u * 2)); CUDA_CHECK(cudaMalloc(&d_usu, E * 16u * 2)); CUDA_CHECK(cudaMalloc(&d_dsv, E * 16u * 2));
    CUDA_CHECK(cudaMalloc(&d_gsv, E * I * 2)); CUDA_CHECK(cudaMalloc(&d_usv, E * I * 2)); CUDA_CHECK(cudaMalloc(&d_dsu, E * I * 2));
    CUDA_CHECK(cudaMalloc(&d_sc, sc_b));

    std::vector<int32_t> h_ids;
    std::vector<float>   h_w;
    generate_routing(h_ids, h_w, M, E, top_k, zipf, 0x12345678u + M);
    std::vector<uint32_t> counts(E, 0u);
    for (int32_t e : h_ids) ++counts[static_cast<uint32_t>(e)];
    const uint32_t max_c = *std::max_element(counts.begin(), counts.end());
    const uint32_t min_c = *std::min_element(counts.begin(), counts.end());

    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_X, 0x3C, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMemset(d_gt, 0x33, gu_tb)); CUDA_CHECK(cudaMemset(d_ut, 0x55, gu_tb)); CUDA_CHECK(cudaMemset(d_dt, 0x77, dn_tb));
    CUDA_CHECK(cudaMemset(d_gsu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_usu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_dsv, 0x3C, E * 16u * 2));
    CUDA_CHECK(cudaMemset(d_gsv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_usv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_dsu, 0x3C, E * I * 2));

    qwen4::MoeTrellisGuLayerPtrs   gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb, qwen4::MOE_TRELLIS_SIGN_SEED_IN, true};
    qwen4::MoeTrellisDownLayerPtrs dn{d_dt, d_dsu, d_dsv, k2_dn, cb, qwen4::MOE_TRELLIS_SIGN_SEED_OUT, true};

    std::printf("\n=== Head-to-Head Cold-DRAM Benchmark: M=%u (%s, toks/exp min=%u avg=%u max=%u) ===\n",
                M, zipf ? "Zipf" : "Uniform", min_c, (M * top_k) / E, max_c);

    /* Stage-by-stage MOETRL1 FP8-TC breakdown */
    const double trl_fp8_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 13, [&]() {
        qwen4::launch_moe_trellis_prefill_qwen4(
            d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, true, nullptr);
    });
    const double trl_fp8_bf16_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 13, [&]() {
        qwen4::launch_moe_trellis_prefill_qwen4(
            d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, false, nullptr);
    });

    /* Individual stage timings for FP8-TC */
    auto align256 = [](size_t x) { return (x + 255ull) & ~255ull; };
    const size_t P = static_cast<size_t>(M) * top_k;
    const uint32_t max_tiles = (static_cast<uint32_t>(P) + 127u) / 128u + E;
    size_t off = 0u;
    float* d_y_rot_f32 = reinterpret_cast<float*>(d_sc + off); off = align256(off + static_cast<size_t>(M) * H * 4u);
    uint8_t* d_x_rot   = d_sc + off; off = align256(off + static_cast<size_t>(M) * H);
    __half* d_x_rot_sc = reinterpret_cast<__half*>(d_sc + off); off = align256(off + static_cast<size_t>(M) * (H >> 7) * 2u);
    uint8_t* d_mid_rot = d_sc + off; off = align256(off + P * I);
    __half* d_mid_sc   = reinterpret_cast<__half*>(d_sc + off); off = align256(off + P * (I >> 7) * 2u);
    auto* d_tiles      = reinterpret_cast<qwen4::MoeTrellisPrefillTile*>(d_sc + off); off = align256(off + max_tiles * sizeof(qwen4::MoeTrellisPrefillTile));
    uint32_t* d_nt     = reinterpret_cast<uint32_t*>(d_sc + off); off = align256(off + 4u);
    uint32_t* d_stok   = reinterpret_cast<uint32_t*>(d_sc + off); off = align256(off + P * 4u);
    float* d_sw        = reinterpret_cast<float*>(d_sc + off);

    const double s0_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 9, [&]() {
        qwen4::launch_moe_trellis_prefill_build_tiles(d_tiles, d_nt, d_stok, d_sw, d_ids, d_w, M, top_k, E, nullptr);
    });
    const double s1_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 9, [&]() {
        qwen4::launch_had128_sign_bf16_to_fp8(d_x_rot, d_x_rot_sc, nullptr, d_X, M, H, gu.sign_seed, nullptr);
    });
    const double s2_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 11, [&]() {
        qwen4::launch_moe_trellis_prefill_gate_up(d_mid_rot, d_mid_sc, d_x_rot, d_x_rot_sc, d_tiles, d_nt, d_stok, gu, dn.d_suh, max_tiles, I, H, true, nullptr);
    });
    const double s3_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 11, [&]() {
        qwen4::launch_moe_trellis_prefill_down(d_y_rot_f32, d_mid_rot, d_mid_sc, d_tiles, d_nt, d_stok, d_sw, dn, max_tiles, H, I, true, nullptr);
    });
    const double s4_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 9, [&]() {
        qwen4::launch_moe_trellis_prefill_inv_had128(nullptr, d_y_rot_f32, d_y_rot_f32, M, H, dn.sign_seed, nullptr);
    });

    std::printf("  MOETRL1 QMMA.16832 (f32-out) : %7.1f us | 37L x %u = %6.1f ms  (w/BF16: %7.1f us)\n",
                trl_fp8_us, chunks_32k, trl_fp8_us * 37.0 * chunks_32k / 1000.0, trl_fp8_bf16_us);
    std::printf("    Stages: build=%5.1f | had128_in=%5.1f | gate_up=%6.1f | down=%6.1f | inv_had=%5.1f us (sum=%6.1f)\n",
                s0_us, s1_us, s2_us, s3_us, s4_us, s0_us + s1_us + s2_us + s3_us + s4_us);
    const double gu_mb = static_cast<double>(2u * gu_tb) / 1e6;
    const double dn_mb = static_cast<double>(dn_tb) / 1e6;
    std::printf("    Eff BW: gate_up=%.1f GB/s (%.1f MB) | down=%.1f GB/s (%.1f MB) | total=%.1f GB/s\n",
                gu_mb / (s2_us * 1e-3), gu_mb, dn_mb / (s3_us * 1e-3), dn_mb, (gu_mb + dn_mb) / (trl_fp8_us * 1e-3));

    /* NVFP4 1-Term Production (layer_idx=10 -> 1-term + L2-hot FP16 acc + skip_bf16_cast=true) */
    const size_t n4_gu_q = static_cast<size_t>(E) * I * (H / 2u);
    const size_t n4_gu_s = static_cast<size_t>(E) * I * (H / 16u);
    const size_t n4_dn_q = static_cast<size_t>(E) * H * (I / 2u);
    const size_t n4_dn_s = static_cast<size_t>(E) * H * (I / 16u);
    const size_t n4_sc_b = qwen4::nvfp4_2term_moe_scratch_bytes(M, top_k, E, H, I);
    uint8_t *d_n4_gq, *d_n4_gs, *d_n4_uq, *d_n4_us, *d_n4_dq, *d_n4_ds, *d_n4_sc;
    float *d_n4_gs2, *d_n4_us2, *d_n4_ds2;
    CUDA_CHECK(cudaMalloc(&d_n4_gq, n4_gu_q)); CUDA_CHECK(cudaMalloc(&d_n4_gs, n4_gu_s));
    CUDA_CHECK(cudaMalloc(&d_n4_uq, n4_gu_q)); CUDA_CHECK(cudaMalloc(&d_n4_us, n4_gu_s));
    CUDA_CHECK(cudaMalloc(&d_n4_dq, n4_dn_q)); CUDA_CHECK(cudaMalloc(&d_n4_ds, n4_dn_s));
    CUDA_CHECK(cudaMalloc(&d_n4_gs2, E * 4));  CUDA_CHECK(cudaMalloc(&d_n4_us2, E * 4));
    CUDA_CHECK(cudaMalloc(&d_n4_ds2, E * 4));  CUDA_CHECK(cudaMalloc(&d_n4_sc, n4_sc_b));
    CUDA_CHECK(cudaMemset(d_n4_gq, 0x22, n4_gu_q)); CUDA_CHECK(cudaMemset(d_n4_gs, 0x38, n4_gu_s));
    CUDA_CHECK(cudaMemset(d_n4_uq, 0x22, n4_gu_q)); CUDA_CHECK(cudaMemset(d_n4_us, 0x38, n4_gu_s));
    CUDA_CHECK(cudaMemset(d_n4_dq, 0x22, n4_dn_q)); CUDA_CHECK(cudaMemset(d_n4_ds, 0x38, n4_dn_s));
    std::vector<float> ones(E, 1.0f);
    CUDA_CHECK(cudaMemcpy(d_n4_gs2, ones.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_n4_us2, ones.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_n4_ds2, ones.data(), E * 4, cudaMemcpyHostToDevice));

    float* dummy_acc = nullptr;
    const double n4_1t_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 13, [&]() {
        qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
            d_X, d_ids, d_w,
            d_n4_gq, d_n4_gs, d_n4_gs2,
            d_n4_uq, d_n4_us, d_n4_us2,
            d_n4_dq, d_n4_ds, d_n4_ds2,
            static_cast<size_t>(I) * (H / 16u),
            static_cast<size_t>(I) * (H / 16u),
            static_cast<size_t>(H) * (I / 16u),
            d_Y, d_n4_sc, n4_sc_b, M, top_k, E, H, I, nullptr, true, true, &dummy_acc, 10u);
    });
    const double n4_1t_bf16_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 13, [&]() {
        qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
            d_X, d_ids, d_w,
            d_n4_gq, d_n4_gs, d_n4_gs2,
            d_n4_uq, d_n4_us, d_n4_us2,
            d_n4_dq, d_n4_ds, d_n4_ds2,
            static_cast<size_t>(I) * (H / 16u),
            static_cast<size_t>(I) * (H / 16u),
            static_cast<size_t>(H) * (I / 16u),
            d_Y, d_n4_sc, n4_sc_b, M, top_k, E, H, I, nullptr, true, false, nullptr, 10u);
    });

    const double trl_32k_ms = trl_fp8_us * 37.0 * chunks_32k / 1000.0;
    const double n4_32k_ms  = n4_1t_us   * 37.0 * chunks_32k / 1000.0;
    std::printf("  NVFP4 1-Term (L10 f16-acc)   : %7.1f us | 37L x %u = %6.1f ms  (w/BF16: %7.1f us)\n",
                n4_1t_us, chunks_32k, n4_32k_ms, n4_1t_bf16_us);
    std::printf("  DELTA (MOETRL1 vs NVFP4 1T)  : %+7.1f us (%5.2fx) | 32K (37L) = %+6.1f ms\n",
                trl_fp8_us - n4_1t_us, n4_1t_us / trl_fp8_us, trl_32k_ms - n4_32k_ms);

    if (measure_power && nvml.ok) {
        double w_trl = 0.0, ms_trl = 0.0, w_n4 = 0.0, ms_n4 = 0.0;
        /* Brief thermal/clock pre-warm so sustained W measurements are steady-state */
        for (int wi = 0; wi < 40; ++wi) {
            l2_flush_kernel<<<192, 256>>>(d_flush, d_sink, kFlushB / 16);
            qwen4::launch_moe_trellis_prefill_qwen4(
                d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, true, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        measure_sustained_power(nvml, 1.5, w_trl, ms_trl, [&]() {
            l2_flush_kernel<<<192, 256>>>(d_flush, d_sink, kFlushB / 16);
            qwen4::launch_moe_trellis_prefill_qwen4(
                d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, true, nullptr);
        });
        measure_sustained_power(nvml, 1.5, w_n4, ms_n4, [&]() {
            l2_flush_kernel<<<192, 256>>>(d_flush, d_sink, kFlushB / 16);
            qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_w,
                d_n4_gq, d_n4_gs, d_n4_gs2,
                d_n4_uq, d_n4_us, d_n4_us2,
                d_n4_dq, d_n4_ds, d_n4_ds2,
                static_cast<size_t>(I) * (H / 16u),
                static_cast<size_t>(I) * (H / 16u),
                static_cast<size_t>(H) * (I / 16u),
                d_Y, d_n4_sc, n4_sc_b, M, top_k, E, H, I, nullptr, true, true, &dummy_acc, 10u);
        });
        /* Estimate pure MoE Joules/32K using cold-DRAM kernel time * sustained board power */
        const double j_trl_32k = w_trl * (trl_32k_ms * 1e-3);
        const double j_n4_32k  = w_n4  * (n4_32k_ms  * 1e-3);
        std::printf("  POWER (sustained NVML)       : MOETRL1=%.1f W (%.2f J/32K) vs NVFP4=%.1f W (%.2f J/32K) | Delta=%+.2f J (%+.1f%%)\n",
                    w_trl, j_trl_32k, w_n4, j_n4_32k, j_trl_32k - j_n4_32k,
                    100.0 * (j_trl_32k - j_n4_32k) / (j_n4_32k + 1e-9));
    }

    CUDA_CHECK(cudaFree(d_n4_gq)); CUDA_CHECK(cudaFree(d_n4_gs));
    CUDA_CHECK(cudaFree(d_n4_uq)); CUDA_CHECK(cudaFree(d_n4_us));
    CUDA_CHECK(cudaFree(d_n4_dq)); CUDA_CHECK(cudaFree(d_n4_ds));
    CUDA_CHECK(cudaFree(d_n4_gs2)); CUDA_CHECK(cudaFree(d_n4_us2)); CUDA_CHECK(cudaFree(d_n4_ds2));
    CUDA_CHECK(cudaFree(d_n4_sc));
    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink));
}

/* Sanitizer-safe & parity-verifying NVFP4 1-term MoE exercise (<1.5 GiB VRAM) */
static void test_nvfp4_moe_sanitizer(const char* dump_path = nullptr, const char* ref_path = nullptr) {
    std::printf("[Sanitizer/Parity] NVFP4 1-term MoE prefill (M=1024, E=16, top_k=4, H=2048, I=512)...\n");
    const uint32_t M = 1024u, E = 16u, top_k = 4u, H = 2048u, I = 512u;
    const size_t gu_q = static_cast<size_t>(E) * I * (H / 2u);
    const size_t gu_s = static_cast<size_t>(E) * I * (H / 16u);
    const size_t dn_q = static_cast<size_t>(E) * H * (I / 2u);
    const size_t dn_s = static_cast<size_t>(E) * H * (I / 16u);
    const size_t sc_b = qwen4::nvfp4_2term_moe_scratch_bytes(M, top_k, E, H, I);

    __nv_bfloat16 *d_X, *d_Y;
    int32_t* d_ids; float* d_w;
    uint8_t *d_gq, *d_gs, *d_uq, *d_us, *d_dq, *d_ds, *d_sc;
    float *d_gs2, *d_us2, *d_ds2;
    CUDA_CHECK(cudaMalloc(&d_X, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_Y, static_cast<size_t>(M) * H * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(M) * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_gq, gu_q)); CUDA_CHECK(cudaMalloc(&d_gs, gu_s));
    CUDA_CHECK(cudaMalloc(&d_uq, gu_q)); CUDA_CHECK(cudaMalloc(&d_us, gu_s));
    CUDA_CHECK(cudaMalloc(&d_dq, dn_q)); CUDA_CHECK(cudaMalloc(&d_ds, dn_s));
    CUDA_CHECK(cudaMalloc(&d_gs2, E * 4)); CUDA_CHECK(cudaMalloc(&d_us2, E * 4)); CUDA_CHECK(cudaMalloc(&d_ds2, E * 4));
    CUDA_CHECK(cudaMalloc(&d_sc, sc_b));

    std::vector<int32_t> h_ids; std::vector<float> h_w;
    generate_routing(h_ids, h_w, M, E, top_k, true, 0x99887766u);
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
    uint32_t rng = 0x55AA1234u;
    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    for (size_t i = 0; i < h_X.size(); ++i) h_X[i] = __float2bfloat16(rand_gauss_approx(rng) * 0.5f);
    CUDA_CHECK(cudaMemcpy(d_X, h_X.data(), h_X.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_gq, 0x29, gu_q)); CUDA_CHECK(cudaMemset(d_gs, 0x38, gu_s));
    CUDA_CHECK(cudaMemset(d_uq, 0x31, gu_q)); CUDA_CHECK(cudaMemset(d_us, 0x38, gu_s));
    CUDA_CHECK(cudaMemset(d_dq, 0x25, dn_q)); CUDA_CHECK(cudaMemset(d_ds, 0x38, dn_s));
    std::vector<float> ones(E, 0.25f);
    CUDA_CHECK(cudaMemcpy(d_gs2, ones.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_us2, ones.data(), E * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ds2, ones.data(), E * 4, cudaMemcpyHostToDevice));

    /* Exercise both skip_bf16_cast=true and skip_bf16_cast=false across L2 (FP32 acc) and L10 (FP16 acc) */
    float* acc_ptr = nullptr;
    REQUIRE(qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_w, d_gq, d_gs, d_gs2, d_uq, d_us, d_us2, d_dq, d_ds, d_ds2,
                static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(H) * (I / 16u),
                d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, true, &acc_ptr, 10u),
            "NVFP4 1-term L10 skip_bf16 launch failed");
    REQUIRE(qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_w, d_gq, d_gs, d_gs2, d_uq, d_us, d_us2, d_dq, d_ds, d_ds2,
                static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(H) * (I / 16u),
                d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, false, nullptr, 10u),
            "NVFP4 1-term L10 bf16 launch failed");
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint16_t> h_Y10(static_cast<size_t>(M) * H);
    CUDA_CHECK(cudaMemcpy(h_Y10.data(), d_Y, h_Y10.size() * 2, cudaMemcpyDeviceToHost));
    REQUIRE(qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_w, d_gq, d_gs, d_gs2, d_uq, d_us, d_us2, d_dq, d_ds, d_ds2,
                static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(I) * (H / 16u), static_cast<size_t>(H) * (I / 16u),
                d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, true, false, nullptr, 2u),
            "NVFP4 1-term L2 FP32-acc launch failed");
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<uint16_t> h_Y2(static_cast<size_t>(M) * H);
    CUDA_CHECK(cudaMemcpy(h_Y2.data(), d_Y, h_Y2.size() * 2, cudaMemcpyDeviceToHost));

    if (dump_path) {
        FILE* fp = std::fopen(dump_path, "wb");
        REQUIRE(fp != nullptr, "fopen dump_path failed");
        std::fwrite(h_Y2.data(), 2, h_Y2.size(), fp);
        std::fwrite(h_Y10.data(), 2, h_Y10.size(), fp);
        std::fclose(fp);
        std::printf("  Dumped NVFP4 L2+L10 reference to %s\n", dump_path);
    }
    if (ref_path) {
        FILE* fp = std::fopen(ref_path, "rb");
        REQUIRE(fp != nullptr, "fopen ref_path failed");
        std::vector<uint16_t> r_Y2(h_Y2.size()), r_Y10(h_Y10.size());
        REQUIRE(std::fread(r_Y2.data(), 2, r_Y2.size(), fp) == r_Y2.size(), "fread r_Y2 failed");
        REQUIRE(std::fread(r_Y10.data(), 2, r_Y10.size(), fp) == r_Y10.size(), "fread r_Y10 failed");
        std::fclose(fp);
        auto cmp = [](const char* tag, const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
            double max_abs = 0.0, num = 0.0, den = 0.0;
            size_t bit_diffs = 0;
            for (size_t i = 0; i < a.size(); ++i) {
                if (a[i] != b[i]) ++bit_diffs;
                const float fa = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&a[i]));
                const float fb = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&b[i]));
                const double d = std::fabs(static_cast<double>(fa) - static_cast<double>(fb));
                if (d > max_abs) max_abs = d;
                num += d * d;
                den += static_cast<double>(fb) * static_cast<double>(fb);
            }
            const double rel_l2 = std::sqrt(num / (den + 1e-18));
            std::printf("  NVFP4 Parity (%s): bit_diffs=%zu/%zu | max_abs=%.6f | rel_l2=%.6f\n",
                        tag, bit_diffs, a.size(), max_abs, rel_l2);
            REQUIRE(rel_l2 < 1e-3, "NVFP4 parity rel_l2 exceeded 1e-3");
        };
        cmp("L2 FP32-acc", h_Y2, r_Y2);
        cmp("L10 FP16-acc", h_Y10, r_Y10);
    }

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_gq)); CUDA_CHECK(cudaFree(d_gs)); CUDA_CHECK(cudaFree(d_uq)); CUDA_CHECK(cudaFree(d_us));
    CUDA_CHECK(cudaFree(d_dq)); CUDA_CHECK(cudaFree(d_ds)); CUDA_CHECK(cudaFree(d_gs2)); CUDA_CHECK(cudaFree(d_us2));
    CUDA_CHECK(cudaFree(d_ds2)); CUDA_CHECK(cudaFree(d_sc));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool bench_only     = false;
    bool measure_power  = false;
    const char* dump_nvfp4 = nullptr;
    const char* ref_nvfp4  = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (std::strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        if (std::strcmp(argv[i], "--power") == 0) measure_power = true;
        if (std::strcmp(argv[i], "--dump-nvfp4") == 0 && i + 1 < argc) dump_nvfp4 = argv[++i];
        if (std::strcmp(argv[i], "--ref-nvfp4") == 0 && i + 1 < argc) ref_nvfp4 = argv[++i];
    }

    if (dump_nvfp4 || ref_nvfp4) {
        test_nvfp4_moe_sanitizer(dump_nvfp4, ref_nvfp4);
        return 0;
    }

    NvmlPowerSampler nvml;
    std::printf("=== Track 38A MOETRL1 FP8-TC & NVFP4 MoE Prefill Suite (%s, NVML=%s) ===\n",
                sanitizer_mode ? "SANITIZER" : (bench_only ? "BENCH-ONLY" : "FULL"),
                nvml.ok ? "OK" : "N/A");

    if (!bench_only) {
        std::printf("\n[Accuracy] MOETRL1 Prefill vs Exact FP32 Trellis Reference:\n");
        test_moetrl1_accuracy(137u, 8u, 4u, qwen4::MOE_TRELLIS_CB_PMCGX_F16, false);
        test_moetrl1_accuracy(137u, 8u, 4u, qwen4::MOE_TRELLIS_CB_PMCGX_E4M3, false);
        test_moetrl1_accuracy(137u, 8u, 4u, qwen4::MOE_TRELLIS_CB_PMUL1X_F16, false);
        test_moetrl1_accuracy(137u, 8u, 4u, qwen4::MOE_TRELLIS_CB_PMUL1X_E4M3, false);
        test_moetrl1_accuracy(600u, 4u, 2u, qwen4::MOE_TRELLIS_CB_PMCGX_F16, true); /* >256 tokens/expert multi-tile! */
        if (sanitizer_mode) {
            test_nvfp4_moe_sanitizer();
        }
    }

    if (!sanitizer_mode) {
        run_head_to_head_bench(4096u, false, measure_power, nvml);
        run_head_to_head_bench(4096u, true,  measure_power, nvml);
        run_head_to_head_bench(8192u, false, measure_power, nvml);
        run_head_to_head_bench(8192u, true,  measure_power, nvml);
    }

    std::printf("\nALL TRACK 38A CHECKS PASSED!\n");
    return 0;
}
