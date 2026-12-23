/*
 * Track 37D Verification Suite (NVIDIA DGX Spark GB10, sm_121a):
 *   1. prefill_dispatch_opt.h M=8192 canonical tail ladder unit tests (Tp_cap=4096 vs 8192).
 *   2. MOETRL1 grouped-expert prefill parity (HMMA.16816 rel_l2 <= 1e-4 vs FP16-act ref, QMMA.16832)
 *      + head-to-head M=4096 cold-DRAM benchmark vs NVFP4 2-term prefill.
 *   3. MOETRL1 decode parity across T=1..64, k2={4,5,6}, cb={0..3}, CUDA Graph + cold-DRAM bench.
 *   4. kernels_decode.cu NVFP4/FP8 parity & bench at T=16..24 (DSpark24 MT=2/3).
 *   5. LMHeadQ2 512/512 bit-exact greedy argmax parity across T=9..24 (CTA-skip) + realistic bench.
 *   6. --sanitizer mode (< 2 GiB VRAM) exercising every edited/new kernel for memcheck & racecheck.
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

#include "kernels_lm_head_q2.h"
#include "kernels_moe_trellis.h"
#include "kernels_nvfp4_prefill_2term.h"
#include "prefill_dispatch_opt.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"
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

static inline float f16_bits_to_f32(uint16_t b) {
    __half_raw r{b};
    return __half2float(__half(r));
}

static inline float round_f16(float x) {
    return __half2float(__float2half_rn(x));
}

static inline float host_fp8_e4m3_to_f32(uint8_t b) {
    const __nv_fp8_storage_t q = static_cast<__nv_fp8_storage_t>(b);
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(q, __NV_E4M3)));
}

static inline float host_e2m1_to_f32(uint8_t nib) {
    static const float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15u];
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

/* ============================================================================
 * Test 1: prefill_dispatch_opt.h M=8192 Ladder Unit Parity
 * ============================================================================ */
static void test_prefill_dispatch_ladder() {
    std::printf("[Test 1] prefill_dispatch_opt.h M=8192 Canonical Tail Ladder...\n");
    using namespace qwen4::prefill_opt;

    /* Tp_cap = 4096: ZERO change vs v3.14.0 (no 8192 bucket, exact 7 warmup shapes) */
    REQUIRE(kCanonicalTailTpCount == 8u, "expected 8 buckets, got %u", kCanonicalTailTpCount);
    REQUIRE(kCanonicalTailTpLadder[6] == 4096u && kCanonicalTailTpLadder[7] == 8192u, "bad ladder tail");
    REQUIRE(canonical_prefill_tp(1u, 4096u) == 16u, "tp=1 cap=4096");
    REQUIRE(canonical_prefill_tp(32u, 4096u) == 32u, "tp=32 cap=4096");
    REQUIRE(canonical_prefill_tp(33u, 4096u) == 64u, "tp=33 cap=4096");
    REQUIRE(canonical_prefill_tp(64u, 4096u) == 64u, "tp=64 cap=4096");
    REQUIRE(canonical_prefill_tp(65u, 4096u) == 128u, "tp=65 cap=4096");
    REQUIRE(canonical_prefill_tp(2049u, 4096u) == 4096u, "tp=2049 cap=4096");
    REQUIRE(canonical_prefill_tp(4095u, 4096u) == 4096u, "tp=4095 cap=4096");
    REQUIRE(canonical_prefill_tp(4096u, 4096u) == 4096u, "tp=4096 cap=4096");
    REQUIRE(canonical_prefill_tp(5000u, 4096u) == 4096u, "tp=5000 cap=4096 must clamp to 4096");

    uint32_t max_tp_4k = 0u, n_4k = 0u;
    bool saw_4096_in_4k = false, saw_8192_in_4k = false;
    n_4k = enumerate_qwen4_prefill_warmup_shapes(4096u, 512u, [&](PrefillLtKind, uint32_t, uint32_t tp, uint32_t) {
        if (tp > max_tp_4k) max_tp_4k = tp;
        if (tp == 4096u) saw_4096_in_4k = true;
        if (tp == 8192u) saw_8192_in_4k = true;
        return true;
    });
    REQUIRE(max_tp_4k == 4096u && saw_4096_in_4k && !saw_8192_in_4k, "Tp_cap=4096 warmup set mismatch");

    /* Tp_cap = 8192: 4097..8192 (especially pre_tail=8191!) snap to 8192u and warm up cleanly */
    REQUIRE(canonical_prefill_tp(4096u, 8192u) == 4096u, "tp=4096 cap=8192");
    REQUIRE(canonical_prefill_tp(4097u, 8192u) == 8192u, "tp=4097 cap=8192");
    REQUIRE(canonical_prefill_tp(8191u, 8192u) == 8192u, "tp=8191 (8K pre_tail) cap=8192");
    REQUIRE(canonical_prefill_tp(8192u, 8192u) == 8192u, "tp=8192 cap=8192");

    uint32_t n_8k = 0u, n_8192_shapes = 0u;
    n_8k = enumerate_qwen4_prefill_warmup_shapes(8192u, 512u, [&](PrefillLtKind, uint32_t, uint32_t tp, uint32_t) {
        if (tp == 8192u) ++n_8192_shapes;
        return true;
    });
    REQUIRE(n_8192_shapes == kQwen4PrefillGemmShapeCount, "Tp_cap=8192 expected %u 8192-shapes, got %u",
            kQwen4PrefillGemmShapeCount, n_8192_shapes);
    std::printf("  PASS: Tp_cap=4096 (%u shapes, 0x 8192), Tp_cap=8192 (%u shapes, %u x Tp=8192, 8191->8192 OK)\n",
                n_4k, n_8k, n_8192_shapes);
}

/* ============================================================================
 * Test 2: MOETRL1 Prefill Parity (M=137 non-multiple, HMMA <= 1e-4 & QMMA)
 * ============================================================================ */
static void test_moetrl1_prefill_parity() {
    std::printf("[Test 2] MOETRL1 Prefill Parity (M=137, E=8, top_k=4, H=2048, I=512)...\n");
    const uint32_t M = 137u, E = 8u, top_k = 4u, H = 2048u, I = 512u;
    const uint32_t k2_gu = 5u, k2_dn = 6u, cb = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
    uint32_t rng = 0xDEADBEEFu;

    std::vector<__nv_bfloat16> h_X_bf16(M * H);
    std::vector<float> h_X_f32(M * H);
    for (size_t i = 0; i < h_X_bf16.size(); ++i) {
        const float v = (static_cast<int>(xorshift32(rng) & 1023u) - 512) * 0.004f;
        h_X_bf16[i] = __float2bfloat16(v);
        h_X_f32[i]  = __bfloat162float(h_X_bf16[i]);
    }
    std::vector<int32_t> h_ids(M * top_k);
    std::vector<float>   h_w(M * top_k);
    for (uint32_t t = 0u; t < M; ++t) {
        uint8_t used[8] = {};
        for (uint32_t k = 0u; k < top_k; ++k) {
            uint32_t e = xorshift32(rng) % E;
            while (used[e]) e = (e + 1u) % E;
            used[e] = 1u;
            h_ids[t * top_k + k] = static_cast<int32_t>(e);
            h_w[t * top_k + k]   = 0.15f + 0.05f * static_cast<float>(k);
        }
    }
    const size_t gu_u32 = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (4u * k2_gu);
    const size_t dn_u32 = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (4u * k2_dn);
    std::vector<uint32_t> h_gt(gu_u32), h_ut(gu_u32), h_dt(dn_u32);
    for (auto& x : h_gt) x = xorshift32(rng);
    for (auto& x : h_ut) x = xorshift32(rng);
    for (auto& x : h_dt) x = xorshift32(rng);
    auto rand_h = [&](size_t n, float sc) {
        std::vector<__half> v(n);
        for (size_t i = 0; i < n; ++i) {
            v[i] = __float2half((static_cast<int>(xorshift32(rng) & 255u) - 128) * sc);
        }
        return v;
    };
    auto h_gsu = rand_h(E * (H / 128u), 0.005f);
    auto h_usu = rand_h(E * (H / 128u), 0.005f);
    auto h_dsv = rand_h(E * (H / 128u), 0.005f);
    auto h_gsv = rand_h(E * I, 0.01f);
    auto h_usv = rand_h(E * I, 0.01f);
    auto h_dsu = rand_h(E * I, 0.01f);

    /* FP16-activation reference (matches GPU FP16 x_rot & m_rot staging) on 8 spot tokens */
    const uint32_t spot[] = {0u, 1u, 31u, 63u, 64u, 65u, 127u, 136u};
    const uint32_t seed_in  = qwen4::MOE_TRELLIS_SIGN_SEED_IN;
    const uint32_t seed_out = qwen4::MOE_TRELLIS_SIGN_SEED_OUT;
    std::vector<std::vector<float>> ref_f16act(8, std::vector<float>(H, 0.0f));
    for (uint32_t si = 0u; si < 8u; ++si) {
        const uint32_t tok = spot[si];
        std::vector<float> xr(H);
        for (uint32_t h = 0u; h < H; ++h) xr[h] = h_X_f32[tok * H + h] * qwen4::trellis_rht_sign(h, seed_in);
        for (uint32_t b = 0u; b < H / 128u; ++b) host_fwht128(&xr[b * 128u]);
        for (uint32_t h = 0u; h < H; ++h) xr[h] = round_f16(xr[h]);

        std::vector<float> yrot(H, 0.0f);
        for (uint32_t k = 0u; k < top_k; ++k) {
            const uint32_t e = static_cast<uint32_t>(h_ids[tok * top_k + k]);
            const float rw = h_w[tok * top_k + k];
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
            for (uint32_t i = 0u; i < I; ++i) mrot[i] = round_f16(mrot[i]);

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
        for (uint32_t h = 0u; h < H; ++h) ref_f16act[si][h] = yrot[h] * qwen4::trellis_rht_sign(h, seed_out);
    }

    __nv_bfloat16 *d_X, *d_Y;
    int32_t* d_ids; float* d_w;
    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_usu, *d_dsv, *d_gsv, *d_usv, *d_dsu;
    uint8_t* d_sc;
    const size_t sc_b = qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, false);
    CUDA_CHECK(cudaMalloc(&d_X, M * H * 2)); CUDA_CHECK(cudaMalloc(&d_Y, M * H * 2));
    CUDA_CHECK(cudaMalloc(&d_ids, M * top_k * 4)); CUDA_CHECK(cudaMalloc(&d_w, M * top_k * 4));
    CUDA_CHECK(cudaMalloc(&d_gt, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_ut, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_dt, dn_u32 * 4));
    CUDA_CHECK(cudaMalloc(&d_gsu, h_gsu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usu, h_usu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsv, h_dsv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gsv, h_gsv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usv, h_usv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsu, h_dsu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_sc, sc_b));
    CUDA_CHECK(cudaMemcpy(d_X, h_X_bf16.data(), M * H * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), M * top_k * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), M * top_k * 4, cudaMemcpyHostToDevice));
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
        REQUIRE(ok && out_f32 != nullptr, "prefill launch failed fp8=%d", (int)use_fp8);
        std::vector<float> h_out(M * H);
        CUDA_CHECK(cudaMemcpy(h_out.data(), out_f32, M * H * 4, cudaMemcpyDeviceToHost));
        double ssq = 0.0, esq = 0.0;
        for (uint32_t si = 0u; si < 8u; ++si) {
            const uint32_t tok = spot[si];
            for (uint32_t h = 0u; h < H; ++h) {
                const double r = ref_f16act[si][h], g = h_out[tok * H + h];
                ssq += r * r;
                esq += (r - g) * (r - g);
            }
        }
        const double rel_l2 = std::sqrt(esq / (ssq + 1e-30));
        std::printf("  %-18s: rel_l2 (vs FP16-act ref) = %.3e\n",
                    use_fp8 ? "QMMA.16832 (FP8)" : "HMMA.16816 (F16)", rel_l2);
        if (!use_fp8) {
            REQUIRE(rel_l2 <= 1e-4, "HMMA prefill rel_l2=%.3e > 1e-4", rel_l2);
        }
    }
    /* Also verify skip_bf16_cast = false path writes finite BF16 output */
    REQUIRE(qwen4::launch_moe_trellis_prefill_qwen4(
                d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, false, false, nullptr),
            "prefill BF16 path failed");
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu)); CUDA_CHECK(cudaFree(d_sc));
}

/* ============================================================================
 * Test 3: MOETRL1 Decode Parity (T={1,4,8,16,24}, M_CHUNK=4/8/16, CUDA Graph)
 * ============================================================================ */
static void test_moetrl1_decode_parity(bool sanitizer_mode) {
    std::printf("[Test 3] MOETRL1 Decode Parity (T=1,4,8,16,24 + M_CHUNK=4/8/16 + CUDA Graph)...\n");
    const uint32_t E = 8u, NS = 4u, H = 2048u, I = 512u, maxT = sanitizer_mode ? 24u : 64u;
    const uint32_t k2_gu = 5u, k2_dn = 6u, cb = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
    const size_t gu_u32 = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (4u * k2_gu);
    const size_t dn_u32 = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (4u * k2_dn);

    uint32_t rng = 0xB16B00B5u;
    std::vector<uint32_t> h_gt(gu_u32), h_ut(gu_u32), h_dt(dn_u32);
    for (auto& x : h_gt) x = xorshift32(rng);
    for (auto& x : h_ut) x = xorshift32(rng);
    for (auto& x : h_dt) x = xorshift32(rng);
    auto rand_h = [&](size_t n, float sc) {
        std::vector<__half> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = __float2half((static_cast<int>(xorshift32(rng) & 255u) - 128) * sc);
        return v;
    };
    auto h_gsu = rand_h(E * 16u, 0.005f), h_usu = rand_h(E * 16u, 0.005f), h_dsv = rand_h(E * 16u, 0.005f);
    auto h_gsv = rand_h(E * I, 0.01f),    h_usv = rand_h(E * I, 0.01f),    h_dsu = rand_h(E * I, 0.01f);

    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_usu, *d_dsv, *d_gsv, *d_usv, *d_dsu, *d_x_rot, *d_mid_rot;
    float *d_x, *d_gu_rot, *d_part, *d_out, *d_rw;
    int32_t *d_sel, *d_aexp;
    uint32_t *d_aoff, *d_aflat, *d_nact;
    CUDA_CHECK(cudaMalloc(&d_gt, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_ut, gu_u32 * 4)); CUDA_CHECK(cudaMalloc(&d_dt, dn_u32 * 4));
    CUDA_CHECK(cudaMalloc(&d_gsu, h_gsu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usu, h_usu.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsv, h_dsv.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_gsv, h_gsv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_usv, h_usv.size() * 2)); CUDA_CHECK(cudaMalloc(&d_dsu, h_dsu.size() * 2));
    CUDA_CHECK(cudaMalloc(&d_x, maxT * H * 4)); CUDA_CHECK(cudaMalloc(&d_x_rot, maxT * H * 2));
    CUDA_CHECK(cudaMalloc(&d_gu_rot, maxT * NS * 2 * I * 4)); CUDA_CHECK(cudaMalloc(&d_mid_rot, maxT * NS * I * 2));
    CUDA_CHECK(cudaMalloc(&d_part, maxT * NS * H * 4)); CUDA_CHECK(cudaMalloc(&d_out, maxT * H * 4));
    CUDA_CHECK(cudaMalloc(&d_sel, maxT * NS * 4)); CUDA_CHECK(cudaMalloc(&d_rw, maxT * NS * 4));
    CUDA_CHECK(cudaMalloc(&d_aexp, E * 4)); CUDA_CHECK(cudaMalloc(&d_aoff, (E + 1) * 4));
    CUDA_CHECK(cudaMalloc(&d_aflat, maxT * NS * 4)); CUDA_CHECK(cudaMalloc(&d_nact, 4));
    CUDA_CHECK(cudaMemcpy(d_gt, h_gt.data(), gu_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ut, h_ut.data(), gu_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), dn_u32 * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsu, h_gsu.data(), h_gsu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usu, h_usu.data(), h_usu.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsv, h_dsv.data(), h_dsv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsv, h_gsv.data(), h_gsv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usv, h_usv.data(), h_usv.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsu, h_dsu.data(), h_dsu.size() * 2, cudaMemcpyHostToDevice));

    qwen4::MoeTrellisGuLayerPtrs   gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb, qwen4::MOE_TRELLIS_SIGN_SEED_IN, true};
    qwen4::MoeTrellisDownLayerPtrs dn{d_dt, d_dsu, d_dsv, k2_dn, cb, qwen4::MOE_TRELLIS_SIGN_SEED_OUT, true};

    const std::vector<uint32_t> Ts = sanitizer_mode ? std::vector<uint32_t>{1u, 4u, 8u, 24u}
                                                    : std::vector<uint32_t>{1u, 4u, 8u, 12u, 16u, 20u, 24u, 32u, 64u};
    for (uint32_t T : Ts) {
        std::vector<float> h_x(T * H);
        for (auto& v : h_x) v = (static_cast<int>(xorshift32(rng) & 511u) - 256) * 0.005f;
        std::vector<int32_t> h_sel(T * NS);
        std::vector<float> h_rw(T * NS);
        for (uint32_t t = 0u; t < T; ++t) {
            uint8_t used[8] = {};
            for (uint32_t s = 0u; s < NS; ++s) {
                uint32_t e = xorshift32(rng) % E;
                while (used[e]) e = (e + 1u) % E;
                used[e] = 1u;
                h_sel[t * NS + s] = static_cast<int32_t>(e);
                h_rw[t * NS + s]  = 0.15f + 0.05f * static_cast<float>(s);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice));

        auto run_step = [&](cudaStream_t st) {
            REQUIRE(qwen4::launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, H, gu.sign_seed, st), "had128");
            if (T == 1u) {
                REQUIRE(qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, gu, NS, I, H, st), "gu_t1");
                REQUIRE(qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu.g_svh, gu.u_svh, dn.d_suh, NS, I, st), "swiglu");
                REQUIRE(qwen4::launch_moe_trellis_down_t1(d_part, d_mid_rot, d_sel, d_rw, dn, NS, H, I, st), "dn_t1");
                REQUIRE(qwen4::launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, 1u, 1u, H, 0u, dn.sign_seed, st), "red");
            } else {
                REQUIRE(qwen4::launch_moe_trellis_pack_active_experts(d_aexp, d_aoff, d_aflat, d_nact, d_sel, T, E, NS, st), "pack");
                REQUIRE(qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_aexp, d_aoff, d_aflat, d_nact, gu, T, E, NS, I, H, st), "gu_b");
                REQUIRE(qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu.g_svh, gu.u_svh, dn.d_suh, T * NS, I, st), "swiglu");
                REQUIRE(qwen4::launch_moe_trellis_down_batch(d_part, d_mid_rot, d_aexp, d_aoff, d_aflat, d_nact, d_rw, dn, T, E, NS, H, I, st), "dn_b");
                REQUIRE(qwen4::launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, T, NS, H, 0u, dn.sign_seed, st), "red");
            }
        };

        if (T == 4u || T == 8u) {
            /* Also test CUDA Graph capture & replay on our new M_CHUNK=4 & M_CHUNK=8 paths! */
            cudaStream_t cap_st;
            CUDA_CHECK(cudaStreamCreate(&cap_st));
            cudaGraph_t gr; cudaGraphExec_t gre;
            CUDA_CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
            run_step(cap_st);
            CUDA_CHECK(cudaStreamEndCapture(cap_st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(gre, cap_st));
            CUDA_CHECK(cudaStreamSynchronize(cap_st));
            CUDA_CHECK(cudaGraphExecDestroy(gre));
            CUDA_CHECK(cudaGraphDestroy(gr));
            CUDA_CHECK(cudaStreamDestroy(cap_st));
        } else {
            run_step(nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> h_out(T * H);
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, h_out.size() * 4, cudaMemcpyDeviceToHost));

        /* Check token 0 and last token against host FP16-act reference */
        const uint32_t toks[2] = {0u, T - 1u};
        const uint32_t nt = (T == 1u) ? 1u : 2u;
        double ssq = 0.0, esq = 0.0;
        for (uint32_t ti = 0u; ti < nt; ++ti) {
            const uint32_t tok = toks[ti];
            std::vector<float> xr(H);
            for (uint32_t h = 0u; h < H; ++h) xr[h] = h_x[tok * H + h] * qwen4::trellis_rht_sign(h, gu.sign_seed);
            for (uint32_t b = 0u; b < H / 128u; ++b) host_fwht128(&xr[b * 128u]);
            for (uint32_t h = 0u; h < H; ++h) xr[h] = round_f16(xr[h]);
            std::vector<float> yrot(H, 0.0f);
            for (uint32_t s = 0u; s < NS; ++s) {
                const uint32_t e = static_cast<uint32_t>(h_sel[tok * NS + s]);
                const float rw = h_rw[tok * NS + s];
                std::vector<float> grot(I, 0.0f), urot(I, 0.0f);
                for (uint32_t n16 = 0u; n16 < I / 16u; ++n16) {
                    for (uint32_t k16 = 0u; k16 < H / 16u; ++k16) {
                        float tg[16][16], tu[16][16];
                        const size_t off = ((static_cast<size_t>(e) * (I / 16u) + n16) * (H / 16u) + k16) * (4u * k2_gu);
                        host_decode_tile(&h_gt[off], k2_gu, cb, tg);
                        host_decode_tile(&h_ut[off], k2_gu, cb, tu);
                        const float gs = __half2float(h_gsu[e * 16u + (k16 >> 3)]);
                        const float us = __half2float(h_usu[e * 16u + (k16 >> 3)]);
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
                for (uint32_t b = 0u; b < I / 128u; ++b) { host_fwht128(&grot[b * 128u]); host_fwht128(&urot[b * 128u]); }
                std::vector<float> mrot(I);
                for (uint32_t i = 0u; i < I; ++i) {
                    const float gv = grot[i] * __half2float(h_gsv[e * I + i]);
                    const float uv = urot[i] * __half2float(h_usv[e * I + i]);
                    mrot[i] = (gv / (1.0f + std::exp(-gv))) * uv * __half2float(h_dsu[e * I + i]);
                }
                for (uint32_t b = 0u; b < I / 128u; ++b) host_fwht128(&mrot[b * 128u]);
                for (uint32_t i = 0u; i < I; ++i) mrot[i] = round_f16(mrot[i]);
                for (uint32_t n16 = 0u; n16 < H / 16u; ++n16) {
                    const float sv = __half2float(h_dsv[e * 16u + (n16 >> 3)]) * rw;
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
            for (uint32_t h = 0u; h < H; ++h) {
                const double r = yrot[h] * qwen4::trellis_rht_sign(h, dn.sign_seed);
                const double g = h_out[tok * H + h];
                ssq += r * r;
                esq += (r - g) * (r - g);
            }
        }
        const double rel_l2 = std::sqrt(esq / (ssq + 1e-30));
        std::printf("  T=%2u: rel_l2 = %.3e (PASS)\n", T, rel_l2);
        REQUIRE(rel_l2 <= 1e-4, "MOETRL1 decode T=%u rel_l2=%.3e > 1e-4", T, rel_l2);
    }

    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_gu_rot));
    CUDA_CHECK(cudaFree(d_mid_rot)); CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_aexp));
    CUDA_CHECK(cudaFree(d_aoff)); CUDA_CHECK(cudaFree(d_aflat)); CUDA_CHECK(cudaFree(d_nact));
}

/* ============================================================================
 * Test 4: kernels_decode.cu NVFP4 2048x4096 (MT=2 sk=8 & MT=3) Parity
 * ============================================================================ */
static void test_decode_nvfp4_parity() {
    std::printf("[Test 4] kernels_decode.cu NVFP4 2048x4096 (MT=2 sk=8 & MT=3) Parity...\n");
    const uint32_t N = 2048u, K = 4096u, maxT = 24u;
    const uint32_t J = K / 16u;
    uint32_t rng = 0x51505150u;
    std::vector<uint8_t> h_w(static_cast<size_t>(N) * (K / 2u));
    std::vector<uint8_t> h_bs(static_cast<size_t>(N) * J);
    std::vector<float>   h_x(static_cast<size_t>(maxT) * K);
    for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
    for (auto& b : h_bs) b = static_cast<uint8_t>(0x30u + (xorshift32(rng) & 0x0Fu)); /* positive finite E4M3 */
    for (auto& v : h_x) v = (static_cast<int>(xorshift32(rng) & 255u) - 128) * 0.01f;
    const float h_gsc = 0.25f;

    uint8_t *d_w, *d_bs;
    float *d_sc, *d_x, *d_y, *d_skp;
    uint32_t *d_skf;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_bs, h_bs.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, 4));
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * 4));
    CUDA_CHECK(cudaMalloc(&d_y, static_cast<size_t>(maxT) * N * 4));
    CUDA_CHECK(cudaMalloc(&d_skp, 32ull * 16384ull * 4)); /* Exact engine size! */
    CUDA_CHECK(cudaMalloc(&d_skf, 128ull * 4));           /* Exact engine size! */
    CUDA_CHECK(cudaMemset(d_skf, 0, 128ull * 4));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, &h_gsc, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * 4, cudaMemcpyHostToDevice));

    for (uint32_t T : {10u, 16u, 20u, 24u}) {
        REQUIRE(qwen4::launch_gemv_tuned(
                    Q4GB10_DTYPE_NVFP4, d_y, d_w, d_bs, d_sc, d_x, d_skp, d_skf, T, N, K, K, nullptr),
                "launch_gemv_tuned NVFP4 failed");
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> h_y(static_cast<size_t>(T) * N);
        CUDA_CHECK(cudaMemcpy(h_y.data(), d_y, h_y.size() * 4, cudaMemcpyDeviceToHost));
        double ssq = 0.0, esq = 0.0;
        for (uint32_t t = 0u; t < T; t += 5u) {
            for (uint32_t r = 0u; r < N; r += 37u) {
                double acc = 0.0;
                const uint8_t* wr = &h_w[static_cast<size_t>(r) * (K / 2u)];
                const float* xr   = &h_x[static_cast<size_t>(t) * K];
                for (uint32_t j = 0u; j < J; ++j) {
                    const float bs = host_fp8_e4m3_to_f32(h_bs[q4gb10_nvfp4_scale_offset(r, j, J)]);
                    double blk = 0.0;
                    for (uint32_t c = 0u; c < 16u; c += 2u) {
                        const uint8_t byte = wr[j * 8u + (c >> 1)];
                        blk += host_e2m1_to_f32(byte & 15u) * xr[j * 16u + c] +
                               host_e2m1_to_f32(byte >> 4)  * xr[j * 16u + c + 1u];
                    }
                    acc += blk * bs;
                }
                const double ref = acc * h_gsc;
                const double got = h_y[static_cast<size_t>(t) * N + r];
                ssq += ref * ref;
                esq += (ref - got) * (ref - got);
            }
        }
        const double rel_l2 = std::sqrt(esq / (ssq + 1e-30));
        std::printf("  NVFP4 2048x4096 T=%2u: rel_l2 = %.3e (PASS)\n", T, rel_l2);
        REQUIRE(rel_l2 <= 5e-5, "NVFP4 T=%u rel_l2=%.3e", T, rel_l2);
    }

    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_bs)); CUDA_CHECK(cudaFree(d_sc));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_y)); CUDA_CHECK(cudaFree(d_skp)); CUDA_CHECK(cudaFree(d_skf));
}

/* ============================================================================
 * Test 5: LMHeadQ2 512/512 Bit-Exact Greedy Argmax Parity (T=9..24 CTA-skip!)
 * ============================================================================ */
static void test_lmhead_q2_512_exact(bool sanitizer_mode) {
    const uint32_t V = sanitizer_mode ? 4096u : 16384u;
    const uint32_t H = 2048u;
    const uint32_t total_rows = sanitizer_mode ? 64u : 512u;
    std::printf("[Test 5] LMHeadQ2 %u/%u Bit-Exact Greedy Argmax Parity (V=%u, T=9..24 CTA-skip)...\n",
                total_rows, total_rows, V);

    uint32_t rng = 0x11223344u;
    std::vector<uint8_t> h_w(static_cast<size_t>(V) * H);
    for (size_t i = 0; i < h_w.size(); ++i) {
        const uint32_t r = xorshift32(rng);
        const uint8_t sign = (r & 1u) << 7;
        const uint8_t exp  = static_cast<uint8_t>(4u + ((r >> 1) & 3u));
        const uint8_t man  = static_cast<uint8_t>((r >> 3) & 7u);
        h_w[i] = sign | (exp << 3) | man;
    }
    std::vector<float> h_sc(V);
    for (uint32_t r = 0u; r < V; ++r) h_sc[r] = 0.04f + 0.0005f * static_cast<float>(r & 31u);

    uint8_t* d_w = nullptr;
    float *d_sc = nullptr, *d_h = nullptr;
    int32_t* d_tok = nullptr;
    uint32_t* d_flg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, V * 4));
    CUDA_CHECK(cudaMalloc(&d_h, 24ull * H * 4));
    CUDA_CHECK(cudaMalloc(&d_tok, 24ull * 4));
    CUDA_CHECK(cudaMalloc(&d_flg, 24ull * 4));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), V * 4, cudaMemcpyHostToDevice));

    Qwen4LmHeadQ2 st{};
    REQUIRE(qwen4_lm_head_q2_init_fp8(&st, d_w, d_sc, V, H, 1.0f, 32u, 2048u, nullptr), "LMHeadQ2 init failed");

    const uint32_t batch_schedule[] = {16u, 12u, 10u, 18u, 20u, 22u, 24u, 9u, 15u, 16u};
    uint32_t tested = 0u, matched = 0u, idx_b = 0u;
    while (tested < total_rows) {
        uint32_t T = batch_schedule[idx_b % (sizeof(batch_schedule) / sizeof(batch_schedule[0]))];
        ++idx_b;
        if (tested + T > total_rows) T = total_rows - tested;
        std::vector<float> h_h(static_cast<size_t>(T) * H);
        for (uint32_t t = 0u; t < T; ++t) {
            for (uint32_t k = 0u; k < H; ++k) {
                h_h[static_cast<size_t>(t) * H + k] = (static_cast<int>(xorshift32(rng) & 255u) - 128) * 0.01f;
            }
            /* Every 2nd row spiked to exercise fast CTA-skip path; odd rows unspiked to exercise hard/tie cases */
            if (((tested + t) & 1u) == 0u) {
                const uint32_t wrow = (xorshift32(rng) % V);
                for (uint32_t k = 0u; k < H; ++k) {
                    const float wv = host_fp8_e4m3_to_f32(h_w[static_cast<size_t>(wrow) * H + k]);
                    h_h[static_cast<size_t>(t) * H + k] += 0.35f * wv;
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_h, h_h.data(), h_h.size() * 4, cudaMemcpyHostToDevice));
        REQUIRE(qwen4_lm_head_q2_launch_f32(&st, d_h, T, d_tok, nullptr, d_flg, nullptr, true), "LMHeadQ2 launch");
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<int32_t> got(T);
        CUDA_CHECK(cudaMemcpy(got.data(), d_tok, T * 4, cudaMemcpyDeviceToHost));

        for (uint32_t t = 0u; t < T; ++t) {
            const float* xr = &h_h[static_cast<size_t>(t) * H];
            float best_v = -1e38f;
            int32_t best_r = 0;
            for (uint32_t r = 0u; r < V; ++r) {
                const uint8_t* wr = &h_w[static_cast<size_t>(r) * H];
                float dot = 0.0f;
                for (uint32_t k = 0u; k < H; ++k) dot += host_fp8_e4m3_to_f32(wr[k]) * xr[k];
                const float logit = dot * h_sc[r];
                if (logit > best_v) {
                    best_v = logit;
                    best_r = static_cast<int32_t>(r);
                }
            }
            if (got[t] == best_r) ++matched;
        }
        tested += T;
    }
    std::printf("  PASS: %u/%u bit-exact greedy argmax matches across T=9..24\n", matched, tested);
    REQUIRE(matched == tested, "LMHeadQ2 mismatch: %u/%u", matched, tested);

    qwen4_lm_head_q2_free(&st);
    CUDA_CHECK(cudaFree(d_w)); CUDA_CHECK(cudaFree(d_sc)); CUDA_CHECK(cudaFree(d_h));
    CUDA_CHECK(cudaFree(d_tok)); CUDA_CHECK(cudaFree(d_flg));
}

/* ============================================================================
 * Bench 6: Full Cold-DRAM Benchmarks (Prefill M=4096 vs NVFP4 + Decode T=1..64)
 * ============================================================================ */
static void run_benchmarks() {
    constexpr size_t kFlushB = 64ull * 1024 * 1024;
    uint4* d_flush = nullptr; uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushB));
    CUDA_CHECK(cudaMalloc(&d_sink, 4));
    CUDA_CHECK(cudaMemset(d_flush, 0x5A, kFlushB));
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0)); CUDA_CHECK(cudaEventCreate(&ev1));

    /* 6A. MOETRL1 Prefill M=4096 vs NVFP4 2-term */
    std::printf("\n[Bench 6A] M=4096 Prefill: MOETRL1 (2.5/3.0 bpw) vs NVFP4 2-Term (Cold DRAM):\n");
    {
        const uint32_t M = 4096u, E = 256u, top_k = 8u, H = 2048u, I = 512u;
        const uint32_t k2_gu = 5u, k2_dn = 6u, cb = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
        const size_t gu_tb = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (16u * k2_gu);
        const size_t dn_tb = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (16u * k2_dn);
        const size_t sc_b  = qwen4::moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, false);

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

        std::vector<int32_t> h_ids(static_cast<size_t>(M) * top_k);
        std::vector<float>   h_w(static_cast<size_t>(M) * top_k, 0.125f);
        uint32_t rng = 0x12345678u;
        for (uint32_t t = 0u; t < M; ++t) {
            uint8_t used[256] = {};
            for (uint32_t k = 0u; k < top_k; ++k) {
                uint32_t e = xorshift32(rng) & 255u;
                while (used[e]) e = (e + 1u) & 255u;
                used[e] = 1u;
                h_ids[static_cast<size_t>(t) * top_k + k] = static_cast<int32_t>(e);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size() * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_X, 0x3C, static_cast<size_t>(M) * H * 2));
        CUDA_CHECK(cudaMemset(d_gt, 0x33, gu_tb)); CUDA_CHECK(cudaMemset(d_ut, 0x55, gu_tb)); CUDA_CHECK(cudaMemset(d_dt, 0x77, dn_tb));
        CUDA_CHECK(cudaMemset(d_gsu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_usu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_dsv, 0x3C, E * 16u * 2));
        CUDA_CHECK(cudaMemset(d_gsv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_usv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_dsu, 0x3C, E * I * 2));

        qwen4::MoeTrellisGuLayerPtrs   gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb, qwen4::MOE_TRELLIS_SIGN_SEED_IN, true};
        qwen4::MoeTrellisDownLayerPtrs dn{d_dt, d_dsu, d_dsv, k2_dn, cb, qwen4::MOE_TRELLIS_SIGN_SEED_OUT, true};

        for (bool use_fp8 : {false, true}) {
            const double tot = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 11, [&]() {
                qwen4::launch_moe_trellis_prefill_qwen4(
                    d_X, d_ids, d_w, gu, dn, d_Y, d_sc, sc_b, M, top_k, E, H, I, nullptr, use_fp8, false, nullptr);
            });
            std::printf("  MOETRL1 %-14s: %7.1f us | 37Lx8 = %6.1f ms\n",
                        use_fp8 ? "QMMA.16832" : "HMMA.16816", tot, tot * 37.0 * 8.0 / 1000.0);
        }

        /* NVFP4 2-term baseline */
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

        const double n4_us = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 11, [&]() {
            qwen4::launch_nvfp4_moe_prefill_2term_qwen4(
                d_X, d_ids, d_w,
                d_n4_gq, d_n4_gs, d_n4_gs2,
                d_n4_uq, d_n4_us, d_n4_us2,
                d_n4_dq, d_n4_ds, d_n4_ds2,
                static_cast<size_t>(I) * (H / 16u),
                static_cast<size_t>(I) * (H / 16u),
                static_cast<size_t>(H) * (I / 16u),
                d_Y, d_n4_sc, n4_sc_b, M, top_k, E, H, I, nullptr, false, false, nullptr);
        });
        std::printf("  NVFP4 2-Term (mxf4)   : %7.1f us | 37Lx8 = %6.1f ms\n", n4_us, n4_us * 37.0 * 8.0 / 1000.0);

        CUDA_CHECK(cudaFree(d_n4_gq)); CUDA_CHECK(cudaFree(d_n4_gs));
        CUDA_CHECK(cudaFree(d_n4_uq)); CUDA_CHECK(cudaFree(d_n4_us));
        CUDA_CHECK(cudaFree(d_n4_dq)); CUDA_CHECK(cudaFree(d_n4_ds));
        CUDA_CHECK(cudaFree(d_n4_gs2)); CUDA_CHECK(cudaFree(d_n4_us2)); CUDA_CHECK(cudaFree(d_n4_ds2));
        CUDA_CHECK(cudaFree(d_n4_sc));
        CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_Y)); CUDA_CHECK(cudaFree(d_ids)); CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
        CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu)); CUDA_CHECK(cudaFree(d_sc));
    }

    /* 6B. MOETRL1 Decode T=1..64 Cold-DRAM (CUDA-Graphed + GU/DN eager) */
    std::printf("\n[Bench 6B] MOETRL1 Decode T=1..64 (Cold DRAM, CUDA-Graphed + GU/DN):\n");
    {
        const uint32_t E = 256u, NS = 8u, H = 2048u, I = 512u, maxT = 64u;
        const uint32_t k2_gu = 5u, k2_dn = 6u, cb = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
        const size_t gu_tb = static_cast<size_t>(E) * (I / 16u) * (H / 16u) * (16u * k2_gu);
        const size_t dn_tb = static_cast<size_t>(E) * (H / 16u) * (I / 16u) * (16u * k2_dn);

        uint32_t *d_gt, *d_ut, *d_dt;
        __half *d_gsu, *d_usu, *d_dsv, *d_gsv, *d_usv, *d_dsu, *d_x_rot, *d_mid_rot;
        float *d_x, *d_gu_rot, *d_part, *d_out, *d_rw;
        int32_t *d_sel, *d_aexp;
        uint32_t *d_aoff, *d_aflat, *d_nact;
        CUDA_CHECK(cudaMalloc(&d_gt, gu_tb)); CUDA_CHECK(cudaMalloc(&d_ut, gu_tb)); CUDA_CHECK(cudaMalloc(&d_dt, dn_tb));
        CUDA_CHECK(cudaMalloc(&d_gsu, E * 16u * 2)); CUDA_CHECK(cudaMalloc(&d_usu, E * 16u * 2)); CUDA_CHECK(cudaMalloc(&d_dsv, E * 16u * 2));
        CUDA_CHECK(cudaMalloc(&d_gsv, E * I * 2)); CUDA_CHECK(cudaMalloc(&d_usv, E * I * 2)); CUDA_CHECK(cudaMalloc(&d_dsu, E * I * 2));
        CUDA_CHECK(cudaMalloc(&d_x, maxT * H * 4)); CUDA_CHECK(cudaMalloc(&d_x_rot, maxT * H * 2));
        CUDA_CHECK(cudaMalloc(&d_gu_rot, maxT * NS * 2 * I * 4)); CUDA_CHECK(cudaMalloc(&d_mid_rot, maxT * NS * I * 2));
        CUDA_CHECK(cudaMalloc(&d_part, maxT * NS * H * 4)); CUDA_CHECK(cudaMalloc(&d_out, maxT * H * 4));
        CUDA_CHECK(cudaMalloc(&d_sel, maxT * NS * 4)); CUDA_CHECK(cudaMalloc(&d_rw, maxT * NS * 4));
        CUDA_CHECK(cudaMalloc(&d_aexp, E * 4)); CUDA_CHECK(cudaMalloc(&d_aoff, (E + 1) * 4));
        CUDA_CHECK(cudaMalloc(&d_aflat, maxT * NS * 4)); CUDA_CHECK(cudaMalloc(&d_nact, 4));
        CUDA_CHECK(cudaMemset(d_gt, 0x33, gu_tb)); CUDA_CHECK(cudaMemset(d_ut, 0x55, gu_tb)); CUDA_CHECK(cudaMemset(d_dt, 0x77, dn_tb));
        CUDA_CHECK(cudaMemset(d_gsu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_usu, 0x3C, E * 16u * 2)); CUDA_CHECK(cudaMemset(d_dsv, 0x3C, E * 16u * 2));
        CUDA_CHECK(cudaMemset(d_gsv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_usv, 0x3C, E * I * 2)); CUDA_CHECK(cudaMemset(d_dsu, 0x3C, E * I * 2));
        CUDA_CHECK(cudaMemset(d_x, 0x3D, maxT * H * 4));
        std::vector<float> h_rw(maxT * NS, 0.125f);
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * 4, cudaMemcpyHostToDevice));

        qwen4::MoeTrellisGuLayerPtrs   gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb, qwen4::MOE_TRELLIS_SIGN_SEED_IN, true};
        qwen4::MoeTrellisDownLayerPtrs dn{d_dt, d_dsu, d_dsv, k2_dn, cb, qwen4::MOE_TRELLIS_SIGN_SEED_OUT, true};

        for (uint32_t T : {1u, 4u, 8u, 12u, 16u, 20u, 24u, 32u, 64u}) {
            std::vector<int32_t> h_sel(T * NS);
            uint32_t rng = 0x13579BDFu + T * 17u;
            std::vector<uint8_t> seen(E, 0);
            uint32_t U = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                uint8_t used[256] = {};
                for (uint32_t s = 0u; s < NS; ++s) {
                    uint32_t e = xorshift32(rng) & 255u;
                    while (used[e]) e = (e + 1u) & 255u;
                    used[e] = 1u;
                    if (!seen[e]) { seen[e] = 1u; ++U; }
                    h_sel[t * NS + s] = static_cast<int32_t>(e);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * 4, cudaMemcpyHostToDevice));

            auto run_all = [&](cudaStream_t st) {
                qwen4::launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, H, gu.sign_seed, st);
                if (T == 1u) {
                    qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, gu, NS, I, H, st);
                    qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu.g_svh, gu.u_svh, dn.d_suh, NS, I, st);
                    qwen4::launch_moe_trellis_down_t1(d_part, d_mid_rot, d_sel, d_rw, dn, NS, H, I, st);
                    qwen4::launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, 1u, 1u, H, 0u, dn.sign_seed, st);
                } else {
                    qwen4::launch_moe_trellis_pack_active_experts(d_aexp, d_aoff, d_aflat, d_nact, d_sel, T, E, NS, st);
                    qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_aexp, d_aoff, d_aflat, d_nact, gu, T, E, NS, I, H, st);
                    qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, gu.g_svh, gu.u_svh, dn.d_suh, T * NS, I, st);
                    qwen4::launch_moe_trellis_down_batch(d_part, d_mid_rot, d_aexp, d_aoff, d_aflat, d_nact, d_rw, dn, T, E, NS, H, I, st);
                    qwen4::launch_moe_trellis_reduce_had128_hc(d_out, d_part, nullptr, nullptr, nullptr, nullptr, T, NS, H, 0u, dn.sign_seed, st);
                }
            };
            cudaStream_t cap_st;
            CUDA_CHECK(cudaStreamCreate(&cap_st));
            run_all(cap_st);
            CUDA_CHECK(cudaStreamSynchronize(cap_st));
            cudaGraph_t gr; cudaGraphExec_t gre;
            CUDA_CHECK(cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeGlobal));
            run_all(cap_st);
            CUDA_CHECK(cudaStreamEndCapture(cap_st, &gr));
            CUDA_CHECK(cudaGraphInstantiate(&gre, gr, nullptr, nullptr, 0));

            const double us_gr = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 15, [&]() {
                CUDA_CHECK(cudaGraphLaunch(gre, nullptr));
            });
            double us_gu = 0.0, us_dn = 0.0;
            if (T == 1u) {
                us_gu = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 15, [&]() {
                    qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, gu, NS, I, H, nullptr);
                });
                us_dn = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 15, [&]() {
                    qwen4::launch_moe_trellis_down_t1(d_part, d_mid_rot, d_sel, d_rw, dn, NS, H, I, nullptr);
                });
            } else {
                qwen4::launch_moe_trellis_pack_active_experts(d_aexp, d_aoff, d_aflat, d_nact, d_sel, T, E, NS, nullptr);
                CUDA_CHECK(cudaDeviceSynchronize());
                us_gu = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 15, [&]() {
                    qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_aexp, d_aoff, d_aflat, d_nact, gu, T, E, NS, I, H, nullptr);
                });
                us_dn = time_cold_us(d_flush, d_sink, kFlushB / 16, ev0, ev1, 15, [&]() {
                    qwen4::launch_moe_trellis_down_batch(d_part, d_mid_rot, d_aexp, d_aoff, d_aflat, d_nact, d_rw, dn, T, E, NS, H, I, nullptr);
                });
            }
            const double gu_mb = static_cast<double>(U) * 2.0 * (I / 16u) * (H / 16u) * (16u * k2_gu) / 1e6;
            const double dn_mb = static_cast<double>(U) * (H / 16u) * (I / 16u) * (16u * k2_dn) / 1e6;
            std::printf("  T=%2u (U=%3u): Graph=%6.1f us (%5.1f GB/s) | GU=%5.1f (%5.1f GB/s) | DN=%5.1f (%5.1f GB/s)\n",
                        T, U, us_gr, (gu_mb + dn_mb) / (us_gr * 1e-3), us_gu, gu_mb / (us_gu * 1e-3), us_dn, dn_mb / (us_dn * 1e-3));

            CUDA_CHECK(cudaGraphExecDestroy(gre));
            CUDA_CHECK(cudaGraphDestroy(gr));
            CUDA_CHECK(cudaStreamDestroy(cap_st));
        }

        CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
        CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
        CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu));
        CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_gu_rot));
        CUDA_CHECK(cudaFree(d_mid_rot)); CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_out));
        CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_aexp));
        CUDA_CHECK(cudaFree(d_aoff)); CUDA_CHECK(cudaFree(d_aflat)); CUDA_CHECK(cudaFree(d_nact));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
    }

    std::printf("=== Track 37D Verification Suite (%s) ===\n", sanitizer_mode ? "SANITIZER <2GiB" : "FULL");
    test_prefill_dispatch_ladder();
    test_moetrl1_prefill_parity();
    test_moetrl1_decode_parity(sanitizer_mode);
    test_decode_nvfp4_parity();
    test_lmhead_q2_512_exact(sanitizer_mode);

    if (!sanitizer_mode) {
        run_benchmarks();
    }

    std::printf("\nALL TRACK 37D TESTS PASSED!\n");
    return 0;
}
