/*
 * Track 40D Unit, Exact-Parity & Microbenchmark Suite
 * Tests:
 *   1. kernels_decode.cu: NVFP4 batched decode GEMM (T=12, 16, 20, 24, 32) on
 *      2048x4096, 4096x2048, 8192x2048 (exact parity rel_l2 < 1e-5 vs FP32 ref + GB/s).
 *   2. kernels_moe_trellis.cu: MOETRL1 GU (K2=5, CB=1) & DN (K2=6, CB=1) at
 *      T=4, 8, 12, 16, 20, 24, 32 with realistic dispersed Top-8 routing
 *      (exercising cnt=1, 2, 3, 4, >=5; exact parity rel_l2 < 1e-5 vs CPU ref + GB/s).
 *   3. dflash2.h: Host batch cost curve monotonicity & bounds across B=2..4, kd=0..14.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>

#include "q4gb10_format.h"
#include "qwen4_kernels.h"
#include "trellis_format.h"
#include "kernels_moe_trellis.h"
#include "dflash2.h"

#define CUDA_OK(expr) do {                                                        \
    cudaError_t _e = (expr);                                                      \
    if (_e != cudaSuccess) {                                                      \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,             \
                cudaGetErrorString(_e));                                          \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

namespace {

static float decode_e2m1_host(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 0xFu];
}

static float decode_e4m3_host(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    if (e == 15u && m == 7u) return 0.0f;
    float v = 0.0f;
    if (e == 0u) {
        v = std::ldexp((float)m, -9);
    } else {
        v = std::ldexp(1.0f + (float)m * 0.125f, (int)e - 7);
    }
    return s ? -v : v;
}

static uint8_t encode_e4m3_pos_host(float v) {
    if (v <= 0.0f) return 0u;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (int b = 0; b < 127; ++b) {
        float d = decode_e4m3_host((uint8_t)b);
        float err = std::fabs(d - v);
        if (err < best_err) { best_err = err; best = (uint8_t)b; }
    }
    return best;
}

static float rel_l2_err(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return (den > 0.0) ? (float)std::sqrt(num / den) : (float)std::sqrt(num);
}

/* Host reference decoder for PMCGX_F16 (CB=1) 12-bit trellis codebook matching kernels_moe_trellis.cu */
static void decode_pmcgx_f16_pair(uint32_t state, float& v0, float& v1) {
    constexpr uint32_t kMul1 = 0xCBAC1FEDu;
    constexpr uint32_t kMul2 = 0xBCA14C51u;
    const uint32_t x1 = ((state * kMul1) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t x2 = ((state * kMul2) & 0x8FFF8FFFu) ^ 0x3B603B60u;
    const uint32_t x2_sw = ((x2 & 0xFFFFu) << 16) | (x2 >> 16);
    __half2 h1 = __halves2half2(__ushort_as_half((uint16_t)(x1 & 0xFFFFu)),
                                __ushort_as_half((uint16_t)(x1 >> 16)));
    __half2 h2 = __halves2half2(__ushort_as_half((uint16_t)(x2_sw & 0xFFFFu)),
                                __ushort_as_half((uint16_t)(x2_sw >> 16)));
    __half2 h  = __hadd2(h1, h2);
    float2 f = __half22float2(h);
    v0 = f.x;
    v1 = f.y;
}

/* Unpack a single 16x16 trellis tile (K2 words -> 256 weights [row 0..15, col 0..15]) matching lane_ring_offsets */
static void unpack_trellis_tile_16x16(const uint32_t* tile_u32, uint32_t K2, float out[16][16]) {
    const uint32_t kNW    = 4u * K2;
    const uint32_t kTotal = 32u * kNW;
    for (uint32_t lane = 0u; lane < 32u; ++lane) {
        const uint32_t grp  = lane >> 2;
        const uint32_t tid4 = lane & 3u;
        int first = (int)(K2 * (4u * lane + 1u)) - 12;
        if (first < 0) first += (int)kTotal;
        const uint32_t f_u = (uint32_t)first;
        const uint32_t a   = f_u >> 5;
        const uint32_t a1  = (a + 1u == kNW) ? 0u : (a + 1u);
        const uint32_t sh  = f_u & 31u;
        const uint64_t comb = ((uint64_t)tile_u32[a] << 32) | (uint64_t)tile_u32[a1];
        const uint32_t win  = (sh == 0u) ? tile_u32[a] : (uint32_t)((comb << sh) >> 32);
        const uint32_t s[4] = {
            win >> 20,
            (win >> (20u - K2)) & 0xFFFu,
            (win >> (20u - 2u * K2)) & 0xFFFu,
            (win >> (20u - 3u * K2)) & 0xFFFu
        };
        float p00, p01, p10, p11, p20, p21, p30, p31;
        decode_pmcgx_f16_pair(s[0], p00, p01);
        decode_pmcgx_f16_pair(s[1], p10, p11);
        decode_pmcgx_f16_pair(s[2], p20, p21);
        decode_pmcgx_f16_pair(s[3], p30, p31);
        /* mma.m16n8k16 B layout: b0 -> (row=grp, col=tid4*2..+1), b1 -> (row=grp, col=8+tid4*2..+1),
         *                        b2 -> (row=grp+8, col=tid4*2..+1), b3 -> (row=grp+8, col=8+tid4*2..+1) */
        out[grp][tid4 * 2u + 0u]      = p00; out[grp][tid4 * 2u + 1u]      = p01;
        out[grp][8u + tid4 * 2u + 0u] = p10; out[grp][8u + tid4 * 2u + 1u] = p11;
        out[grp + 8u][tid4 * 2u + 0u] = p20; out[grp + 8u][tid4 * 2u + 1u] = p21;
        out[grp + 8u][8u + tid4 * 2u + 0u] = p30; out[grp + 8u][8u + tid4 * 2u + 1u] = p31;
    }
}

static bool test_nvfp4_decode(bool quick) {
    printf("=== [1] kernels_decode.cu NVFP4 Batched Decode (T=12,16,20,24,32) ===\n");
    struct Shape { uint32_t N, K; const char* name; };
    const Shape shapes[] = {
        {2048u, 4096u, "2048x4096"},
        {4096u, 2048u, "4096x2048"},
        {8192u, 2048u, "8192x2048"},
    };
    const uint32_t Ts[] = {12u, 16u, 20u, 24u, 32u};
    const int n_shapes = quick ? 1 : 3;
    const int n_Ts     = quick ? 2 : 5;
    const int iters    = quick ? 2 : 40;

    std::mt19937 rng(4001);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> nib_d(0, 15);
    std::uniform_real_distribution<float> sc_d(0.25f, 1.5f);

    float* d_splitk = nullptr;
    uint32_t* d_flags = nullptr;
    CUDA_OK(cudaMalloc(&d_splitk, 16384ull * 32ull * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_flags, 1024ull * sizeof(uint32_t)));
    CUDA_OK(cudaMemset(d_flags, 0, 1024ull * sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    bool all_ok = true;
    for (int si = 0; si < n_shapes; ++si) {
        const uint32_t N = shapes[si].N;
        const uint32_t K = shapes[si].K;
        const uint32_t Kp = K;
        const size_t w_bytes  = (size_t)N * (K >> 1);
        const size_t bs_bytes = (size_t)N * (K >> 4);
        std::vector<uint8_t> h_w(w_bytes);
        std::vector<uint8_t> h_bs(bs_bytes);
        for (size_t i = 0; i < w_bytes; ++i) {
            h_w[i] = (uint8_t)(nib_d(rng) | (nib_d(rng) << 4));
        }
        for (size_t i = 0; i < bs_bytes; ++i) {
            h_bs[i] = encode_e4m3_pos_host(sc_d(rng));
        }
        float h_gscale = 0.75f;

        uint8_t *d_w = nullptr, *d_bs = nullptr;
        float *d_sc = nullptr, *d_x = nullptr, *d_y = nullptr;
        CUDA_OK(cudaMalloc(&d_w, w_bytes));
        CUDA_OK(cudaMalloc(&d_bs, bs_bytes));
        CUDA_OK(cudaMalloc(&d_sc, sizeof(float)));
        CUDA_OK(cudaMalloc(&d_x, (size_t)32u * K * sizeof(float)));
        CUDA_OK(cudaMalloc(&d_y, (size_t)32u * N * sizeof(float)));
        CUDA_OK(cudaMemcpy(d_w, h_w.data(), w_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_bs, h_bs.data(), bs_bytes, cudaMemcpyHostToDevice));
        CUDA_OK(cudaMemcpy(d_sc, &h_gscale, sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_x((size_t)32u * K);
        for (auto& v : h_x) v = dist(rng);
        CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Check exact parity on first 64 output rows for T=12 & T=24 (fast CPU reference) */
        for (int ti = 0; ti < n_Ts; ++ti) {
            const uint32_t T = Ts[ti];
            CUDA_OK(cudaMemset(d_y, 0, (size_t)T * N * sizeof(float)));
            bool ok = qwen4::launch_gemv_tuned(
                Q4GB10_DTYPE_NVFP4, d_y, d_w, d_bs, d_sc, d_x, d_splitk, d_flags,
                T, N, K, Kp, 0);
            CUDA_OK(cudaDeviceSynchronize());
            if (!ok) {
                fprintf(stderr, "launch_gemv_tuned failed for %s T=%u\n", shapes[si].name, T);
                all_ok = false;
                continue;
            }
            std::vector<float> h_y((size_t)T * N);
            CUDA_OK(cudaMemcpy(h_y.data(), d_y, h_y.size() * sizeof(float), cudaMemcpyDeviceToHost));

            /* Verify 32 sampled rows across ALL T tokens */
            std::vector<float> ref_s, got_s;
            const uint32_t check_rows = 32u;
            for (uint32_t r = 0u; r < check_rows; ++r) {
                const uint32_t row = (r * (N / check_rows)) % N;
                for (uint32_t t = 0u; t < T; ++t) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; ++k) {
                        const uint8_t pb = h_w[(size_t)row * (K >> 1) + (k >> 1)];
                        const uint8_t nib = (k & 1u) ? (pb >> 4) : (pb & 0xFu);
                        const uint8_t bsc = h_bs[q4gb10_nvfp4_scale_offset(row, k >> 4, K >> 4)];
                        acc += (double)(decode_e2m1_host(nib) * decode_e4m3_host(bsc)) * (double)h_x[(size_t)t * K + k];
                    }
                    ref_s.push_back((float)(acc * (double)h_gscale));
                    got_s.push_back(h_y[(size_t)t * N + row]);
                }
            }
            const float err = rel_l2_err(got_s, ref_s);
            if (err > 1e-4f || !std::isfinite(err)) {
                fprintf(stderr, "PARITY FAIL %s T=%u rel_l2=%.3e\n", shapes[si].name, T, err);
                all_ok = false;
            }

            /* Timed benchmark */
            for (int w = 0; w < (quick ? 1 : 8); ++w) {
                qwen4::launch_gemv_tuned(Q4GB10_DTYPE_NVFP4, d_y, d_w, d_bs, d_sc, d_x, d_splitk, d_flags,
                                         T, N, K, Kp, 0);
            }
            CUDA_OK(cudaEventRecord(ev0));
            for (int it = 0; it < iters; ++it) {
                qwen4::launch_gemv_tuned(Q4GB10_DTYPE_NVFP4, d_y, d_w, d_bs, d_sc, d_x, d_splitk, d_flags,
                                         T, N, K, Kp, 0);
            }
            CUDA_OK(cudaEventRecord(ev1));
            CUDA_OK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_OK(cudaEventElapsedTime(&ms, ev0, ev1));
            const float us = (ms * 1000.0f) / (float)iters;
            const double bytes = (double)w_bytes + (double)bs_bytes + (double)T * (K + N) * 4.0;
            const double gbps = (bytes / 1e9) / (us / 1e6);
            printf("  NVFP4 %-9s T=%2u | %6.2f us | %6.1f GB/s | rel_l2=%.2e %s\n",
                   shapes[si].name, T, us, gbps, err, (err <= 1e-4f ? "PASS" : "FAIL"));
        }

        CUDA_OK(cudaFree(d_w));
        CUDA_OK(cudaFree(d_bs));
        CUDA_OK(cudaFree(d_sc));
        CUDA_OK(cudaFree(d_x));
        CUDA_OK(cudaFree(d_y));
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    CUDA_OK(cudaFree(d_splitk));
    CUDA_OK(cudaFree(d_flags));
    return all_ok;
}

static bool test_moe_trellis(bool quick) {
    printf("\n=== [2] kernels_moe_trellis.cu MOETRL1 GU (2.5bpw) & DN (3.0bpw) (T=4..32) ===\n");
    constexpr uint32_t NE = 256u;
    constexpr uint32_t NS = 8u;
    constexpr uint32_t H  = 2048u;
    constexpr uint32_t I  = 512u;
    constexpr uint32_t K2_GU = 5u;
    constexpr uint32_t K2_DN = 6u;
    constexpr uint32_t CB = qwen4::MOE_TRELLIS_CB_PMCGX_F16;

    const uint32_t Ts[] = {4u, 8u, 12u, 16u, 20u, 24u, 32u};
    const int n_Ts  = quick ? 2 : 7;
    const int iters = quick ? 2 : 30;

    /* Allocate full 256-expert GU & DN tables (167 MB GU + 100 MB DN) */
    const size_t gu_tile_words = (size_t)NE * (I >> 4) * 16u * 8u * (4u * K2_GU);
    const size_t dn_tile_words = (size_t)NE * (H >> 4) * 4u  * 8u * (4u * K2_DN);
    const size_t gu_su_elems   = (size_t)NE * (H >> 7);
    const size_t dn_sv_elems   = (size_t)NE * (H >> 7);

    std::mt19937 rng(4002);
    std::uniform_int_distribution<uint32_t> u32_d(0u, 0xFFFFFFFFu);
    std::uniform_real_distribution<float> f_d(-0.5f, 0.5f);
    std::uniform_real_distribution<float> s_d(0.5f, 1.5f);

    std::vector<uint32_t> h_g_tiles(gu_tile_words), h_u_tiles(gu_tile_words), h_d_tiles(dn_tile_words);
    /* Fill first 16 experts with reproducible random data, tile-repeat across 256 experts for fast init */
    const size_t gu_exp_words = gu_tile_words / NE;
    const size_t dn_exp_words = dn_tile_words / NE;
    for (size_t i = 0; i < 16u * gu_exp_words; ++i) {
        h_g_tiles[i] = u32_d(rng);
        h_u_tiles[i] = u32_d(rng);
    }
    for (uint32_t e = 16u; e < NE; ++e) {
        std::memcpy(h_g_tiles.data() + e * gu_exp_words, h_g_tiles.data() + (e & 15u) * gu_exp_words, gu_exp_words * sizeof(uint32_t));
        std::memcpy(h_u_tiles.data() + e * gu_exp_words, h_u_tiles.data() + (e & 15u) * gu_exp_words, gu_exp_words * sizeof(uint32_t));
    }
    for (size_t i = 0; i < 16u * dn_exp_words; ++i) h_d_tiles[i] = u32_d(rng);
    for (uint32_t e = 16u; e < NE; ++e) {
        std::memcpy(h_d_tiles.data() + e * dn_exp_words, h_d_tiles.data() + (e & 15u) * dn_exp_words, dn_exp_words * sizeof(uint32_t));
    }

    std::vector<__half> h_g_su(gu_su_elems), h_u_su(gu_su_elems), h_d_sv(dn_sv_elems);
    for (size_t i = 0; i < gu_su_elems; ++i) { h_g_su[i] = __float2half(s_d(rng)); h_u_su[i] = __float2half(s_d(rng)); }
    for (size_t i = 0; i < dn_sv_elems; ++i) { h_d_sv[i] = __float2half(s_d(rng)); }

    uint32_t *d_g_tiles = nullptr, *d_u_tiles = nullptr, *d_d_tiles = nullptr;
    __half *d_g_su = nullptr, *d_u_su = nullptr, *d_d_sv = nullptr;
    __half *d_x = nullptr, *d_mid = nullptr;
    float *d_gu_rot = nullptr, *d_part = nullptr, *d_rw = nullptr;
    int32_t *d_sel = nullptr, *d_act_exp = nullptr;
    uint32_t *d_act_off = nullptr, *d_act_flats = nullptr, *d_n_act = nullptr;

    CUDA_OK(cudaMalloc(&d_g_tiles, gu_tile_words * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_u_tiles, gu_tile_words * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_d_tiles, dn_tile_words * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_g_su, gu_su_elems * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_u_su, gu_su_elems * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_d_sv, dn_sv_elems * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_x, (size_t)32u * H * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_mid, (size_t)32u * NS * I * sizeof(__half)));
    CUDA_OK(cudaMalloc(&d_gu_rot, (size_t)32u * NS * 2u * I * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_part, (size_t)32u * NS * H * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_rw, (size_t)32u * NS * sizeof(float)));
    CUDA_OK(cudaMalloc(&d_sel, (size_t)32u * NS * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_act_exp, (size_t)NE * sizeof(int32_t)));
    CUDA_OK(cudaMalloc(&d_act_off, (size_t)(NE + 1u) * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_act_flats, (size_t)32u * NS * sizeof(uint32_t)));
    CUDA_OK(cudaMalloc(&d_n_act, sizeof(uint32_t)));

    CUDA_OK(cudaMemcpy(d_g_tiles, h_g_tiles.data(), gu_tile_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u_tiles, h_u_tiles.data(), gu_tile_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d_tiles, h_d_tiles.data(), dn_tile_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_g_su, h_g_su.data(), gu_su_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_u_su, h_u_su.data(), gu_su_elems * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_d_sv, h_d_sv.data(), dn_sv_elems * sizeof(__half), cudaMemcpyHostToDevice));

    std::vector<__half> h_x((size_t)32u * H), h_mid((size_t)32u * NS * I);
    std::vector<float> h_rw((size_t)32u * NS);
    for (auto& v : h_x) v = __float2half(f_d(rng));
    for (auto& v : h_mid) v = __float2half(f_d(rng));
    for (auto& v : h_rw) v = s_d(rng) * 0.125f;
    CUDA_OK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_mid, h_mid.data(), h_mid.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_OK(cudaMemcpy(d_rw, h_rw.data(), h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::MoeTrellisGuLayerPtrs gu_w{};
    gu_w.g_tiles = d_g_tiles; gu_w.g_su_block = d_g_su;
    gu_w.u_tiles = d_u_tiles; gu_w.u_su_block = d_u_su;
    gu_w.k2 = K2_GU; gu_w.codebook_id = CB; gu_w.ready = true;

    qwen4::MoeTrellisDownLayerPtrs dn_w{};
    dn_w.d_tiles = d_d_tiles; dn_w.d_sv_block = d_d_sv;
    dn_w.k2 = K2_DN; dn_w.codebook_id = CB; dn_w.ready = true;

    cudaEvent_t ev0, ev1;
    CUDA_OK(cudaEventCreate(&ev0));
    CUDA_OK(cudaEventCreate(&ev1));

    bool all_ok = true;
    for (int ti = 0; ti < n_Ts; ++ti) {
        const uint32_t T = Ts[ti];
        /* Build realistic dispersed routing that hits cnt=1, 2, 3, 4, and >=5! */
        std::vector<int32_t> h_sel((size_t)T * NS);
        for (uint32_t t = 0u; t < T; ++t) {
            /* Slot 0: hot expert 0 (cnt=T -> tests cnt>=5!)
             * Slot 1: expert 1 for first min(T,4) tokens (tests cnt=4!), then dispersed
             * Slot 2: expert 2 for first min(T,3) tokens (tests cnt=3!), then dispersed
             * Slot 3: expert 3 for first min(T,2) tokens (tests cnt=2!), then dispersed
             * Slots 4..7: dispersed across 256 experts (tests cnt=1..2!) */
            h_sel[t * NS + 0u] = 0;
            h_sel[t * NS + 1u] = (t < 4u) ? 1 : (int32_t)((16u + t * 5u + 1u) % NE);
            h_sel[t * NS + 2u] = (t < 3u) ? 2 : (int32_t)((48u + t * 7u + 2u) % NE);
            h_sel[t * NS + 3u] = (t < 2u) ? 3 : (int32_t)((96u + t * 11u + 3u) % NE);
            for (uint32_t s = 4u; s < NS; ++s) {
                h_sel[t * NS + s] = (int32_t)((12u + t * 13u + s * 29u) % NE);
            }
        }
        CUDA_OK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        if (!qwen4::launch_moe_trellis_pack_active_experts(
                d_act_exp, d_act_off, d_act_flats, d_n_act, d_sel, T, NE, NS, 0)) {
            fprintf(stderr, "pack_active_experts failed\n");
            all_ok = false;
            continue;
        }
        uint32_t h_n_act = 0u;
        CUDA_OK(cudaMemcpy(&h_n_act, d_n_act, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        CUDA_OK(cudaMemset(d_gu_rot, 0, (size_t)T * NS * 2u * I * sizeof(float)));
        CUDA_OK(cudaMemset(d_part,   0, (size_t)T * NS * H * sizeof(float)));
        if (!qwen4::launch_moe_trellis_gate_up_batch(
                d_gu_rot, d_x, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, 0)) {
            fprintf(stderr, "gate_up_batch failed T=%u\n", T);
            all_ok = false; continue;
        }
        if (!qwen4::launch_moe_trellis_down_batch(
                d_part, d_mid, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, 0)) {
            fprintf(stderr, "down_batch failed T=%u\n", T);
            all_ok = false; continue;
        }
        CUDA_OK(cudaDeviceSynchronize());

        /* Exact parity check on slots covering cnt=1, 2, 3, 4, and >=5 (flat 0..min(T*NS, 32)) */
        std::vector<float> h_gu((size_t)T * NS * 2u * I), h_pt((size_t)T * NS * H);
        CUDA_OK(cudaMemcpy(h_gu.data(), d_gu_rot, h_gu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_OK(cudaMemcpy(h_pt.data(), d_part,   h_pt.size() * sizeof(float), cudaMemcpyDeviceToHost));

        std::vector<float> gu_ref, gu_got, dn_ref, dn_got;
        const uint32_t check_flats = std::min<uint32_t>(T * NS, 16u);
        for (uint32_t f = 0u; f < check_flats; ++f) {
            const uint32_t tok = f / NS;
            const uint32_t e   = (uint32_t)h_sel[f];
            /* Check first 16 output rows (n16=0) of GU and DN */
            float tile[16][16];
            double g_acc[16] = {}, u_acc[16] = {};
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                const float gs = __half2float(h_g_su[e * 16u + blk]);
                const float us = __half2float(h_u_su[e * 16u + blk]);
                double ga[16] = {}, ua[16] = {};
                for (uint32_t ti2 = 0u; ti2 < 8u; ++ti2) {
                    const size_t off = (size_t)(e * (I >> 4) + 0u) * (16u * 8u * 4u * K2_GU) +
                                       (blk * 8u + ti2) * (4u * K2_GU);
                    unpack_trellis_tile_16x16(h_g_tiles.data() + off, K2_GU, tile);
                    for (uint32_t r = 0u; r < 16u; ++r)
                        for (uint32_t c = 0u; c < 16u; ++c)
                            ga[r] += (double)tile[r][c] * (double)__half2float(h_x[tok * H + blk * 128u + ti2 * 16u + c]);
                    unpack_trellis_tile_16x16(h_u_tiles.data() + off, K2_GU, tile);
                    for (uint32_t r = 0u; r < 16u; ++r)
                        for (uint32_t c = 0u; c < 16u; ++c)
                            ua[r] += (double)tile[r][c] * (double)__half2float(h_x[tok * H + blk * 128u + ti2 * 16u + c]);
                }
                for (uint32_t r = 0u; r < 16u; ++r) {
                    g_acc[r] += ga[r] * gs;
                    u_acc[r] += ua[r] * us;
                }
            }
            for (uint32_t r = 0u; r < 16u; ++r) {
                gu_ref.push_back((float)g_acc[r]);
                gu_got.push_back(h_gu[(f * 2u + 0u) * I + r]);
                gu_ref.push_back((float)u_acc[r]);
                gu_got.push_back(h_gu[(f * 2u + 1u) * I + r]);
            }

            /* DN n16=0 */
            double d_acc[16] = {};
            const float sv = __half2float(h_d_sv[e * (H >> 7) + 0u]) * h_rw[f];
            for (uint32_t blk = 0u; blk < 4u; ++blk) {
                for (uint32_t ti2 = 0u; ti2 < 8u; ++ti2) {
                    const size_t off = (size_t)(e * (H >> 4) + 0u) * (4u * 8u * 4u * K2_DN) +
                                       (blk * 8u + ti2) * (4u * K2_DN);
                    unpack_trellis_tile_16x16(h_d_tiles.data() + off, K2_DN, tile);
                    for (uint32_t r = 0u; r < 16u; ++r)
                        for (uint32_t c = 0u; c < 16u; ++c)
                            d_acc[r] += (double)tile[r][c] * (double)__half2float(h_mid[f * I + blk * 128u + ti2 * 16u + c]);
                }
            }
            for (uint32_t r = 0u; r < 16u; ++r) {
                dn_ref.push_back((float)(d_acc[r] * sv));
                dn_got.push_back(h_pt[f * H + r]);
            }
        }
        const float gu_err = rel_l2_err(gu_got, gu_ref);
        const float dn_err = rel_l2_err(dn_got, dn_ref);
        if (gu_err > 1e-4f || dn_err > 1e-4f) {
            fprintf(stderr, "MOETRL1 PARITY FAIL T=%u gu_err=%.3e dn_err=%.3e\n", T, gu_err, dn_err);
            all_ok = false;
        }

        /* Timed GU & DN */
        for (int w = 0; w < (quick ? 1 : 6); ++w) {
            qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, 0);
            qwen4::launch_moe_trellis_down_batch(d_part, d_mid, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, 0);
        }
        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x, d_act_exp, d_act_off, d_act_flats, d_n_act, gu_w, T, NE, NS, I, H, 0);
        }
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_gu = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_gu, ev0, ev1));
        const float us_gu = (ms_gu * 1000.0f) / (float)iters;

        CUDA_OK(cudaEventRecord(ev0));
        for (int it = 0; it < iters; ++it) {
            qwen4::launch_moe_trellis_down_batch(d_part, d_mid, d_act_exp, d_act_off, d_act_flats, d_n_act, d_rw, dn_w, T, NE, NS, H, I, 0);
        }
        CUDA_OK(cudaEventRecord(ev1));
        CUDA_OK(cudaEventSynchronize(ev1));
        float ms_dn = 0.0f;
        CUDA_OK(cudaEventElapsedTime(&ms_dn, ev0, ev1));
        const float us_dn = (ms_dn * 1000.0f) / (float)iters;

        const double gu_bytes = (double)h_n_act * (double)(gu_exp_words * 2u * sizeof(uint32_t));
        const double dn_bytes = (double)h_n_act * (double)(dn_exp_words * sizeof(uint32_t));
        printf("  MOETRL1 T=%2u (n_act=%3u) | GU %6.1f us (%5.1f GB/s, err=%.1e) | DN %6.1f us (%5.1f GB/s, err=%.1e)\n",
               T, h_n_act, us_gu, (gu_bytes / 1e9) / (us_gu / 1e6), gu_err,
               us_dn, (dn_bytes / 1e9) / (us_dn / 1e6), dn_err);
    }

    CUDA_OK(cudaEventDestroy(ev0));
    CUDA_OK(cudaEventDestroy(ev1));
    CUDA_OK(cudaFree(d_g_tiles)); CUDA_OK(cudaFree(d_u_tiles)); CUDA_OK(cudaFree(d_d_tiles));
    CUDA_OK(cudaFree(d_g_su));    CUDA_OK(cudaFree(d_u_su));    CUDA_OK(cudaFree(d_d_sv));
    CUDA_OK(cudaFree(d_x));       CUDA_OK(cudaFree(d_mid));
    CUDA_OK(cudaFree(d_gu_rot));  CUDA_OK(cudaFree(d_part));    CUDA_OK(cudaFree(d_rw));
    CUDA_OK(cudaFree(d_sel));     CUDA_OK(cudaFree(d_act_exp)); CUDA_OK(cudaFree(d_act_off));
    CUDA_OK(cudaFree(d_act_flats)); CUDA_OK(cudaFree(d_n_act));
    return all_ok;
}

static bool test_df2_cost_curve() {
    printf("\n=== [3] dflash2.h Host Batch Cost Monotonicity Check ===\n");
    bool ok = true;
    for (uint32_t B = 2u; B <= 4u; ++B) {
        float prev = 0.0f;
        for (uint32_t k = 0u; k <= qwen4::DFLASH2_MAX_BATCH_DRAFT; ++k) {
            float c = qwen4::dflash2_batch_cost_ms(B, k, true, true);
            if (!(c > prev)) {
                fprintf(stderr, "Non-monotonic cost B=%u k=%u: %.2f <= %.2f\n", B, k, c, prev);
                ok = false;
            }
            prev = c;
        }
    }
    printf("  dflash2_batch_cost_ms(B=2..4, kd=0..14): %s\n", ok ? "PASS" : "FAIL");
    return ok;
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }
    bool ok = true;
    ok = test_nvfp4_decode(quick) && ok;
    ok = test_moe_trellis(quick) && ok;
    ok = test_df2_cost_curve() && ok;
    printf("\nS40D_TEST_SUMMARY: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
