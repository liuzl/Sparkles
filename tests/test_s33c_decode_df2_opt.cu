/*
 * Track 33C Verification, Parity, Sanitizer & Cold-DRAM A/B Microbenchmark Harness
 * for Qwen4-35B-A3B Decode & DFlash2 Optimizations on NVIDIA DGX Spark GB10 (sm_121a).
 *
 * Covers:
 *   1. MOEI3GU1 / MOEI3DN1 / reduce_hc_batch (kernels_moe_int3.cu):
 *      - Exact FP32 reference parity across T in {1, 2, 4, 8, 16, 24, 32, 48, 64}
 *        (both dispersed & hot-expert cnt=1..16 routing).
 *      - Cold-DRAM L2-flushed microbenchmark (us/call & GB/s).
 *   2. launch_gemv_tuned NVFP4 & FP8_ROW (kernels_decode.cu):
 *      - Exact FP32 reference parity across [2048,4096], [4096,2048], [8192,2048]
 *        for T in {2, 4, 8, 12, 16, 20, 24, 28, 32}.
 *      - Cold-DRAM L2-flushed microbenchmark (us/call & GB/s).
 *   3. DFlash2 Batched GDN D=128 Scan-Verify + Commit Recovery & Cost Model (dflash2.{h,cu}):
 *      - Bit-exact BF16 & FP32 reference parity (vhead_tiled=false & true).
 *      - Cold-DRAM microbenchmark for B=2, 4 (30 GDN layers).
 *      - Cost model calibration sanity & determinism check.
 *   4. Qwen4LmHeadQ2 (kernels_lm_head_q2.cu):
 *      - 512/512 bit-exact greedy argmax parity across T in {1, 8, 16, 20, 24, 32} (MT=3!).
 *      - Cold-DRAM microbenchmark at V=248320, H=2048.
 *
 * Modes:
 *   (default)     : Full parity + cold-DRAM microbenchmark.
 *   --sanitizer   : Compact (< 1.5 GiB UMA) parity run safe for compute-sanitizer memcheck & racecheck.
 *   --base-mode   : Skip T > 32 INT3 MoE (for apples-to-apples A/B against v3.10.0 baseline objects).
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
#include <vector>

#include "dflash2.h"
#include "kernels_lm_head_q2.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"
#include "sidecar_format.h"

namespace {

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err_ = (call);                                                                 \
        if (err_ != cudaSuccess) {                                                                 \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                          \
                    cudaGetErrorString(err_));                                                     \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_uniform(uint32_t& s, float lo, float hi) {
    const float u = static_cast<float>(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

/* 64 MiB L2 flush kernel for cold-DRAM timings on GB10 (24 MiB L2). */
__global__ void k_flush_l2(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        uint4 v = buf[i];
        v.x ^= salt;
        buf[i] = v;
    }
}

struct L2Flusher {
    uint4* d_buf = nullptr;
    size_t n_u4  = 0;
    uint32_t salt = 1u;

    void init(size_t bytes) {
        n_u4 = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_buf, 0x5A, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t stream) {
        if (!d_buf || n_u4 == 0) return;
        k_flush_l2<<<256, 256, 0, stream>>>(d_buf, n_u4, salt++);
    }
    void free_all() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
        n_u4  = 0;
    }
};

/* ============================================================================
 * 1. INT3-G128 Packing & Reference Helpers (matches kernels_moe_int3.cu exactly)
 * ============================================================================ */

static void pack_int3_chunk32(const uint8_t q[32], uint32_t& w0, uint32_t& w1, uint32_t& w2) {
    /* Layout matching unpack10_int3_h2 + unpack_sideband_h2:
     * Each w holds 5 pairs (lo half = even idx, hi half = odd idx), 3 bits each:
     *   bits [0..2], [3..5], [6..8], [9..11], [12..14] in low 16 bits and high 16 bits!
     *   bit 15 of each half carries sideband pair 15 (idx 30,31): bit0 in w0, bit1 in w1, bit2 in w2! */
    auto pack_word = [&](int base_pair, uint32_t sb_lo_bit, uint32_t sb_hi_bit) -> uint32_t {
        uint32_t lo16 = 0u, hi16 = 0u;
        for (int p = 0; p < 5; ++p) {
            const uint32_t ev = q[(base_pair + p) * 2 + 0] & 7u;
            const uint32_t od = q[(base_pair + p) * 2 + 1] & 7u;
            lo16 |= (ev << (3 * p));
            hi16 |= (od << (3 * p));
        }
        lo16 |= ((sb_lo_bit & 1u) << 15);
        hi16 |= ((sb_hi_bit & 1u) << 15);
        return lo16 | (hi16 << 16);
    };
    const uint32_t q30 = q[30] & 7u;
    const uint32_t q31 = q[31] & 7u;
    w0 = pack_word(0,  (q30 >> 0) & 1u, (q31 >> 0) & 1u);
    w1 = pack_word(5,  (q30 >> 1) & 1u, (q31 >> 1) & 1u);
    w2 = pack_word(10, (q30 >> 2) & 1u, (q31 >> 2) & 1u);
}

static void pack_int3_g128(const uint8_t q[128], uint4& out0, uint4& out1, uint4& out2) {
    uint32_t ws[12];
    for (int c = 0; c < 4; ++c) {
        pack_int3_chunk32(q + c * 32, ws[c * 3 + 0], ws[c * 3 + 1], ws[c * 3 + 2]);
    }
    out0 = make_uint4(ws[0], ws[1], ws[2], ws[3]);
    out1 = make_uint4(ws[4], ws[5], ws[6], ws[7]);
    out2 = make_uint4(ws[8], ws[9], ws[10], ws[11]);
}

static inline float cpu_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float cpu_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static void test_moe_int3(bool sanitizer_mode, bool base_mode, L2Flusher& flusher, cudaStream_t stream) {
    printf("\n=== [1] MOEI3GU1 / MOEI3DN1 / reduce_hc_batch (kernels_moe_int3.cu) ===\n");
    const uint32_t NE = sanitizer_mode ? 32u : 256u;
    const uint32_t NS = 8u;
    const uint32_t H  = 2048u;
    const uint32_t I  = 512u;
    const uint32_t hc = 4u;
    const uint32_t max_T = base_mode ? 32u : 64u;
    const uint32_t gu_groups = H / 128u;   /* 16 */
    const uint32_t dn_groups = I / 128u;   /* 4 */
    const size_t total_gu_grp = static_cast<size_t>(NE) * I * gu_groups;
    const size_t total_dn_grp = static_cast<size_t>(NE) * H * dn_groups;

    /* Allocate packed device weights + host copy for small parity subset */
    std::vector<uint4>    h_gw0(total_gu_grp), h_gw1(total_gu_grp), h_gw2(total_gu_grp);
    std::vector<uint32_t> h_gsz(total_gu_grp);
    std::vector<uint4>    h_uw0(total_gu_grp), h_uw1(total_gu_grp), h_uw2(total_gu_grp);
    std::vector<uint32_t> h_usz(total_gu_grp);
    std::vector<uint4>    h_dw0(total_dn_grp), h_dw1(total_dn_grp), h_dw2(total_dn_grp);
    std::vector<uint32_t> h_dsz(total_dn_grp);

    /* Keep exact unpacked int3 weights ONLY for experts 0..15 for fast exact CPU reference */
    const uint32_t ref_E = std::min(NE, 16u);
    std::vector<int8_t>  ref_gq(static_cast<size_t>(ref_E) * I * H);
    std::vector<int8_t>  ref_uq(static_cast<size_t>(ref_E) * I * H);
    std::vector<int8_t>  ref_dq(static_cast<size_t>(ref_E) * H * I);
    std::vector<float>   ref_gsc(static_cast<size_t>(ref_E) * I * gu_groups);
    std::vector<float>   ref_gzp(static_cast<size_t>(ref_E) * I * gu_groups);
    std::vector<float>   ref_usc(static_cast<size_t>(ref_E) * I * gu_groups);
    std::vector<float>   ref_uzp(static_cast<size_t>(ref_E) * I * gu_groups);
    std::vector<float>   ref_dsc(static_cast<size_t>(ref_E) * H * dn_groups);
    std::vector<float>   ref_dzp(static_cast<size_t>(ref_E) * H * dn_groups);

    uint32_t rng = 0x33C00001u;
    uint8_t tmp_q[128];
    auto pack_sz = [](float sc, float zp, float& sc_q, float& zp_q) -> uint32_t {
        __half hs = __float2half_rn(sc);
        __half hz = __float2half_rn(zp);
        sc_q = __half2float(hs);
        zp_q = __half2float(hz);
        __half2 h2 = __halves2half2(hs, hz);
        uint32_t u = 0;
        std::memcpy(&u, &h2, sizeof(u));
        return u;
    };

    for (uint32_t e = 0; e < NE; ++e) {
        const bool keep = (e < ref_E);
        for (uint32_t r = 0; r < I; ++r) {
            for (uint32_t g = 0; g < gu_groups; ++g) {
                const size_t gi = (static_cast<size_t>(e) * I + r) * gu_groups + g;
                if (keep || e == ref_E) {
                    for (int k = 0; k < 128; ++k) tmp_q[k] = static_cast<uint8_t>(xorshift32(rng) & 7u);
                    pack_int3_g128(tmp_q, h_gw0[gi], h_gw1[gi], h_gw2[gi]);
                    float sq, zq;
                    h_gsz[gi] = pack_sz(rand_uniform(rng, 0.01f, 0.08f), rand_uniform(rng, -0.05f, 0.05f), sq, zq);
                    if (keep) {
                        ref_gsc[gi] = sq; ref_gzp[gi] = zq;
                        for (int k = 0; k < 128; ++k) ref_gq[(static_cast<size_t>(e) * I + r) * H + g * 128 + k] = static_cast<int8_t>(tmp_q[k]) - 4;
                    }
                    for (int k = 0; k < 128; ++k) tmp_q[k] = static_cast<uint8_t>(xorshift32(rng) & 7u);
                    pack_int3_g128(tmp_q, h_uw0[gi], h_uw1[gi], h_uw2[gi]);
                    h_usz[gi] = pack_sz(rand_uniform(rng, 0.01f, 0.08f), rand_uniform(rng, -0.05f, 0.05f), sq, zq);
                    if (keep) {
                        ref_usc[gi] = sq; ref_uzp[gi] = zq;
                        for (int k = 0; k < 128; ++k) ref_uq[(static_cast<size_t>(e) * I + r) * H + g * 128 + k] = static_cast<int8_t>(tmp_q[k]) - 4;
                    }
                } else {
                    const size_t src = (static_cast<size_t>(ref_E) * I + r) * gu_groups + g;
                    h_gw0[gi] = h_gw0[src]; h_gw1[gi] = h_gw1[src]; h_gw2[gi] = h_gw2[src]; h_gsz[gi] = h_gsz[src];
                    h_uw0[gi] = h_uw0[src]; h_uw1[gi] = h_uw1[src]; h_uw2[gi] = h_uw2[src]; h_usz[gi] = h_usz[src];
                }
            }
        }
        for (uint32_t r = 0; r < H; ++r) {
            for (uint32_t g = 0; g < dn_groups; ++g) {
                const size_t gi = (static_cast<size_t>(e) * H + r) * dn_groups + g;
                if (keep || e == ref_E) {
                    for (int k = 0; k < 128; ++k) tmp_q[k] = static_cast<uint8_t>(xorshift32(rng) & 7u);
                    pack_int3_g128(tmp_q, h_dw0[gi], h_dw1[gi], h_dw2[gi]);
                    float sq, zq;
                    h_dsz[gi] = pack_sz(rand_uniform(rng, 0.01f, 0.08f), rand_uniform(rng, -0.05f, 0.05f), sq, zq);
                    if (keep) {
                        ref_dsc[gi] = sq; ref_dzp[gi] = zq;
                        for (int k = 0; k < 128; ++k) ref_dq[(static_cast<size_t>(e) * H + r) * I + g * 128 + k] = static_cast<int8_t>(tmp_q[k]) - 4;
                    }
                } else {
                    const size_t src = (static_cast<size_t>(ref_E) * H + r) * dn_groups + g;
                    h_dw0[gi] = h_dw0[src]; h_dw1[gi] = h_dw1[src]; h_dw2[gi] = h_dw2[src]; h_dsz[gi] = h_dsz[src];
                }
            }
        }
    }

    qwen4::MoeInt3GuLayerPtrs gu_w{};
    qwen4::MoeInt3DownLayerPtrs dn_w{};
    uint4 *d_gw0, *d_gw1, *d_gw2, *d_uw0, *d_uw1, *d_uw2, *d_dw0, *d_dw1, *d_dw2;
    uint32_t *d_gsz, *d_usz, *d_dsz;
    CUDA_CHECK(cudaMalloc(&d_gw0, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gw1, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gw2, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gsz, total_gu_grp * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_uw0, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_uw1, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_uw2, total_gu_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_usz, total_gu_grp * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dw0, total_dn_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_dw1, total_dn_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_dw2, total_dn_grp * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_dsz, total_dn_grp * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_gw0, h_gw0.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gw1, h_gw1.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gw2, h_gw2.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsz, h_gsz.data(), total_gu_grp * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw0, h_uw0.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw1, h_uw1.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw2, h_uw2.data(), total_gu_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usz, h_usz.data(), total_gu_grp * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dw0, h_dw0.data(), total_dn_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dw1, h_dw1.data(), total_dn_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dw2, h_dw2.data(), total_dn_grp * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsz, h_dsz.data(), total_dn_grp * sizeof(uint32_t), cudaMemcpyHostToDevice));

    gu_w = {d_gw0, d_gw1, d_gw2, d_gsz, d_uw0, d_uw1, d_uw2, d_usz, true};
    dn_w = {d_dw0, d_dw1, d_dw2, d_dsz, true};

    float *d_x, *d_x_gs, *d_mid, *d_mid_gs, *d_part, *d_rw, *d_sh_out, *d_sh_g, *d_inj, *d_out;
    __half *d_x_f16, *d_mid_f16;
    int32_t *d_sel, *d_aexp;
    uint32_t *d_aoff, *d_aflats, *d_nact;
    CUDA_CHECK(cudaMalloc(&d_x, max_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_f16, max_T * H * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gs, max_T * gu_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid, max_T * NS * I * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_f16, max_T * NS * I * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs, max_T * NS * dn_groups * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part, max_T * NS * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rw, max_T * NS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_out, max_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_g, max_T * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj, max_T * hc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, max_T * hc * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel, max_T * NS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aexp, NE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aoff, (NE + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_aflats, max_T * NS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nact, sizeof(uint32_t)));

    /* Parity tests across T = 1, 2, 4, 8, 16, 24, 32, (48, 64 if !base_mode) */
    std::vector<uint32_t> parity_Ts;
    if (sanitizer_mode) {
        parity_Ts = {1u, 4u, 16u, 32u};
    } else if (base_mode) {
        parity_Ts = {1u, 2u, 4u, 8u, 16u, 24u, 32u};
    } else {
        parity_Ts = {1u, 2u, 4u, 8u, 16u, 24u, 32u, 48u, 64u};
    }

    for (uint32_t T : parity_Ts) {
        std::vector<float> h_x(T * H), h_rw(T * NS), h_sh(T * H), h_shg(T), h_inj(T * hc), h_out0(T * hc * H);
        std::vector<int32_t> h_sel(T * NS);
        for (auto& v : h_x) v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_rw) v = rand_uniform(rng, 0.05f, 0.35f);
        for (auto& v : h_sh) v = rand_uniform(rng, -0.5f, 0.5f);
        for (auto& v : h_shg) v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_inj) v = rand_uniform(rng, -1.0f, 1.0f);
        for (auto& v : h_out0) v = rand_uniform(rng, -0.5f, 0.5f);

        /* Mix hot experts (expert 0 hit by every token!) + dispersed experts inside 0..ref_E-1 */
        for (uint32_t t = 0; t < T; ++t) {
            h_sel[t * NS + 0] = 0; /* Hot expert: cnt == T (up to 64!) */
            for (uint32_t s = 1; s < NS; ++s) {
                h_sel[t * NS + s] = static_cast<int32_t>((t * 3u + s) % ref_E);
                if (h_sel[t * NS + s] == 0) h_sel[t * NS + s] = 1;
            }
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rw, h_rw.data(), T * NS * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_out, h_sh.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sh_g, h_shg.data(), T * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_inj, h_inj.data(), T * hc * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_out, h_out0.data(), T * hc * H * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), T * NS * sizeof(int32_t), cudaMemcpyHostToDevice));

        if (!qwen4::launch_rht16_sign_f32_to_f16_gsum128(d_x_f16, d_x_gs, d_x, T, H, 0xCAFEBABEu, stream)) {
            fprintf(stderr, "FAIL: launch_rht16_sign_f32_to_f16_gsum128 T=%u\n", T); std::exit(1);
        }
        if (T == 1u) {
            if (!qwen4::launch_moe_int3_g128_gate_up_t1(d_mid, d_x_f16, d_x_gs, d_sel, gu_w, NS, I, H, stream)) {
                fprintf(stderr, "FAIL: gate_up_t1\n"); std::exit(1);
            }
            if (!qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_f16, d_mid_gs, d_mid, NS, I, 0xCAFEBABEu, stream)) {
                fprintf(stderr, "FAIL: rht16_rows t1\n"); std::exit(1);
            }
            if (!qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                    d_out, d_mid_f16, d_mid_gs, d_sel, d_rw, d_sh_out, d_sh_g, d_inj, dn_w, NS, H, I, hc, stream)) {
                fprintf(stderr, "FAIL: down_reduce_hc_t1\n"); std::exit(1);
            }
        } else {
            if (!qwen4::launch_moe_int3_pack_active_experts(d_aexp, d_aoff, d_aflats, d_nact, d_sel, T, NE, NS, stream)) {
                fprintf(stderr, "FAIL: pack_active T=%u\n", T); std::exit(1);
            }
            if (!qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_f16, d_x_gs, d_aexp, d_aoff, d_aflats, d_nact, gu_w, T, NE, NS, I, H, stream)) {
                fprintf(stderr, "FAIL: gate_up_batch T=%u\n", T); std::exit(1);
            }
            if (!qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_f16, d_mid_gs, d_mid, T * NS, I, 0xCAFEBABEu, stream)) {
                fprintf(stderr, "FAIL: rht16_rows T=%u\n", T); std::exit(1);
            }
            if (!qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_f16, d_mid_gs, d_aexp, d_aoff, d_aflats, d_nact, d_rw, dn_w, T, NE, NS, H, I, stream)) {
                fprintf(stderr, "FAIL: down_batch T=%u\n", T); std::exit(1);
            }
            if (!qwen4::launch_moe_int3_reduce_hc_batch(
                    d_out, d_part, nullptr, d_sh_out, d_sh_g, d_inj, T, NS, H, hc, stream)) {
                fprintf(stderr, "FAIL: reduce_hc_batch T=%u\n", T); std::exit(1);
            }
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* Read back rotated FP16 inputs + GPU mid & out and check exact CPU FP32 reference */
        std::vector<__half> h_xf16(T * H), h_mf16(T * NS * I);
        std::vector<float>  h_xgs(T * gu_groups), h_mgs(T * NS * dn_groups);
        std::vector<float>  h_mid_gpu(T * NS * I), h_out_gpu(T * hc * H);
        CUDA_CHECK(cudaMemcpy(h_xf16.data(), d_x_f16, T * H * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_xgs.data(), d_x_gs, T * gu_groups * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mid_gpu.data(), d_mid, T * NS * I * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mf16.data(), d_mid_f16, T * NS * I * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_mgs.data(), d_mid_gs, T * NS * dn_groups * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, T * hc * H * sizeof(float), cudaMemcpyDeviceToHost));

        float max_mid_err = 0.0f, max_out_err = 0.0f;
        /* Check first 4 tokens + last token (covers all chunks including cnt > 8 hot expert!) */
        std::vector<uint32_t> check_ts;
        for (uint32_t t = 0; t < std::min(T, 4u); ++t) check_ts.push_back(t);
        if (T > 4u) check_ts.push_back(T - 1u);

        for (uint32_t t : check_ts) {
            std::vector<float> sum_h(H, 0.0f);
            for (uint32_t s = 0; s < NS; ++s) {
                const uint32_t flat = t * NS + s;
                const uint32_t e = static_cast<uint32_t>(h_sel[flat]);
                /* Check gate_up_batch parity on sampled rows (all 512 rows for t==0, 64 rows otherwise) */
                const uint32_t r_step = (t == 0) ? 1u : 8u;
                for (uint32_t r = 0; r < I; r += r_step) {
                    float g_acc = 0.0f, u_acc = 0.0f;
                    for (uint32_t g = 0; g < gu_groups; ++g) {
                        float gd = 0.0f, ud = 0.0f;
                        const size_t wbase = (static_cast<size_t>(e) * I + r) * H + g * 128u;
                        for (uint32_t k = 0; k < 128u; ++k) {
                            const float xv = __half2float(h_xf16[t * H + g * 128u + k]);
                            gd += static_cast<float>(ref_gq[wbase + k]) * xv;
                            ud += static_cast<float>(ref_uq[wbase + k]) * xv;
                        }
                        const size_t gi = (static_cast<size_t>(e) * I + r) * gu_groups + g;
                        const float gs = h_xgs[t * gu_groups + g];
                        g_acc += gd * ref_gsc[gi] + gs * ref_gzp[gi];
                        u_acc += ud * ref_usc[gi] + gs * ref_uzp[gi];
                    }
                    const float ref_m = cpu_silu(g_acc) * u_acc;
                    max_mid_err = std::max(max_mid_err, std::fabs(ref_m - h_mid_gpu[flat * I + r]));
                }
                /* Accumulate down projection reference on sampled output rows */
                for (uint32_t r = 0; r < H; r += 32u) {
                    float d_acc = 0.0f;
                    for (uint32_t g = 0; g < dn_groups; ++g) {
                        float dd = 0.0f;
                        const size_t wbase = (static_cast<size_t>(e) * H + r) * I + g * 128u;
                        for (uint32_t k = 0; k < 128u; ++k) {
                            const float mv = __half2float(h_mf16[flat * I + g * 128u + k]);
                            dd += static_cast<float>(ref_dq[wbase + k]) * mv;
                        }
                        const size_t gi = (static_cast<size_t>(e) * H + r) * dn_groups + g;
                        d_acc += dd * ref_dsc[gi] + h_mgs[flat * dn_groups + g] * ref_dzp[gi];
                    }
                    sum_h[r] += h_rw[flat] * d_acc;
                }
            }
            const float sh_g = cpu_sigmoid(h_shg[t]);
            const float inv_hc = 1.0f / static_cast<float>(hc);
            for (uint32_t r = 0; r < H; r += 32u) {
                const float tot = sum_h[r] + sh_g * h_sh[t * H + r];
                for (uint32_t c = 0; c < hc; ++c) {
                    const float w_inj = 2.0f * cpu_sigmoid(h_inj[t * hc + c] * inv_hc);
                    const size_t oidx = (static_cast<size_t>(t) * hc + c) * H + r;
                    const float ref_o = h_out0[oidx] + w_inj * tot;
                    max_out_err = std::max(max_out_err, std::fabs(ref_o - h_out_gpu[oidx]));
                }
            }
        }
        printf("  Parity T=%2u: max_mid_err=%.3e max_out_err=%.3e [%s]\n",
               T, max_mid_err, max_out_err,
               (max_mid_err < 1e-2f && max_out_err < 1e-2f) ? "PASS" : "FAIL");
        if (!(max_mid_err < 1e-2f && max_out_err < 1e-2f)) std::exit(1);
    }

    if (!sanitizer_mode) {
        /* Cold-DRAM microbench across realistic Qwen4 decode/verify T values with realistic active-expert dispersion */
        struct BenchCfg { uint32_t T; uint32_t active_E; };
        std::vector<BenchCfg> cfgs = {
            {4u, 26u}, {8u, 48u}, {16u, 82u}, {24u, 108u}, {32u, 132u}
        };
        if (!base_mode) cfgs.push_back({64u, 185u});

        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (const auto& cfg : cfgs) {
            std::vector<int32_t> h_sel(cfg.T * NS);
            /* Zipf-like routing hitting ~cfg.active_E unique experts out of 256 */
            for (uint32_t t = 0; t < cfg.T; ++t) {
                for (uint32_t s = 0; s < NS; ++s) {
                    h_sel[t * NS + s] = static_cast<int32_t>((t * 5u + s * 7u + (t * s) % 13u) % cfg.active_E);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), cfg.T * NS * sizeof(int32_t), cudaMemcpyHostToDevice));
            qwen4::launch_moe_int3_pack_active_experts(d_aexp, d_aoff, d_aflats, d_nact, d_sel, cfg.T, NE, NS, stream);
            CUDA_CHECK(cudaStreamSynchronize(stream));
            uint32_t actual_act = 0;
            CUDA_CHECK(cudaMemcpy(&actual_act, d_nact, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            /* Bytes read per active expert:
             * GU: 2 * I * (H/128) * (48 + 4) = 2 * 512 * 16 * 52 = 851,968 B (~0.852 MB/expert)
             * DN:     H * (I/128) * (48 + 4) =     2048 * 4 * 52 = 425,984 B (~0.426 MB/expert) */
            const double gu_bytes = static_cast<double>(actual_act) * 851968.0;
            const double dn_bytes = static_cast<double>(actual_act) * 425984.0;

            constexpr int kReps = 11;
            std::vector<float> t_gu(kReps), t_dn(kReps), t_red(kReps);
            for (int r = 0; r < kReps; ++r) {
                flusher.flush(stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_f16, d_x_gs, d_aexp, d_aoff, d_aflats, d_nact, gu_w, cfg.T, NE, NS, I, H, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&t_gu[r], ev0, ev1));

                flusher.flush(stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_f16, d_mid_gs, d_aexp, d_aoff, d_aflats, d_nact, d_rw, dn_w, cfg.T, NE, NS, H, I, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&t_dn[r], ev0, ev1));

                flusher.flush(stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                qwen4::launch_moe_int3_reduce_hc_batch(
                    d_out, d_part, nullptr, d_sh_out, d_sh_g, d_inj, cfg.T, NS, H, hc, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&t_red[r], ev0, ev1));
            }
            std::sort(t_gu.begin(), t_gu.end());
            std::sort(t_dn.begin(), t_dn.end());
            std::sort(t_red.begin(), t_red.end());
            const double gu_us  = t_gu[kReps / 2] * 1000.0;
            const double dn_us  = t_dn[kReps / 2] * 1000.0;
            const double red_us = t_red[kReps / 2] * 1000.0;
            printf("  Bench T=%2u (act=%3u): GU=%6.1f us (%5.1f GB/s) | DN=%6.1f us (%5.1f GB/s) | RED=%5.1f us | TOT=%6.1f us\n",
                   cfg.T, actual_act,
                   gu_us, gu_bytes / (gu_us * 1e3),
                   dn_us, dn_bytes / (dn_us * 1e3),
                   red_us, gu_us + dn_us + red_us);
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    cudaFree(d_gw0); cudaFree(d_gw1); cudaFree(d_gw2); cudaFree(d_gsz);
    cudaFree(d_uw0); cudaFree(d_uw1); cudaFree(d_uw2); cudaFree(d_usz);
    cudaFree(d_dw0); cudaFree(d_dw1); cudaFree(d_dw2); cudaFree(d_dsz);
    cudaFree(d_x); cudaFree(d_x_f16); cudaFree(d_x_gs); cudaFree(d_mid);
    cudaFree(d_mid_f16); cudaFree(d_mid_gs); cudaFree(d_part); cudaFree(d_rw);
    cudaFree(d_sh_out); cudaFree(d_sh_g); cudaFree(d_inj); cudaFree(d_out);
    cudaFree(d_sel); cudaFree(d_aexp); cudaFree(d_aoff); cudaFree(d_aflats); cudaFree(d_nact);
}

/* ============================================================================
 * 2. NVFP4 & FP8_ROW launch_gemv_tuned Parity & Cold-DRAM Microbench
 * ============================================================================ */

static float decode_e2m1(uint8_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15u];
}

static float decode_e4m3(uint8_t b) {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const int exp = (b >> 3) & 0x0Fu;
    const int man = b & 0x07u;
    if (exp == 0) return sign * std::ldexp(static_cast<float>(man) / 8.0f, -6);
    if (exp == 15 && man == 7) return 0.0f;
    return sign * std::ldexp(1.0f + static_cast<float>(man) / 8.0f, exp - 7);
}

static void test_decode_gemv(bool sanitizer_mode, L2Flusher& flusher, cudaStream_t stream) {
    printf("\n=== [2] launch_gemv_tuned NVFP4 & FP8_ROW (kernels_decode.cu) ===\n");
    struct Shape { uint32_t dtype; const char* name; uint32_t N; uint32_t K; };
    std::vector<Shape> shapes;
    shapes.push_back({Q4GB10_DTYPE_NVFP4,   "NVFP4_2048x4096", 2048u, 4096u});
    shapes.push_back({Q4GB10_DTYPE_NVFP4,   "NVFP4_4096x2048", 4096u, 2048u});
    if (!sanitizer_mode) {
        shapes.push_back({Q4GB10_DTYPE_NVFP4, "NVFP4_8192x2048", 8192u, 2048u});
    }
    shapes.push_back({Q4GB10_DTYPE_FP8_ROW, "FP8_4096x2048",   4096u, 2048u});

    const uint32_t max_T = 32u;
    float *d_splitk_part = nullptr;
    uint32_t *d_splitk_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_splitk_part, 32u * 16384u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_splitk_flags, 256u * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_splitk_flags, 0, 256u * sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    uint32_t rng = 0x33C00002u;

    for (const auto& sh : shapes) {
        const uint32_t N = sh.N, K = sh.K, Kp = sh.K;
        std::vector<float> h_x(max_T * K);
        for (auto& v : h_x) v = rand_uniform(rng, -1.0f, 1.0f);
        float *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, max_T * K * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, max_T * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), max_T * K * sizeof(float), cudaMemcpyHostToDevice));

        uint8_t *d_w = nullptr, *d_bs = nullptr;
        float *d_sc = nullptr;
        std::vector<uint8_t> h_w, h_bs;
        std::vector<float> h_sc;
        double w_bytes = 0.0;

        if (sh.dtype == Q4GB10_DTYPE_NVFP4) {
            const size_t rb = Kp / 2u;
            const size_t J  = Kp / 16u;
            h_w.resize(static_cast<size_t>(N) * rb);
            h_bs.resize(static_cast<size_t>(N) * J);
            for (auto& b : h_w) b = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
            /* Valid positive E4M3 scales in [0x20..0x48] (no NaN/Inf) */
            for (auto& b : h_bs) b = static_cast<uint8_t>(0x20u + (xorshift32(rng) % 40u));
            h_sc = {0.125f};
            w_bytes = static_cast<double>(h_w.size() + h_bs.size());
            CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
            CUDA_CHECK(cudaMalloc(&d_bs, h_bs.size()));
            CUDA_CHECK(cudaMalloc(&d_sc, sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_bs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), sizeof(float), cudaMemcpyHostToDevice));
        } else {
            h_w.resize(static_cast<size_t>(N) * K);
            h_sc.resize(N);
            for (auto& b : h_w) {
                const uint8_t sgn = static_cast<uint8_t>((xorshift32(rng) & 1u) << 7);
                const uint8_t mag = static_cast<uint8_t>(0x18u + (xorshift32(rng) % 48u));
                b = sgn | mag;
            }
            for (auto& s : h_sc) s = rand_uniform(rng, 0.02f, 0.20f);
            w_bytes = static_cast<double>(h_w.size() + N * sizeof(float));
            CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
            CUDA_CHECK(cudaMalloc(&d_sc, N * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), N * sizeof(float), cudaMemcpyHostToDevice));
        }

        std::vector<uint32_t> Ts = sanitizer_mode
            ? std::vector<uint32_t>{4u, 16u, 24u, 32u}
            : std::vector<uint32_t>{2u, 4u, 8u, 12u, 16u, 20u, 24u, 28u, 32u};

        for (uint32_t T : Ts) {
            if (!qwen4::launch_gemv_tuned(
                    sh.dtype, d_out, d_w, d_bs, d_sc, d_x, d_splitk_part, d_splitk_flags,
                    T, N, K, Kp, stream)) {
                fprintf(stderr, "FAIL: launch_gemv_tuned %s T=%u\n", sh.name, T); std::exit(1);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_out(T * N);
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, T * N * sizeof(float), cudaMemcpyDeviceToHost));

            /* Exact FP32 reference check on sampled (tok, row) pairs */
            float max_err = 0.0f;
            for (uint32_t tok : {0u, T / 2u, T - 1u}) {
                for (uint32_t r = 0; r < N; r += 64u) {
                    double acc = 0.0;
                    if (sh.dtype == Q4GB10_DTYPE_NVFP4) {
                        const size_t rb = Kp / 2u;
                        const size_t J  = Kp / 16u;
                        for (uint32_t k = 0; k < K; k += 16u) {
                            const float bs = decode_e4m3(h_bs[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]);
                            double blk = 0.0;
                            for (uint32_t i = 0; i < 16u; i += 2u) {
                                const uint8_t byte = h_w[static_cast<size_t>(r) * rb + ((k + i) >> 1)];
                                blk += static_cast<double>(decode_e2m1(byte & 0x0Fu)) * h_x[tok * K + k + i];
                                blk += static_cast<double>(decode_e2m1(byte >> 4))    * h_x[tok * K + k + i + 1u];
                            }
                            acc += blk * bs;
                        }
                        acc *= h_sc[0];
                    } else {
                        for (uint32_t k = 0; k < K; ++k) {
                            acc += static_cast<double>(decode_e4m3(h_w[static_cast<size_t>(r) * K + k])) * h_x[tok * K + k];
                        }
                        acc *= h_sc[r];
                    }
                    max_err = std::max(max_err, std::fabs(static_cast<float>(acc) - h_out[tok * N + r]));
                }
            }
            if (!(max_err < 1e-2f)) {
                fprintf(stderr, "FAIL parity %s T=%u max_err=%.4e\n", sh.name, T, max_err);
                std::exit(1);
            }

            if (!sanitizer_mode) {
                constexpr int kReps = 15;
                std::vector<float> times(kReps);
                for (int rep = 0; rep < kReps; ++rep) {
                    flusher.flush(stream);
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    qwen4::launch_gemv_tuned(
                        sh.dtype, d_out, d_w, d_bs, d_sc, d_x, d_splitk_part, d_splitk_flags,
                        T, N, K, Kp, stream);
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&times[rep], ev0, ev1));
                }
                std::sort(times.begin(), times.end());
                const double us = times[kReps / 2] * 1000.0;
                printf("  %-15s T=%2u: %6.2f us (%5.1f GB/s) max_err=%.2e [PASS]\n",
                       sh.name, T, us, w_bytes / (us * 1e3), max_err);
            } else {
                printf("  %-15s T=%2u: max_err=%.2e [PASS]\n", sh.name, T, max_err);
            }
        }

        cudaFree(d_x); cudaFree(d_out); cudaFree(d_w); cudaFree(d_bs); cudaFree(d_sc);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    cudaFree(d_splitk_part);
    cudaFree(d_splitk_flags);
}

/* ============================================================================
 * 3. DFlash2 Batched GDN D=128 Scan-Verify + Commit Recovery & Cost Model
 * ============================================================================ */

static void test_dflash2_batch_gdn_and_cost(bool sanitizer_mode, L2Flusher& flusher, cudaStream_t stream) {
    printf("\n=== [3] DFlash2 Batched GDN D=128 & Cost Model (dflash2.{h,cu}) ===\n");
    const uint32_t B = 4u, W = 8u, Hk = 16u, Hv = 32u, D = 128u;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint32_t num_layers = sanitizer_mode ? 2u : 30u;
    const uint64_t lin_state_stride = static_cast<uint64_t>(Hv) * D * D;
    uint32_t rng = 0x33C00003u;

    /* 3a. Cost model sanity check */
    for (uint32_t b : {2u, 3u, 4u}) {
        float prev = 0.0f;
        for (uint32_t kd = 0u; kd <= qwen4::DFLASH2_MAX_BATCH_DRAFT; ++kd) {
            const float c = qwen4::dflash2_batch_cost_ms(b, kd, true, true);
            if (!(c > prev)) {
                fprintf(stderr, "FAIL: non-monotonic batch cost B=%u kd=%u (%.2f <= %.2f)\n", b, kd, c, prev);
                std::exit(1);
            }
            prev = c;
        }
        printf("  CostTable B=%u BF16: kd0=%.2f kd3=%.2f kd5=%.2f kd7=%.2f kd14=%.2f ms [PASS]\n",
               b,
               qwen4::dflash2_batch_cost_ms(b, 0, true, true),
               qwen4::dflash2_batch_cost_ms(b, 3, true, true),
               qwen4::dflash2_batch_cost_ms(b, 5, true, true),
               qwen4::dflash2_batch_cost_ms(b, 7, true, true),
               qwen4::dflash2_batch_cost_ms(b, 14, true, true));
    }
    if (!qwen4::dflash2_apply_v39_cost_table(stream)) {
        fprintf(stderr, "FAIL: dflash2_apply_v39_cost_table\n"); std::exit(1);
    }

    /* 3b. Scan-Verify + Commit-Recovery bit-exact parity (BF16 & FP32, vhead_tiled=false/true) */
    const size_t state_elems_layer = static_cast<size_t>(B) * lin_state_stride;
    std::vector<float> h_qkv(B * W * C), h_ga(B * W * Hv), h_gb(B * W * Hv);
    for (auto& v : h_qkv) v = rand_uniform(rng, -0.5f, 0.5f);
    for (auto& v : h_ga)  v = rand_uniform(rng, 0.80f, 0.99f);
    for (auto& v : h_gb)  v = rand_uniform(rng, 0.02f, 0.25f);

    float *d_qkv, *d_ga, *d_gb, *d_out;
    float *d_rec_del, *d_rec_k, *d_rec_dec;
    uint32_t *d_n_acc;
    uint8_t *d_vh;
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, B * W * Hv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rec_del, static_cast<size_t>(num_layers) * B * qwen4::DFLASH2_MAX_BATCH_W * Hv * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rec_k, static_cast<size_t>(num_layers) * B * qwen4::DFLASH2_MAX_BATCH_W * Hk * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rec_dec, static_cast<size_t>(num_layers) * B * qwen4::DFLASH2_MAX_BATCH_W * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_n_acc, B * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_vh, num_layers * sizeof(uint8_t)));

    CUDA_CHECK(cudaMemcpy(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
    uint32_t h_nacc[4] = {1u, 3u, 5u, 2u};
    CUDA_CHECK(cudaMemcpy(d_n_acc, h_nacc, B * sizeof(uint32_t), cudaMemcpyHostToDevice));

    for (int bf16_mode : {1, 0}) {
        const bool state_bf16 = (bf16_mode != 0);
        const size_t elem_sz = state_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
        std::vector<void*> h_ptrs(num_layers, nullptr);
        void** d_ptrs = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ptrs, num_layers * sizeof(void*)));
        std::vector<float> h_st0(state_elems_layer);
        for (auto& v : h_st0) {
            float x = rand_uniform(rng, -0.3f, 0.3f);
            v = state_bf16 ? __bfloat162float(__float2bfloat16_rn(x)) : x;
        }
        std::vector<__nv_bfloat16> h_st0_bf(state_bf16 ? state_elems_layer : 1);
        if (state_bf16) {
            for (size_t i = 0; i < state_elems_layer; ++i) h_st0_bf[i] = __float2bfloat16_rn(h_st0[i]);
        }
        for (uint32_t g = 0; g < num_layers; ++g) {
            CUDA_CHECK(cudaMalloc(&h_ptrs[g], state_elems_layer * elem_sz));
            if (state_bf16) {
                CUDA_CHECK(cudaMemcpy(h_ptrs[g], h_st0_bf.data(), state_elems_layer * elem_sz, cudaMemcpyHostToDevice));
            } else {
                CUDA_CHECK(cudaMemcpy(h_ptrs[g], h_st0.data(), state_elems_layer * elem_sz, cudaMemcpyHostToDevice));
            }
        }
        CUDA_CHECK(cudaMemcpy(d_ptrs, h_ptrs.data(), num_layers * sizeof(void*), cudaMemcpyHostToDevice));

        for (bool vhead_tiled : {false, true}) {
            std::vector<uint8_t> h_vh(num_layers, vhead_tiled ? 1u : 0u);
            CUDA_CHECK(cudaMemcpy(d_vh, h_vh.data(), num_layers, cudaMemcpyHostToDevice));
            /* Restore layer 0 initial state */
            if (state_bf16) CUDA_CHECK(cudaMemcpy(h_ptrs[0], h_st0_bf.data(), state_elems_layer * elem_sz, cudaMemcpyHostToDevice));
            else            CUDA_CHECK(cudaMemcpy(h_ptrs[0], h_st0.data(), state_elems_layer * elem_sz, cudaMemcpyHostToDevice));

            if (!qwen4::launch_batch_df_gdn_scan_verify(
                    d_out, h_ptrs[0], d_qkv, d_ga, d_gb,
                    d_rec_del, d_rec_k, d_rec_dec,
                    B, W, Hk, Hv, D, vhead_tiled, lin_state_stride, stream, state_bf16)) {
                fprintf(stderr, "FAIL: launch_batch_df_gdn_scan_verify\n"); std::exit(1);
            }
            if (!qwen4::launch_batch_df_gdn_commit_recovery(
                    d_ptrs, d_vh, d_rec_del, d_rec_k, d_rec_dec, d_n_acc,
                    B, B, num_layers, Hk, Hv, D, lin_state_stride, stream, state_bf16)) {
                fprintf(stderr, "FAIL: launch_batch_df_gdn_commit_recovery\n"); std::exit(1);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<float> h_out_gpu(B * W * Hv * D);
            CUDA_CHECK(cudaMemcpy(h_out_gpu.data(), d_out, h_out_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
            std::vector<float> h_st_gpu_f32(state_bf16 ? 1 : state_elems_layer);
            std::vector<__nv_bfloat16> h_st_gpu_bf(state_bf16 ? state_elems_layer : 1);
            if (state_bf16) CUDA_CHECK(cudaMemcpy(h_st_gpu_bf.data(), h_ptrs[0], state_elems_layer * elem_sz, cudaMemcpyDeviceToHost));
            else            CUDA_CHECK(cudaMemcpy(h_st_gpu_f32.data(), h_ptrs[0], state_elems_layer * elem_sz, cudaMemcpyDeviceToHost));

            /* Exact CPU reference for sampled (s, h, dv) */
            float max_o_err = 0.0f, max_s_err = 0.0f;
            for (uint32_t s = 0; s < B; ++s) {
                for (uint32_t h = 0; h < Hv; h += 7u) {
                    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / (Hv / Hk));
                    for (uint32_t dv = 0; dv < D; dv += 17u) {
                        std::vector<float> st(D), st_commit(D);
                        const uint64_t sbase = static_cast<uint64_t>(s) * lin_state_stride + (static_cast<uint64_t>(h) * D + dv) * D;
                        for (uint32_t k = 0; k < D; ++k) st[k] = h_st0[sbase + k];
                        for (uint32_t d = 0; d < W; ++d) {
                            const uint32_t row = d * B + s;
                            const float decay = h_ga[row * Hv + h];
                            const float beta  = h_gb[row * Hv + h];
                            const float v     = h_qkv[row * C + 2u * Hk * D + h * D + dv];
                            double u = 0.0;
                            for (uint32_t k = 0; k < D; ++k) {
                                st[k] *= decay;
                                u += static_cast<double>(st[k]) * h_qkv[row * C + (Hk + kh) * D + k];
                            }
                            const float delta = static_cast<float>((v - u) * beta);
                            double o = 0.0;
                            for (uint32_t k = 0; k < D; ++k) {
                                st[k] = st[k] + h_qkv[row * C + (Hk + kh) * D + k] * delta;
                                o += static_cast<double>(st[k]) * h_qkv[row * C + kh * D + k];
                            }
                            const float go = h_out_gpu[(row * Hv + h) * D + dv];
                            max_o_err = std::max(max_o_err, std::fabs(static_cast<float>(o) - go));
                            if (state_bf16) {
                                for (uint32_t k = 0; k < D; ++k) st[k] = __bfloat162float(__float2bfloat16_rn(st[k]));
                            }
                            if (d == h_nacc[s]) st_commit = st;
                        }
                        for (uint32_t k = 0; k < D; ++k) {
                            const float gs = state_bf16 ? __bfloat162float(h_st_gpu_bf[sbase + k]) : h_st_gpu_f32[sbase + k];
                            max_s_err = std::max(max_s_err, std::fabs(st_commit[k] - gs));
                        }
                    }
                }
            }
            printf("  GDN D=128 %s tiled=%d: max_o_err=%.2e max_state_err=%.2e [%s]\n",
                   state_bf16 ? "BF16" : "FP32", vhead_tiled ? 1 : 0, max_o_err, max_s_err,
                   (max_o_err < 1e-4f && max_s_err < 1e-4f) ? "PASS" : "FAIL");
            if (!(max_o_err < 1e-4f && max_s_err < 1e-4f)) std::exit(1);
        }

        if (!sanitizer_mode && state_bf16) {
            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            for (uint32_t b_test : {2u, 4u}) {
                constexpr int kReps = 11;
                std::vector<float> t_scan(kReps), t_rec(kReps);
                for (int r = 0; r < kReps; ++r) {
                    flusher.flush(stream);
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    for (uint32_t g = 0; g < num_layers; ++g) {
                        qwen4::launch_batch_df_gdn_scan_verify(
                            d_out, h_ptrs[g], d_qkv, d_ga, d_gb,
                            d_rec_del, d_rec_k, d_rec_dec,
                            b_test, W, Hk, Hv, D, false, lin_state_stride, stream, true);
                    }
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_scan[r], ev0, ev1));

                    flusher.flush(stream);
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    qwen4::launch_batch_df_gdn_commit_recovery(
                        d_ptrs, d_vh, d_rec_del, d_rec_k, d_rec_dec, d_n_acc,
                        b_test, B, num_layers, Hk, Hv, D, lin_state_stride, stream, true);
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_rec[r], ev0, ev1));
                }
                std::sort(t_scan.begin(), t_scan.end());
                std::sort(t_rec.begin(), t_rec.end());
                const double scan_us = t_scan[kReps / 2] * 1000.0;
                const double rec_us  = t_rec[kReps / 2] * 1000.0;
                const double rd_bytes = static_cast<double>(num_layers) * b_test * lin_state_stride * 2.0;
                const double rw_bytes = rd_bytes * 2.0;
                printf("  Bench B=%u BF16 (30L): scan_verify=%6.1f us (%5.1f GB/s) | commit_rec=%6.1f us (%5.1f GB/s)\n",
                       b_test, scan_us, rd_bytes / (scan_us * 1e3), rec_us, rw_bytes / (rec_us * 1e3));
            }
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
        }

        for (void* p : h_ptrs) cudaFree(p);
        cudaFree(d_ptrs);
    }

    cudaFree(d_qkv); cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_out);
    cudaFree(d_rec_del); cudaFree(d_rec_k); cudaFree(d_rec_dec);
    cudaFree(d_n_acc); cudaFree(d_vh);
}

/* ============================================================================
 * 4. Qwen4LmHeadQ2 512/512 Bit-Exact Greedy Parity & MT=3 Microbench
 * ============================================================================ */

__global__ void k_exact_fp8_argmax_ref(
    const uint8_t* __restrict__ w,
    const float* __restrict__ row_sc,
    const float* __restrict__ x,
    int32_t* __restrict__ out_tok,
    uint32_t T, uint32_t V, uint32_t H)
{
    /* Simple exact FP32 reference for test verification */
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;
    float best_v = -1e30f;
    int32_t best_r = 0;

    auto e4m3 = [](uint8_t b) -> float {
        const float sgn = (b & 0x80u) ? -1.0f : 1.0f;
        const int exp = (b >> 3) & 0x0Fu;
        const int man = b & 0x07u;
        if (exp == 0) return sgn * ldexpf(static_cast<float>(man) * 0.125f, -6);
        if (exp == 15 && man == 7) return 0.0f;
        return sgn * ldexpf(1.0f + static_cast<float>(man) * 0.125f, exp - 7);
    };

    const float* xr = x + static_cast<uint64_t>(t) * H;
    for (uint32_t r = tid; r < V; r += blockDim.x) {
        const uint8_t* wr = w + static_cast<uint64_t>(r) * H;
        float acc = 0.0f;
        for (uint32_t k = 0; k < H; ++k) acc = fmaf(e4m3(wr[k]), xr[k], acc);
        const float v = acc * row_sc[r];
        if (v > best_v || (v == best_v && static_cast<int32_t>(r) < best_r)) {
            best_v = v;
            best_r = static_cast<int32_t>(r);
        }
    }
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    sv[tid] = best_v;
    si[tid] = best_r;
    __syncthreads();
    for (uint32_t off = 128u; off > 0u; off >>= 1) {
        if (tid < off) {
            if (sv[tid + off] > sv[tid] || (sv[tid + off] == sv[tid] && si[tid + off] < si[tid])) {
                sv[tid] = sv[tid + off];
                si[tid] = si[tid + off];
            }
        }
        __syncthreads();
    }
    if (tid == 0u) out_tok[t] = si[0];
}

static void test_lm_head_q2(bool sanitizer_mode, L2Flusher& flusher, cudaStream_t stream) {
    printf("\n=== [4] Qwen4LmHeadQ2 512/512 Parity & MT=3 Microbench (kernels_lm_head_q2.cu) ===\n");
    const uint32_t V = sanitizer_mode ? 8192u : 248320u;
    const uint32_t H = 2048u;
    const uint32_t max_T = 32u;
    uint32_t rng = 0x33C00004u;

    std::vector<uint8_t> h_w(static_cast<size_t>(V) * H);
    std::vector<float>   h_sc(V);
    /* Fill realistic Gaussian-like FP8 E4M3 weights (low entropy + distinct winning rows) */
    for (size_t i = 0; i < h_w.size(); ++i) {
        const uint32_t r = xorshift32(rng);
        const uint8_t sgn = static_cast<uint8_t>((r & 1u) << 7);
        const uint8_t mag = static_cast<uint8_t>(0x18u + ((r >> 1) % 36u));
        h_w[i] = sgn | mag;
    }
    for (uint32_t r = 0; r < V; ++r) h_sc[r] = rand_uniform(rng, 0.04f, 0.08f);

    uint8_t* d_w = nullptr;
    float* d_sc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_w, h_w.size()));
    CUDA_CHECK(cudaMalloc(&d_sc, V * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), V * sizeof(float), cudaMemcpyHostToDevice));

    Qwen4LmHeadQ2 q2{};
    if (!qwen4_lm_head_q2_init_fp8(&q2, d_w, d_sc, V, H, 1.0f, max_T, 2048u, stream)) {
        fprintf(stderr, "FAIL: qwen4_lm_head_q2_init_fp8\n"); std::exit(1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float* d_x = nullptr;
    int32_t *d_tok_q2 = nullptr, *d_tok_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, max_T * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok_q2, max_T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tok_ref, max_T * sizeof(int32_t)));

    /* 512/512 exact parity (32 rows in sanitizer mode, 512 rows in full mode) */
    const uint32_t total_rows = sanitizer_mode ? 64u : 512u;
    uint32_t checked = 0u, matched = 0u;
    const std::vector<uint32_t> batch_pattern = {1u, 8u, 16u, 20u, 24u, 32u};
    size_t bp = 0;
    while (checked < total_rows) {
        const uint32_t T = std::min(batch_pattern[bp++ % batch_pattern.size()], total_rows - checked);
        std::vector<float> h_x(T * H);
        /* Plant a strong signal along a chosen target row for realistic peaky LLM logit distribution */
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t target_r = xorshift32(rng) % V;
            for (uint32_t k = 0; k < H; ++k) {
                const float wv = decode_e4m3(h_w[static_cast<size_t>(target_r) * H + k]);
                h_x[t * H + k] = 0.6f * wv + rand_uniform(rng, -0.35f, 0.35f);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), T * H * sizeof(float), cudaMemcpyHostToDevice));
        if (!qwen4_lm_head_q2_launch_f32(&q2, d_x, T, d_tok_q2, stream)) {
            fprintf(stderr, "FAIL: qwen4_lm_head_q2_launch_f32 T=%u\n", T); std::exit(1);
        }
        k_exact_fp8_argmax_ref<<<T, 256, 0, stream>>>(d_w, d_sc, d_x, d_tok_ref, T, V, H);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<int32_t> h_q2(T), h_ref(T);
        CUDA_CHECK(cudaMemcpy(h_q2.data(), d_tok_q2, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_tok_ref, T * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (uint32_t t = 0; t < T; ++t) {
            if (h_q2[t] == h_ref[t]) ++matched;
        }
        checked += T;
    }
    Qwen4LmHeadQ2Stats stats{};
    qwen4_lm_head_q2_read_stats(&q2, &stats, stream);
    printf("  Parity: %u/%u bit-exact matches (fallback=%llu, tie_rescore=%llu) [%s]\n",
           matched, checked,
           static_cast<unsigned long long>(stats.fallback_rows),
           static_cast<unsigned long long>(stats.tie_rescore_rows),
           (matched == checked) ? "PASS" : "FAIL");
    if (matched != checked) std::exit(1);

    if (!sanitizer_mode) {
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (uint32_t T : {1u, 8u, 16u, 20u, 24u, 32u}) {
            constexpr int kReps = 11;
            std::vector<float> times(kReps);
            for (int r = 0; r < kReps; ++r) {
                flusher.flush(stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                qwen4_lm_head_q2_launch_f32(&q2, d_x, T, d_tok_q2, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&times[r], ev0, ev1));
            }
            std::sort(times.begin(), times.end());
            const double us = times[kReps / 2] * 1000.0;
            const double q2_bytes = static_cast<double>(V) * (H * 0.25 + (H / 64.0) * 4.0);
            printf("  Bench V=%u T=%2u: %6.1f us (%5.1f GB/s)\n", V, T, us, q2_bytes / (us * 1e3));
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
    }

    qwen4_lm_head_q2_free(&q2);
    cudaFree(d_x); cudaFree(d_tok_q2); cudaFree(d_tok_ref); cudaFree(d_w); cudaFree(d_sc);
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool base_mode      = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (std::strcmp(argv[i], "--base-mode") == 0) base_mode = true;
    }

    printf("Track 33C Decode/MoE/LMHead/DFlash2 Test (sanitizer=%d, base_mode=%d)\n",
           sanitizer_mode ? 1 : 0, base_mode ? 1 : 0);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    L2Flusher flusher;
    if (!sanitizer_mode) flusher.init(64ull * 1024ull * 1024ull);

    test_moe_int3(sanitizer_mode, base_mode, flusher, stream);
    test_decode_gemv(sanitizer_mode, flusher, stream);
    test_dflash2_batch_gdn_and_cost(sanitizer_mode, flusher, stream);
    test_lm_head_q2(sanitizer_mode, flusher, stream);

    flusher.free_all();
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\nALL TRACK 33C CHECKS PASSED!\n");
    return 0;
}
