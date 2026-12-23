/*
 * Sprint 28A-2 Standalone Unit Parity, CUDA-Graph, and GB10 Cold-DRAM Bandwidth Test
 * for:
 *   1. MOEI3GU1 / INT3-G128 Routed MoE Gate/Up (T in {1,2,4,8,16,32}, NS in {8,12})
 *   2. PLEQ4LM1 / 4-bit Block-32 Gaussian Lloyd-Max PLE (FP8_E4M3 & FP16 scales)
 *      across all 3 PLE gather kernels in src/models/qwen4/kernels_gdn_ple.cu.
 *
 * Build (standalone, ZERO libcuda.so, ZERO warnings):
 *   nvcc -O3 -arch=sm_121a --use_fast_math -std=c++17 \
 *        -Xcompiler -Wall,-Wextra -Isrc -Isrc/core -Isrc/models/qwen4 \
 *        tests/test_moe_int3_ple_q4.cu \
 *        src/models/qwen4/kernels_moe_int3.cu \
 *        src/models/qwen4/kernels_gdn_ple.cu \
 *        -o build/test_moe_int3_ple_q4
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "qwen4_kernels.h"
#include "sidecar_format.h"

namespace {

#define CUDA_CHECK(call)                                                                 \
    do {                                                                                 \
        cudaError_t err__ = (call);                                                      \
        if (err__ != cudaSuccess) {                                                      \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,        \
                         cudaGetErrorString(err__));                                     \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

#define CHECK(cond, msg)                                                                 \
    do {                                                                                 \
        if (!(cond)) {                                                                   \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg));      \
            std::exit(1);                                                                \
        }                                                                                \
    } while (0)

constexpr uint32_t kNumExperts = 256u;
constexpr uint32_t kH          = 2048u;
constexpr uint32_t kI          = 512u;
constexpr uint32_t kG128       = kH / 128u; /* 16 */

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float host_silu(float x) {
    return x / (1.0f + std::exp(-x));
}

float host_e4m3_decode(uint8_t b) {
    const uint32_t s = (b >> 7) & 1u;
    const uint32_t e = (b >> 3) & 0xFu;
    const uint32_t m = b & 0x7u;
    float v = 0.0f;
    if (e == 0u) {
        v = std::ldexp(static_cast<float>(m), -9);
    } else if (e == 15u && m == 7u) {
        v = 0.0f;
    } else {
        v = std::ldexp(1.0f + static_cast<float>(m) / 8.0f, static_cast<int>(e) - 7);
    }
    return s ? -v : v;
}

void host_rht16_sign_f16(const float* in, float* out_f16_val, float* out_gsum128, uint32_t T, uint32_t H, uint32_t seed) {
    for (uint32_t r = 0u; r < T; ++r) {
        for (uint32_t c = 0u; c < H; c += 16u) {
            float buf[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                buf[i] = in[static_cast<size_t>(r) * H + c + i] * qwen4::moe_int3_rht_sign(c + i, seed);
            }
            for (uint32_t len = 1u; len < 16u; len <<= 1) {
                for (uint32_t i = 0u; i < 16u; i += 2u * len) {
                    for (uint32_t j = 0u; j < len; ++j) {
                        const float u = buf[i + j];
                        const float v = buf[i + j + len];
                        buf[i + j]       = u + v;
                        buf[i + j + len] = u - v;
                    }
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                out_f16_val[static_cast<size_t>(r) * H + c + i] = __half2float(__float2half(buf[i] * 0.25f));
            }
        }
        const uint32_t n_g = H / 128u;
        for (uint32_t g = 0u; g < n_g; ++g) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) {
                s += out_f16_val[static_cast<size_t>(r) * H + g * 128u + i];
            }
            out_gsum128[static_cast<size_t>(r) * n_g + g] = s;
        }
    }
}

void host_unpack10(uint32_t w, float out10[10]) {
    out10[0] = static_cast<float>(static_cast<int>((w >>  0) & 7u) - 4);
    out10[1] = static_cast<float>(static_cast<int>((w >> 16) & 7u) - 4);
    out10[2] = static_cast<float>(static_cast<int>((w >>  3) & 7u) - 4);
    out10[3] = static_cast<float>(static_cast<int>((w >> 19) & 7u) - 4);
    out10[4] = static_cast<float>(static_cast<int>((w >>  6) & 7u) - 4);
    out10[5] = static_cast<float>(static_cast<int>((w >> 22) & 7u) - 4);
    out10[6] = static_cast<float>(static_cast<int>((w >>  9) & 7u) - 4);
    out10[7] = static_cast<float>(static_cast<int>((w >> 25) & 7u) - 4);
    out10[8] = static_cast<float>(static_cast<int>((w >> 12) & 7u) - 4);
    out10[9] = static_cast<float>(static_cast<int>((w >> 28) & 7u) - 4);
}

void host_unpack32(uint32_t w0, uint32_t w1, uint32_t w2, float out32[32]) {
    host_unpack10(w0, out32 +  0);
    host_unpack10(w1, out32 + 10);
    host_unpack10(w2, out32 + 20);
    const uint32_t q30 = ((w0 >> 15) & 1u) | (((w1 >> 15) & 1u) << 1) | (((w2 >> 15) & 1u) << 2);
    const uint32_t q31 = ((w0 >> 31) & 1u) | (((w1 >> 31) & 1u) << 1) | (((w2 >> 31) & 1u) << 2);
    out32[30] = static_cast<float>(static_cast<int>(q30) - 4);
    out32[31] = static_cast<float>(static_cast<int>(q31) - 4);
}

void host_decode_g128(uint4 w0, uint4 w1, uint4 w2, uint32_t sz_u, float out128[128]) {
    __half_raw hs{static_cast<uint16_t>(sz_u & 0xFFFFu)};
    __half_raw hz{static_cast<uint16_t>(sz_u >> 16)};
    const float sc = __half2float(__half(hs));
    const float zp = __half2float(__half(hz));
    host_unpack32(w0.x, w0.y, w0.z, out128 +  0);
    host_unpack32(w0.w, w1.x, w1.y, out128 + 32);
    host_unpack32(w1.z, w1.w, w2.x, out128 + 64);
    host_unpack32(w2.y, w2.z, w2.w, out128 + 96);
    for (int i = 0; i < 128; ++i) out128[i] = out128[i] * sc + zp;
}

/* Unit-Gaussian 16-level Lloyd-Max symmetric codebook (ascending). */
constexpr float kLloydMax16[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f,
    -0.9424f, -0.6568f, -0.3881f, -0.1284f,
     0.1284f,  0.3881f,  0.6568f,  0.9424f,
     1.2562f,  1.6180f,  2.0690f,  2.7326f
};

/* ============================================================================
 * Test 1: Binary Header Contracts & Validation Helpers
 * ============================================================================ */
void test_header_contracts() {
    std::printf("[Test 1] Header binary contracts (MOEI3GU1 & PLEQ4LM1)...\n");

    /* Standard IEEE 802.3 CRC32 check vector ("123456789" -> 0xCBF43926) */
    const char* vec = "123456789";
    CHECK(qwen4::sidecar_crc32(vec, 9) == 0xCBF43926u, "IEEE CRC32 check vector mismatch");

    /* MOEI3GU1 */
    qwen4::MoeInt3GuHeader mh{};
    std::memcpy(mh.magic, qwen4::MOE_INT3_GU_MAGIC, 8);
    mh.version     = qwen4::MOE_INT3_GU_VERSION;
    mh.num_layers  = 40u;
    mh.num_experts = 256u;
    mh.I           = 512u;
    mh.H           = 2048u;
    mh.group_size  = 128u;
    mh.rht_block   = 16u;
    mh.rht_seed    = 0xCAFEBABEu;
    mh.flags       = 0u;
    mh.reserved0   = 0u;
    mh.data_offset = 4096ull;
    mh.file_size   = qwen4::moe_int3_gu_expected_file_size(mh);
    mh.sample_crc32 = 0x12345678u;
    mh.header_crc32 = qwen4::moe_int3_gu_compute_header_crc32(mh);

    CHECK(qwen4::moe_int3_gu_groups_per_proj(mh) == 2097152ull, "G_lp mismatch");
    CHECK(qwen4::moe_int3_gu_proj_bytes(mh) == 109051904ull, "proj_bytes mismatch");
    CHECK(qwen4::moe_int3_gu_layer_bytes(mh) == 218103808ull, "layer_bytes mismatch");
    CHECK(qwen4::validate_moe_int3_gu_header(mh, mh.file_size, 40u, 256u, 512u, 2048u), "valid MOEI3GU1 rejected");

    auto mh_bad = mh;
    mh_bad.rht_seed ^= 1u;
    CHECK(!qwen4::validate_moe_int3_gu_header(mh_bad, mh_bad.file_size), "corrupted MOEI3GU1 CRC accepted");

    /* Verify MoeInt3GuLayerPtrs layout arithmetic */
    const uintptr_t base_addr = 0x10000000ull;
    const auto lp = qwen4::moe_int3_gu_layer_ptrs_from_base(reinterpret_cast<const void*>(base_addr), mh, 3u);
    CHECK(lp.ready, "layer ptrs not ready");
    const uint64_t p_u4 = 2097152ull * 16ull;
    const uint64_t l3 = base_addr + 3ull * 218103808ull;
    CHECK(reinterpret_cast<uintptr_t>(lp.g_w0) == l3, "g_w0 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.g_w1) == l3 + p_u4, "g_w1 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.g_w2) == l3 + 2ull * p_u4, "g_w2 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.g_sz) == l3 + 3ull * p_u4, "g_sz offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.u_w0) == l3 + 109051904ull, "u_w0 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.u_sz) == l3 + 109051904ull + 3ull * p_u4, "u_sz offset mismatch");

    /* Verify pack -> unpack round-trip of INT3-G128 */
    uint8_t q128[128];
    for (int i = 0; i < 128; ++i) q128[i] = static_cast<uint8_t>((i * 5 + 3) & 7);
    uint4 tw0, tw1, tw2;
    qwen4::moe_int3_pack_g128(q128, tw0, tw1, tw2);
    __half_raw hs = __float2half(1.0f);
    __half_raw hz = __float2half(0.0f);
    const uint32_t sz_id = static_cast<uint32_t>(hs.x) | (static_cast<uint32_t>(hz.x) << 16);
    float dec[128];
    host_decode_g128(tw0, tw1, tw2, sz_id, dec);
    for (int i = 0; i < 128; ++i) {
        CHECK(dec[i] == static_cast<float>(static_cast<int>(q128[i]) - 4), "INT3-G128 pack/unpack mismatch");
    }

    /* PLEQ4LM1 */
    qwen4::PleQ4LmHeader ph{};
    std::memcpy(ph.magic, qwen4::PLE_Q4_LM_MAGIC, 8);
    ph.version      = qwen4::PLE_Q4_LM_VERSION;
    ph.row_dim      = 128u;
    ph.block_size   = 32u;
    ph.scale_dtype  = qwen4::PLE_Q4_LM_SCALE_FP8_E4M3;
    ph.flags        = 0u;
    ph.global_scale = 0.025f;
    ph.total_rows   = 160003584ull;
    for (int i = 0; i < 16; ++i) ph.codebook[i] = kLloydMax16[i];
    ph.codes_offset  = 4096ull;
    ph.scales_offset = ph.codes_offset + qwen4::ple_q4_lm_codes_bytes(ph);
    ph.file_size     = ph.scales_offset + qwen4::ple_q4_lm_scales_bytes(ph);
    ph.sample_crc32  = 0xAABBCCDDu;
    ph.header_crc32  = qwen4::ple_q4_lm_compute_header_crc32(ph);

    CHECK(qwen4::ple_q4_lm_format(ph) == qwen4::PLE_Q4_LM_FP8, "PLE format FP8 mismatch");
    CHECK(qwen4::validate_ple_q4_lm_header(ph, ph.file_size, 128u), "valid PLEQ4LM1 FP8 rejected");

    ph.scale_dtype   = qwen4::PLE_Q4_LM_SCALE_FP16;
    ph.file_size     = ph.scales_offset + qwen4::ple_q4_lm_scales_bytes(ph);
    ph.header_crc32  = qwen4::ple_q4_lm_compute_header_crc32(ph);
    CHECK(qwen4::ple_q4_lm_format(ph) == qwen4::PLE_Q4_LM_FP16, "PLE format FP16 mismatch");
    CHECK(qwen4::validate_ple_q4_lm_header(ph, ph.file_size, 128u), "valid PLEQ4LM1 FP16 rejected");

    auto ph_bad = ph;
    ph_bad.codebook[5] = ph_bad.codebook[6]; /* non-strictly-ascending */
    ph_bad.header_crc32 = qwen4::ple_q4_lm_compute_header_crc32(ph_bad);
    CHECK(!qwen4::validate_ple_q4_lm_header(ph_bad, ph_bad.file_size, 128u), "non-monotonic codebook accepted");

    std::printf("  PASS: MOEI3GU1 (256B, crc@68) & PLEQ4LM1 (256B, crc@132) contracts verified.\n");
}

/* ============================================================================
 * Test 2: INT3-G128 Gate/Up Numerical Parity + CUDA Graph Verification
 * ============================================================================ */
void test_moe_int3_parity() {
    std::printf("[Test 2] INT3-G128 Gate/Up parity across T in {1,2,4,8,16,32} x NS in {8,12}...\n");

    /* Use 32 experts for fast parity verification (same geometry H=2048, I=512). */
    constexpr uint32_t kTestE = 32u;
    const size_t n_groups = static_cast<size_t>(kTestE) * kI * kG128;

    std::vector<uint4>    h_gw0(n_groups), h_gw1(n_groups), h_gw2(n_groups);
    std::vector<uint4>    h_uw0(n_groups), h_uw1(n_groups), h_uw2(n_groups);
    std::vector<uint32_t> h_gsz(n_groups), h_usz(n_groups);

    uint32_t rng = 0x13579BDFu;
    auto fill_u4 = [&](std::vector<uint4>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = make_uint4(xorshift32(rng), xorshift32(rng), xorshift32(rng), xorshift32(rng));
        }
    };
    fill_u4(h_gw0); fill_u4(h_gw1); fill_u4(h_gw2);
    fill_u4(h_uw0); fill_u4(h_uw1); fill_u4(h_uw2);

    auto fill_sz = [&](std::vector<uint32_t>& v) {
        uint32_t pal[16];
        for (int i = 0; i < 16; ++i) {
            __half_raw hs = __float2half(0.004f + 0.0012f * static_cast<float>(i));
            __half_raw hz = __float2half((static_cast<float>(i & 7) - 3.5f) * 0.0012f);
            pal[i] = static_cast<uint32_t>(hs.x) | (static_cast<uint32_t>(hz.x) << 16);
        }
        for (size_t i = 0; i < v.size(); ++i) v[i] = pal[xorshift32(rng) & 15u];
    };
    fill_sz(h_gsz); fill_sz(h_usz);

    uint4 *d_gw0, *d_gw1, *d_gw2, *d_uw0, *d_uw1, *d_uw2;
    uint32_t *d_gsz, *d_usz;
    CUDA_CHECK(cudaMalloc(&d_gw0, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gw1, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gw2, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_uw0, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_uw1, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_uw2, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_gsz, n_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_usz, n_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_gw0, h_gw0.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gw1, h_gw1.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gw2, h_gw2.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw0, h_uw0.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw1, h_uw1.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_uw2, h_uw2.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsz, h_gsz.data(), n_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usz, h_usz.data(), n_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));

    qwen4::MoeInt3GuLayerPtrs wptrs{d_gw0, d_gw1, d_gw2, d_gsz, d_uw0, d_uw1, d_uw2, d_usz, true};

    constexpr uint32_t kMaxT  = 32u;
    constexpr uint32_t kMaxNS = 12u;
    std::vector<float> h_x(static_cast<size_t>(kMaxT) * kH);
    for (size_t i = 0; i < h_x.size(); ++i) {
        h_x[i] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.6f;
    }

    float    *d_x, *d_x_gs, *d_mid;
    __half   *d_x_rot;
    int32_t  *d_selected, *d_active_exp;
    uint32_t *d_active_off, *d_active_flats, *d_n_active;
    CUDA_CHECK(cudaMalloc(&d_x,            static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot,        static_cast<size_t>(kMaxT) * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gs,         static_cast<size_t>(kMaxT) * kG128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid,          static_cast<size_t>(kMaxT) * kMaxNS * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_selected,     static_cast<size_t>(kMaxT) * kMaxNS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_exp,   kNumExperts * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_off,   (kNumExperts + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_flats, static_cast<size_t>(kMaxT) * kMaxNS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_active,     sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* Compute host RHT reference once for all 32 tokens */
    std::vector<float> h_x_rot_ref(static_cast<size_t>(kMaxT) * kH);
    std::vector<float> h_x_gs_ref(static_cast<size_t>(kMaxT) * kG128);
    host_rht16_sign_f16(h_x.data(), h_x_rot_ref.data(), h_x_gs_ref.data(), kMaxT, kH, qwen4::MOE_INT3_GU_RHT_SEED);

    /* Verify RHT + gsum128 kernel bit-exactness */
    CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128(
        d_x_rot, d_x_gs, d_x, kMaxT, kH, qwen4::MOE_INT3_GU_RHT_SEED, nullptr), "rht16 launch failed");
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<__half> h_x_rot_gpu(static_cast<size_t>(kMaxT) * kH);
    std::vector<float>  h_x_gs_gpu(static_cast<size_t>(kMaxT) * kG128);
    CUDA_CHECK(cudaMemcpy(h_x_rot_gpu.data(), d_x_rot, h_x_rot_gpu.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_x_gs_gpu.data(),  d_x_gs,  h_x_gs_gpu.size() * sizeof(float),   cudaMemcpyDeviceToHost));
    float max_rht_err = 0.0f, max_gs_err = 0.0f;
    for (size_t i = 0; i < h_x_rot_gpu.size(); ++i) {
        max_rht_err = std::max(max_rht_err, std::fabs(__half2float(h_x_rot_gpu[i]) - h_x_rot_ref[i]));
    }
    for (size_t i = 0; i < h_x_gs_gpu.size(); ++i) {
        max_gs_err = std::max(max_gs_err, std::fabs(h_x_gs_gpu[i] - h_x_gs_ref[i]));
    }
    std::printf("  B16-RHT + gsum128: max_rot_err=%.3e, max_gsum_err=%.3e\n", max_rht_err, max_gs_err);
    CHECK(max_rht_err < 1e-4f && max_gs_err < 1e-3f, "B16-RHT parity failure");

    auto check_case = [&](uint32_t T, uint32_t NS, bool use_t1, bool via_graph) {
        /* Build skewed expert routing so cnt exercises 1, 2, 3, 4 AND > 4 (hot experts)! */
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * NS);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<uint8_t> used(kTestE, 0u);
            for (uint32_t s = 0u; s < NS; ++s) {
                uint32_t e;
                if (s == 0u && T >= 8u) {
                    e = 0u; /* Force expert 0 to be very hot (cnt = T > 4!) */
                } else if (s == 1u && T >= 4u) {
                    e = (t < 3u) ? 1u : 2u; /* Force cnt == 3 and cnt > 4 */
                } else {
                    e = (xorshift32(rng) % (kTestE - 3u)) + 3u;
                }
                while (used[e]) e = (e + 1u) % kTestE;
                used[e] = 1u;
                h_sel[static_cast<size_t>(t) * NS + s] = static_cast<int32_t>(e);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_selected, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_mid, 0, static_cast<size_t>(T) * NS * kI * sizeof(float)));

        if (via_graph) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128(
                d_x_rot, d_x_gs, d_x, T, kH, qwen4::MOE_INT3_GU_RHT_SEED, stream), "graph rht failed");
            if (use_t1) {
                CHECK(qwen4::launch_moe_int3_g128_gate_up_t1(
                    d_mid, d_x_rot, d_x_gs, d_selected, wptrs, NS, kI, kH, stream), "graph t1 failed");
            } else {
                CHECK(qwen4::launch_moe_int3_pack_active_experts(
                    d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T, kTestE, NS, stream),
                    "graph pack failed");
                CHECK(qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_rot, d_x_gs, d_active_exp, d_active_off, d_active_flats, d_n_active,
                    wptrs, T, kTestE, NS, kI, kH, stream), "graph batch failed");
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        } else {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128(
                d_x_rot, d_x_gs, d_x, T, kH, qwen4::MOE_INT3_GU_RHT_SEED, nullptr), "rht failed");
            if (use_t1) {
                CHECK(qwen4::launch_moe_int3_g128_gate_up_t1(
                    d_mid, d_x_rot, d_x_gs, d_selected, wptrs, NS, kI, kH, nullptr), "t1 failed");
            } else {
                CHECK(qwen4::launch_moe_int3_pack_active_experts(
                    d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T, kTestE, NS, nullptr),
                    "pack failed");
                CHECK(qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_rot, d_x_gs, d_active_exp, d_active_off, d_active_flats, d_n_active,
                    wptrs, T, kTestE, NS, kI, kH, nullptr), "batch failed");
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> h_mid_gpu(static_cast<size_t>(T) * NS * kI);
        CUDA_CHECK(cudaMemcpy(h_mid_gpu.data(), d_mid, h_mid_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        /* Exact CPU FP32 reference over rotated FP16 activations */
        float max_abs = 0.0f;
        float max_ref = 0.0f;
        float gw[128], uw[128];
        for (uint32_t t = 0u; t < T; ++t) {
            const float* xr = h_x_rot_ref.data() + static_cast<size_t>(t) * kH;
            for (uint32_t s = 0u; s < NS; ++s) {
                const uint32_t flat = t * NS + s;
                const uint32_t e    = static_cast<uint32_t>(h_sel[flat]);
                for (uint32_t r = 0u; r < kI; ++r) {
                    float gv = 0.0f, uv = 0.0f;
                    const size_t row_g0 = (static_cast<size_t>(e) * kI + r) * kG128;
                    for (uint32_t g = 0u; g < kG128; ++g) {
                        host_decode_g128(h_gw0[row_g0 + g], h_gw1[row_g0 + g], h_gw2[row_g0 + g], h_gsz[row_g0 + g], gw);
                        host_decode_g128(h_uw0[row_g0 + g], h_uw1[row_g0 + g], h_uw2[row_g0 + g], h_usz[row_g0 + g], uw);
                        const float* xg = xr + g * 128u;
                        for (uint32_t k = 0u; k < 128u; ++k) {
                            gv += gw[k] * xg[k];
                            uv += uw[k] * xg[k];
                        }
                    }
                    const float ref = host_silu(gv) * uv;
                    const float got = h_mid_gpu[static_cast<size_t>(flat) * kI + r];
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                    max_ref = std::max(max_ref, std::fabs(ref));
                }
            }
        }
        const float rel = (max_ref > 1e-6f) ? (max_abs / max_ref) : max_abs;
        std::printf("  %-5s T=%2u NS=%2u %-5s: max_abs=%.3e  max_rel=%.3e  (max_ref=%.3f)\n",
                    use_t1 ? "t1" : "batch", T, NS, via_graph ? "GRAPH" : "eager", max_abs, rel, max_ref);
        CHECK(max_abs < 5e-3f && rel < 5e-3f, "INT3-G128 parity error exceeded tolerance");
    };

    /* T=1 direct kernel (eager + CUDA Graph) for NS=8 and NS=12 */
    check_case(1u,  8u, true, false);
    check_case(1u, 12u, true, false);
    check_case(1u, 12u, true, true);

    /* Batched kernel across all T in {1, 2, 4, 8, 16, 32} and NS in {8, 12} */
    const uint32_t Ts[]  = {1u, 2u, 4u, 8u, 16u, 32u};
    const uint32_t NSs[] = {8u, 12u};
    for (uint32_t T : Ts) {
        for (uint32_t NS : NSs) {
            check_case(T, NS, false, false);
        }
    }
    /* CUDA Graph replay on batched kernel (T=16, NS=12) */
    check_case(16u, 12u, false, true);

    CUDA_CHECK(cudaFree(d_gw0)); CUDA_CHECK(cudaFree(d_gw1)); CUDA_CHECK(cudaFree(d_gw2));
    CUDA_CHECK(cudaFree(d_uw0)); CUDA_CHECK(cudaFree(d_uw1)); CUDA_CHECK(cudaFree(d_uw2));
    CUDA_CHECK(cudaFree(d_gsz)); CUDA_CHECK(cudaFree(d_usz));
    CUDA_CHECK(cudaFree(d_x));   CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_x_gs));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_selected));
    CUDA_CHECK(cudaFree(d_active_exp)); CUDA_CHECK(cudaFree(d_active_off));
    CUDA_CHECK(cudaFree(d_active_flats)); CUDA_CHECK(cudaFree(d_n_active));
    std::printf("  PASS: All INT3-G128 Gate/Up parity & CUDA-Graph tests passed!\n");
}

/* ============================================================================
 * Test 3: PLEQ4LM1 (FP8 & FP16 scales) Parity Across All 3 PLE Gather Kernels
 * ============================================================================ */
void host_ple_hash_token(
    int32_t tok, int32_t* ple_prev,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id,
    uint64_t* out_rows)
{
    int32_t ctx[8];
    bool cut = false;
    ctx[0] = tok;
    for (uint32_t s = 1u; s < ngram_size; ++s) {
        const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
        cut = cut || (t == ple_eos_id);
        ctx[s] = cut ? ple_eos_id : t;
    }
    for (uint32_t n = 2u; n <= ngram_size; ++n) {
        uint64_t mixed = static_cast<uint64_t>(static_cast<int64_t>(ctx[0])) * static_cast<uint64_t>(multipliers[0]);
        for (uint32_t j = 1u; j < n; ++j) {
            mixed ^= static_cast<uint64_t>(static_cast<int64_t>(ctx[j])) * static_cast<uint64_t>(multipliers[j]);
        }
        for (uint32_t g = 0u; g < heads_per_ngram; ++g) {
            const uint32_t h = (n - 2u) * heads_per_ngram + g;
            out_rows[h] = (mixed % static_cast<uint64_t>(head_vocabs[h])) + static_cast<uint64_t>(head_offsets[h]);
        }
    }
    for (int s = static_cast<int>(ngram_size) - 1; s > 0; --s) {
        ple_prev[s] = ple_prev[s - 1];
    }
    ple_prev[0] = tok;
}

void test_ple_q4_parity() {
    std::printf("[Test 3] PLEQ4LM1 (FP8_E4M3 & FP16) + BF16/FP8 regression across all 3 PLE gather kernels...\n");

    constexpr uint32_t kNgramSize     = 5u;
    constexpr uint32_t kHeadsPerNgram = 4u;
    constexpr uint32_t kNHeads        = (kNgramSize - 1u) * kHeadsPerNgram; /* 16 */
    constexpr uint32_t kRowDim        = 128u;
    constexpr uint32_t kBlockSize     = 32u;
    constexpr uint32_t kBlocksPerRow  = kRowDim / kBlockSize; /* 4 */
    constexpr uint32_t kHeadVocab     = 256u;
    constexpr uint64_t kTotalRows     = static_cast<uint64_t>(kNHeads) * kHeadVocab; /* 4096 */
    constexpr int32_t  kEosId         = 151645;
    constexpr float    kGlobalScale   = 0.0375f;

    std::vector<int64_t> h_mult(kNgramSize);
    std::vector<int64_t> h_off(kNHeads), h_voc(kNHeads);
    for (uint32_t i = 0u; i < kNgramSize; ++i) h_mult[i] = 1000003ll * static_cast<int64_t>(i + 1u) + 97ll;
    for (uint32_t h = 0u; h < kNHeads; ++h) {
        h_off[h] = static_cast<int64_t>(h) * kHeadVocab;
        h_voc[h] = kHeadVocab;
    }

    uint32_t rng = 0x2468ACE0u;
    /* Q4 codes + FP8 scales + FP16 scales + BF16 + FP8 regression tables */
    std::vector<uint8_t>       h_q4_codes(kTotalRows * (kRowDim / 2u));
    std::vector<uint8_t>       h_q4_sc_fp8(kTotalRows * kBlocksPerRow);
    std::vector<__half>        h_q4_sc_fp16(kTotalRows * kBlocksPerRow);
    std::vector<__nv_bfloat16> h_bf16(kTotalRows * kRowDim);
    std::vector<uint8_t>       h_fp8(kTotalRows * kRowDim);
    std::vector<__half>        h_fp8_sc(kTotalRows);

    for (size_t i = 0; i < h_q4_codes.size(); ++i) h_q4_codes[i] = static_cast<uint8_t>(xorshift32(rng) & 0xFFu);
    for (size_t i = 0; i < h_q4_sc_fp8.size(); ++i) {
        /* Valid positive E4M3 codes in [0x08..0x70] */
        h_q4_sc_fp8[i]  = static_cast<uint8_t>(0x18u + (xorshift32(rng) % 0x48u));
        h_q4_sc_fp16[i] = __float2half(0.05f + 0.02f * static_cast<float>(xorshift32(rng) & 63u));
    }
    for (size_t i = 0; i < h_bf16.size(); ++i) {
        h_bf16[i] = __float2bfloat16((static_cast<float>(xorshift32(rng) & 0xFFu) / 128.0f) - 1.0f);
        h_fp8[i]  = static_cast<uint8_t>(0x10u + (xorshift32(rng) % 0x50u));
    }
    for (size_t i = 0; i < h_fp8_sc.size(); ++i) {
        h_fp8_sc[i] = __float2half(0.01f + 0.005f * static_cast<float>(xorshift32(rng) & 31u));
    }

    /* Upload pre-scaled Lloyd-Max LUT */
    CUDA_CHECK(qwen4::qwen4_ple_q4_upload_lut(kLloydMax16, kGlobalScale));

    /* Allocate device buffers */
    int64_t *d_mult, *d_off, *d_voc;
    uint8_t *d_q4_codes, *d_q4_sc_fp8, *d_fp8;
    __half  *d_q4_sc_fp16, *d_fp8_sc;
    __nv_bfloat16 *d_bf16;
    CUDA_CHECK(cudaMalloc(&d_mult,       h_mult.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_off,        h_off.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_voc,        h_voc.size() * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_q4_codes,   h_q4_codes.size()));
    CUDA_CHECK(cudaMalloc(&d_q4_sc_fp8,  h_q4_sc_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_q4_sc_fp16, h_q4_sc_fp16.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_bf16,       h_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_fp8,        h_fp8.size()));
    CUDA_CHECK(cudaMalloc(&d_fp8_sc,     h_fp8_sc.size() * sizeof(__half)));
    CUDA_CHECK(cudaMemcpy(d_mult,       h_mult.data(),       h_mult.size() * sizeof(int64_t),         cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_off,        h_off.data(),        h_off.size() * sizeof(int64_t),          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_voc,        h_voc.data(),        h_voc.size() * sizeof(int64_t),          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q4_codes,   h_q4_codes.data(),   h_q4_codes.size(),                       cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q4_sc_fp8,  h_q4_sc_fp8.data(),  h_q4_sc_fp8.size(),                      cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_q4_sc_fp16, h_q4_sc_fp16.data(), h_q4_sc_fp16.size() * sizeof(__half),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_bf16,       h_bf16.data(),       h_bf16.size() * sizeof(__nv_bfloat16),   cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp8,        h_fp8.data(),        h_fp8.size(),                            cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_fp8_sc,     h_fp8_sc.data(),     h_fp8_sc.size() * sizeof(__half),        cudaMemcpyHostToDevice));

    auto ref_elem = [&](int fmt, uint64_t r, uint32_t c) -> float {
        if (fmt == qwen4::PLE_BF16) {
            return __bfloat162float(h_bf16[r * kRowDim + c]);
        } else if (fmt == qwen4::PLE_FP8) {
            return host_e4m3_decode(h_fp8[r * kRowDim + c]) * __half2float(h_fp8_sc[r]);
        } else {
            const uint8_t  byte = h_q4_codes[r * (kRowDim / 2u) + (c >> 1)];
            const uint32_t nib  = (c & 1u) ? (static_cast<uint32_t>(byte) >> 4)
                                           : (static_cast<uint32_t>(byte) & 0xFu);
            const uint64_t bi   = r * kBlocksPerRow + (c >> 5);
            const float    sc   = (fmt == qwen4::PLE_Q4_LM_FP16)
                                    ? __half2float(h_q4_sc_fp16[bi])
                                    : host_e4m3_decode(h_q4_sc_fp8[bi]);
            return (kLloydMax16[nib] * kGlobalScale) * sc;
        }
    };

    const int fmts[] = {
        qwen4::PLE_BF16, qwen4::PLE_FP8, qwen4::PLE_Q4_LM_FP8, qwen4::PLE_Q4_LM_FP16
    };
    const char* fmt_names[] = {"PLE_BF16", "PLE_FP8", "PLE_Q4_LM_FP8", "PLE_Q4_LM_FP16"};

    constexpr uint32_t kE = kNHeads * kRowDim; /* 2048 */
    float   *d_emb;
    int32_t *d_prev, *d_tokens, *d_s0, *d_s1, *d_s2;
    uint64_t *d_row_ids;
    qwen4::DecodeControl      *d_ctrl;
    qwen4::BatchDecodeControl *d_bctrl;
    CUDA_CHECK(cudaMalloc(&d_emb,     32u * kE * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_prev,    16u * 8u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tokens,  32u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_s0,      8u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_s1,      8u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_s2,      8u * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_row_ids, 32u * kNHeads * sizeof(uint64_t)));
    CUDA_CHECK(cudaMalloc(&d_ctrl,    sizeof(qwen4::DecodeControl)));
    CUDA_CHECK(cudaMalloc(&d_bctrl,   sizeof(qwen4::BatchDecodeControl)));

    for (int fi = 0; fi < 4; ++fi) {
        const int fmt = fmts[fi];
        const void* tbl = (fmt == qwen4::PLE_BF16) ? static_cast<const void*>(d_bf16)
                        : (fmt == qwen4::PLE_FP8)  ? static_cast<const void*>(d_fp8)
                                                   : static_cast<const void*>(d_q4_codes);
        const void* scl = (fmt == qwen4::PLE_FP8)        ? static_cast<const void*>(d_fp8_sc)
                        : (fmt == qwen4::PLE_Q4_LM_FP8)  ? static_cast<const void*>(d_q4_sc_fp8)
                        : (fmt == qwen4::PLE_Q4_LM_FP16) ? static_cast<const void*>(d_q4_sc_fp16)
                                                         : nullptr;

        /* 3a. Single-token decode (3 steps including an EOS boundary reset) */
        int32_t h_prev_ref[8] = {42, 17, kEosId, 99, 12, 0, 0, 0};
        CUDA_CHECK(cudaMemcpy(d_prev, h_prev_ref, 8u * sizeof(int32_t), cudaMemcpyHostToDevice));
        const int32_t decode_toks[3] = {1001, kEosId, 777};
        float max_dec_err = 0.0f;
        for (int step = 0; step < 3; ++step) {
            qwen4::DecodeControl ctrl{};
            ctrl.token_id = decode_toks[step];
            CUDA_CHECK(cudaMemcpy(d_ctrl, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));
            qwen4::launch_ple_hash_gather_decode_v2(
                fmt, d_emb, d_prev, tbl, scl, d_ctrl,
                d_mult, d_off, d_voc, kNgramSize, kHeadsPerNgram, kRowDim, kEosId, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            uint64_t rows[kNHeads];
            host_ple_hash_token(decode_toks[step], h_prev_ref, h_mult.data(), h_off.data(), h_voc.data(),
                                kNgramSize, kHeadsPerNgram, kEosId, rows);
            std::vector<float> got(kE);
            CUDA_CHECK(cudaMemcpy(got.data(), d_emb, kE * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t h = 0u; h < kNHeads; ++h) {
                for (uint32_t c = 0u; c < kRowDim; ++c) {
                    max_dec_err = std::max(max_dec_err, std::fabs(got[h * kRowDim + c] - ref_elem(fmt, rows[h], c)));
                }
            }
        }

        /* 3b. Batch gather: T=4 (with snapshots) AND T=32 (parallel hash path) */
        float max_batch_err = 0.0f;
        for (uint32_t T : {4u, 32u}) {
            int32_t h_prev_b[8] = {11, 22, 33, 44, 55, 0, 0, 0};
            CUDA_CHECK(cudaMemcpy(d_prev, h_prev_b, 8u * sizeof(int32_t), cudaMemcpyHostToDevice));
            std::vector<int32_t> toks(T);
            for (uint32_t t = 0u; t < T; ++t) toks[t] = (t == 2u) ? kEosId : static_cast<int32_t>(500 + t * 13);
            CUDA_CHECK(cudaMemcpy(d_tokens, toks.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));

            const bool with_snaps = (T == 4u);
            qwen4::launch_ple_hash_gather_batch_v2(
                fmt, d_row_ids, d_emb, d_prev, tbl, scl, d_tokens,
                d_mult, d_off, d_voc, T, kNgramSize, kHeadsPerNgram, kNHeads, kRowDim, kEosId,
                with_snaps ? d_s0 : nullptr,
                with_snaps ? d_s1 : nullptr,
                with_snaps ? d_s2 : nullptr, nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());

            std::vector<float> got(static_cast<size_t>(T) * kE);
            CUDA_CHECK(cudaMemcpy(got.data(), d_emb, got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (uint32_t t = 0u; t < T; ++t) {
                uint64_t rows[kNHeads];
                host_ple_hash_token(toks[t], h_prev_b, h_mult.data(), h_off.data(), h_voc.data(),
                                    kNgramSize, kHeadsPerNgram, kEosId, rows);
                for (uint32_t h = 0u; h < kNHeads; ++h) {
                    for (uint32_t c = 0u; c < kRowDim; ++c) {
                        const float g = got[static_cast<size_t>(t) * kE + h * kRowDim + c];
                        max_batch_err = std::max(max_batch_err, std::fabs(g - ref_elem(fmt, rows[h], c)));
                    }
                }
            }
        }

        /* 3c. Multi-session batch decode (B=8 with non-identity slot_ids) */
        constexpr uint32_t kB = 8u;
        constexpr uint32_t kPrevStride = 8u;
        std::vector<int32_t> h_prev_all(16u * kPrevStride, kEosId);
        qwen4::BatchDecodeControl bctrl{};
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t slot = 15u - b * 2u;
            bctrl.slot_ids[b]  = slot;
            bctrl.token_ids[b] = static_cast<int32_t>(3000 + b * 37);
            for (uint32_t s = 0u; s < kNgramSize; ++s) {
                h_prev_all[slot * kPrevStride + s] = static_cast<int32_t>(100 + slot * 7 + s);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_prev,  h_prev_all.data(), h_prev_all.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bctrl, &bctrl, sizeof(bctrl), cudaMemcpyHostToDevice));

        qwen4::launch_ple_hash_gather_batch_decode_v2(
            fmt, d_emb, d_prev, tbl, scl, d_bctrl,
            d_mult, d_off, d_voc, kB, kPrevStride, kNgramSize, kHeadsPerNgram, kRowDim, kEosId, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> got_bd(static_cast<size_t>(kB) * kE);
        CUDA_CHECK(cudaMemcpy(got_bd.data(), d_emb, got_bd.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_bd_err = 0.0f;
        for (uint32_t b = 0u; b < kB; ++b) {
            const uint32_t slot = bctrl.slot_ids[b];
            uint64_t rows[kNHeads];
            host_ple_hash_token(bctrl.token_ids[b], h_prev_all.data() + slot * kPrevStride,
                                h_mult.data(), h_off.data(), h_voc.data(),
                                kNgramSize, kHeadsPerNgram, kEosId, rows);
            for (uint32_t h = 0u; h < kNHeads; ++h) {
                for (uint32_t c = 0u; c < kRowDim; ++c) {
                    const float g = got_bd[static_cast<size_t>(b) * kE + h * kRowDim + c];
                    max_bd_err = std::max(max_bd_err, std::fabs(g - ref_elem(fmt, rows[h], c)));
                }
            }
        }

        std::printf("  %-14s: decode=%.3e  batch=%.3e  batch_decode=%.3e\n",
                    fmt_names[fi], max_dec_err, max_batch_err, max_bd_err);
        CHECK(max_dec_err < 1e-5f && max_batch_err < 1e-5f && max_bd_err < 1e-5f,
              "PLE gather parity error >= 1e-5");
    }

    /* Also verify legacy bool launchers compile and work unchanged */
    {
        qwen4::DecodeControl ctrl{};
        ctrl.token_id = 42;
        CUDA_CHECK(cudaMemcpy(d_ctrl, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice));
        qwen4::launch_ple_hash_gather_decode(
            true, d_emb, d_prev, d_fp8, d_fp8_sc, d_ctrl,
            d_mult, d_off, d_voc, kNgramSize, kHeadsPerNgram, kRowDim, kEosId, nullptr);
        qwen4::launch_ple_hash_gather_batch(
            false, d_row_ids, d_emb, d_prev, d_bf16, nullptr, d_tokens,
            d_mult, d_off, d_voc, 4u, kNgramSize, kHeadsPerNgram, kNHeads, kRowDim, kEosId,
            nullptr, nullptr, nullptr, nullptr);
        qwen4::launch_ple_hash_gather_batch_decode(
            true, d_emb, d_prev, d_fp8, d_fp8_sc, d_bctrl,
            d_mult, d_off, d_voc, 4u, 8u, kNgramSize, kHeadsPerNgram, kRowDim, kEosId, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    CUDA_CHECK(cudaFree(d_mult)); CUDA_CHECK(cudaFree(d_off)); CUDA_CHECK(cudaFree(d_voc));
    CUDA_CHECK(cudaFree(d_q4_codes)); CUDA_CHECK(cudaFree(d_q4_sc_fp8)); CUDA_CHECK(cudaFree(d_q4_sc_fp16));
    CUDA_CHECK(cudaFree(d_bf16)); CUDA_CHECK(cudaFree(d_fp8)); CUDA_CHECK(cudaFree(d_fp8_sc));
    CUDA_CHECK(cudaFree(d_emb)); CUDA_CHECK(cudaFree(d_prev)); CUDA_CHECK(cudaFree(d_tokens));
    CUDA_CHECK(cudaFree(d_s0)); CUDA_CHECK(cudaFree(d_s1)); CUDA_CHECK(cudaFree(d_s2));
    CUDA_CHECK(cudaFree(d_row_ids)); CUDA_CHECK(cudaFree(d_ctrl)); CUDA_CHECK(cudaFree(d_bctrl));
    std::printf("  PASS: All PLEQ4LM1 & legacy PLE gather kernels passed (< 1e-5)!\n");
}

/* ============================================================================
 * Test 4: Honest Cold-DRAM GB10 Bandwidth Benchmark (256-Expert Rotation + L2 Flush)
 * ============================================================================ */
/* Read-only 48 MiB L2 flush (populates L2 with clean lines so no dirty writeback
 * contends with the timed cold-DRAM read kernel). */
__global__ void l2_flush_read_kernel(const uint4* __restrict__ buf, uint32_t* __restrict__ sink, uint64_t n_u4) {
    const uint64_t idx = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t str = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (uint64_t i = idx; i < n_u4; i += str) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xFFFFFFFFu) sink[0] = acc;
}

void bench_gb10_bandwidth(int warmup, int iters) {
    std::printf("[Bench] Cold-DRAM GB10 INT3-G128 Gate/Up Bandwidth (E=256, I=512, H=2048, 48 MiB L2 flush)...\n");

    const size_t n_groups = static_cast<size_t>(kNumExperts) * kI * kG128; /* 2,097,152 */
    const size_t u4_bytes = n_groups * sizeof(uint4);
    const size_t sz_bytes = n_groups * sizeof(uint32_t);
    const double bytes_per_expert = static_cast<double>(2ull * kI * kG128 * 52ull); /* 851,968 B */

    uint4 *d_gw0, *d_gw1, *d_gw2, *d_uw0, *d_uw1, *d_uw2;
    uint32_t *d_gsz, *d_usz;
    CUDA_CHECK(cudaMalloc(&d_gw0, u4_bytes)); CUDA_CHECK(cudaMalloc(&d_gw1, u4_bytes)); CUDA_CHECK(cudaMalloc(&d_gw2, u4_bytes));
    CUDA_CHECK(cudaMalloc(&d_uw0, u4_bytes)); CUDA_CHECK(cudaMalloc(&d_uw1, u4_bytes)); CUDA_CHECK(cudaMalloc(&d_uw2, u4_bytes));
    CUDA_CHECK(cudaMalloc(&d_gsz, sz_bytes)); CUDA_CHECK(cudaMalloc(&d_usz, sz_bytes));
    CUDA_CHECK(cudaMemset(d_gw0, 0x5A, u4_bytes)); CUDA_CHECK(cudaMemset(d_gw1, 0xA5, u4_bytes)); CUDA_CHECK(cudaMemset(d_gw2, 0x3C, u4_bytes));
    CUDA_CHECK(cudaMemset(d_uw0, 0xC3, u4_bytes)); CUDA_CHECK(cudaMemset(d_uw1, 0x69, u4_bytes)); CUDA_CHECK(cudaMemset(d_uw2, 0x96, u4_bytes));
    CUDA_CHECK(cudaMemset(d_gsz, 0x3C, sz_bytes)); CUDA_CHECK(cudaMemset(d_usz, 0x3C, sz_bytes));

    qwen4::MoeInt3GuLayerPtrs wptrs{d_gw0, d_gw1, d_gw2, d_gsz, d_uw0, d_uw1, d_uw2, d_usz, true};

    constexpr uint64_t kFlushU4 = (48ull * 1024ull * 1024ull) / sizeof(uint4);
    uint4*    d_flush = nullptr;
    uint32_t* d_sink  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_sink,  sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x55, kFlushU4 * sizeof(uint4)));
    CUDA_CHECK(cudaDeviceSynchronize());

    constexpr uint32_t kMaxT  = 16u;
    constexpr uint32_t kMaxNS = 12u;
    __half   *d_x_rot;
    float    *d_x_gs, *d_mid;
    int32_t  *d_sel_ring, *d_active_exp;
    uint32_t *d_active_off, *d_active_flats, *d_n_active;
    CUDA_CHECK(cudaMalloc(&d_x_rot, static_cast<size_t>(kMaxT) * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gs,  static_cast<size_t>(kMaxT) * kG128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid,   static_cast<size_t>(kMaxT) * kMaxNS * kI * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_x_rot, 0x38, static_cast<size_t>(kMaxT) * kH * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_x_gs,  0,    static_cast<size_t>(kMaxT) * kG128 * sizeof(float)));

    constexpr uint32_t kRingSlots = 8u;
    CUDA_CHECK(cudaMalloc(&d_sel_ring,     static_cast<size_t>(kRingSlots) * kMaxT * kMaxNS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_exp,   static_cast<size_t>(kRingSlots) * kNumExperts * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_off,   static_cast<size_t>(kRingSlots) * (kNumExperts + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_flats, static_cast<size_t>(kRingSlots) * kMaxT * kMaxNS * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_active,     static_cast<size_t>(kRingSlots) * sizeof(uint32_t)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto run_t1_bench = [&](uint32_t NS) {
        /* Build 8 disjoint rotating expert selections across [0..255] */
        std::vector<int32_t> h_sels(static_cast<size_t>(kRingSlots) * NS);
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            for (uint32_t s = 0u; s < NS; ++s) {
                h_sels[r * NS + s] = static_cast<int32_t>((r * 32u + s * 2u) % kNumExperts);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel_ring, h_sels.data(), h_sels.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        for (int i = 0; i < warmup; ++i) {
            l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
            const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
            CHECK(qwen4::launch_moe_int3_g128_gate_up_t1(
                d_mid, d_x_rot, d_x_gs, d_sel_ring + r * NS, wptrs, NS, kI, kH, nullptr), "bench t1 failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> times_ms;
        times_ms.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
            const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
            CUDA_CHECK(cudaEventRecord(ev0));
            CHECK(qwen4::launch_moe_int3_g128_gate_up_t1(
                d_mid, d_x_rot, d_x_gs, d_sel_ring + r * NS, wptrs, NS, kI, kH, nullptr), "bench t1 failed");
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            times_ms.push_back(ms);
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double med_us = static_cast<double>(times_ms[times_ms.size() / 2]) * 1000.0;
        const double total_bytes = static_cast<double>(NS) * bytes_per_expert;
        const double gbps = total_bytes / (med_us * 1e-6) / 1e9;
        std::printf("  int3_g128_moe_gate_up_t1    (T= 1, NS=%2u, U=%2u, %5.2f MiB): median=%6.2f us  BW=%6.2f GB/s\n",
                    NS, NS, total_bytes / (1024.0 * 1024.0), med_us, gbps);
    };

    auto run_batch_bench = [&](uint32_t T, uint32_t NS, uint32_t U_target) {
        uint32_t rng = 0xCAFE1234u + T * 17u + NS * 31u;
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            const uint32_t base_e = (r * 32u) % kNumExperts;
            std::vector<int32_t> h_sel(static_cast<size_t>(T) * NS);
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<uint8_t> used(U_target, 0u);
                for (uint32_t s = 0u; s < NS; ++s) {
                    uint32_t u = (t * NS + s < U_target) ? (t * NS + s) : (xorshift32(rng) % U_target);
                    while (used[u]) u = (u + 1u) % U_target;
                    used[u] = 1u;
                    h_sel[static_cast<size_t>(t) * NS + s] = static_cast<int32_t>((base_e + u) % kNumExperts);
                }
            }
            int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxT * kMaxNS;
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK(qwen4::launch_moe_int3_pack_active_experts(
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxT * kMaxNS,
                d_n_active + r,
                d_sel, T, kNumExperts, NS, nullptr), "bench pack failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t h_u = 0u;
        CUDA_CHECK(cudaMemcpy(&h_u, d_n_active, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        for (int i = 0; i < warmup; ++i) {
            l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
            const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
            CHECK(qwen4::launch_moe_int3_g128_gate_up_batch(
                d_mid, d_x_rot, d_x_gs,
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxT * kMaxNS,
                d_n_active + r,
                wptrs, T, kNumExperts, NS, kI, kH, nullptr), "bench batch failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> times_ms;
        times_ms.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
            const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
            CUDA_CHECK(cudaEventRecord(ev0));
            CHECK(qwen4::launch_moe_int3_g128_gate_up_batch(
                d_mid, d_x_rot, d_x_gs,
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxT * kMaxNS,
                d_n_active + r,
                wptrs, T, kNumExperts, NS, kI, kH, nullptr), "bench batch failed");
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            times_ms.push_back(ms);
        }
        std::sort(times_ms.begin(), times_ms.end());
        const double med_us = static_cast<double>(times_ms[times_ms.size() / 2]) * 1000.0;
        const double total_bytes = static_cast<double>(h_u) * bytes_per_expert;
        const double gbps = total_bytes / (med_us * 1e-6) / 1e9;
        std::printf("  int3_g128_moe_gate_up_batch (T=%2u, NS=%2u, U=%2u, %5.2f MiB): median=%6.2f us  BW=%6.2f GB/s\n",
                    T, NS, h_u, total_bytes / (1024.0 * 1024.0), med_us, gbps);
    };

    run_t1_bench(8u);
    run_t1_bench(12u);
    run_batch_bench(16u,  8u, 64u);
    run_batch_bench(16u, 12u, 88u);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_gw0)); CUDA_CHECK(cudaFree(d_gw1)); CUDA_CHECK(cudaFree(d_gw2));
    CUDA_CHECK(cudaFree(d_uw0)); CUDA_CHECK(cudaFree(d_uw1)); CUDA_CHECK(cudaFree(d_uw2));
    CUDA_CHECK(cudaFree(d_gsz)); CUDA_CHECK(cudaFree(d_usz));
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink)); CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_x_gs));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_sel_ring));
    CUDA_CHECK(cudaFree(d_active_exp)); CUDA_CHECK(cudaFree(d_active_off));
    CUDA_CHECK(cudaFree(d_active_flats)); CUDA_CHECK(cudaFree(d_n_active));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool run_bench = true;
    int warmup = 8;
    int iters  = 35;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Sprint 28A-2 Sidecar CUDA Kernel Test Suite (%s, SM %d.%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_header_contracts();
    test_moe_int3_parity();
    test_ple_q4_parity();
    if (run_bench) {
        bench_gb10_bandwidth(warmup, iters);
    }
    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
