/*
 * Sprint 31A-2 Standalone Unit Parity, CUDA-Graph, Sanitizer, and GB10 Cold-DRAM
 * Bandwidth Test for MOEI3DN1 (INT3-G128 Routed MoE Down Projection) vs NVFP4.
 *
 * Clean-room MIT implementation. ZERO hardcoded local paths, ZERO libcuda.so.
 *
 * Build:
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
 *        --ptxas-options=--warn-on-local-memory-usage \
 *        -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" \
 *        -Isrc -Isrc/core -Isrc/models/qwen4 \
 *        tests/test_moe_int3_down.cu \
 *        src/models/qwen4/kernels_moe_int3.cu \
 *        build/models/qwen4/kernels_moe.o \
 *        -o build/test_moe_int3_down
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

#include "q4gb10_format.h"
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
constexpr uint32_t kG128       = kI / 128u; /* 4 */
constexpr uint32_t kHc         = 4u;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

void host_rht16_sign_f16(
    const float* in,
    float* out_f16_val,
    float* out_gsum128,
    uint32_t rows,
    uint32_t K,
    uint32_t seed)
{
    const uint32_t n_g = K / 128u;
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t c = 0u; c < K; c += 16u) {
            float buf[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                buf[i] = in[static_cast<size_t>(r) * K + c + i] * qwen4::moe_int3_rht_sign(c + i, seed);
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
                out_f16_val[static_cast<size_t>(r) * K + c + i] = __half2float(__float2half(buf[i] * 0.25f));
            }
        }
        for (uint32_t g = 0u; g < n_g; ++g) {
            float s = 0.0f;
            for (uint32_t i = 0u; i < 128u; ++i) {
                s += out_f16_val[static_cast<size_t>(r) * K + g * 128u + i];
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

/* ============================================================================
 * Test 1: MOEI3DN1 Binary Header Contract & Pointer Arithmetic
 * ============================================================================ */
void test_header_contract() {
    std::printf("[Test 1] MOEI3DN1 binary header contract & pointer resolver...\n");

    const char* vec = "123456789";
    CHECK(qwen4::sidecar_crc32(vec, 9) == 0xCBF43926u, "IEEE CRC32 check vector mismatch");

    qwen4::MoeInt3DownHeader h{};
    std::memcpy(h.magic, qwen4::MOE_INT3_DN_MAGIC, 8);
    h.version      = qwen4::MOE_INT3_DN_VERSION;
    h.num_layers   = 40u;
    h.first_layer  = 2u;
    h.end_layer    = 38u;
    h.num_experts  = 256u;
    h.H            = 2048u;
    h.I            = 512u;
    h.group_size   = 128u;
    h.rht_block    = 16u;
    h.rht_seed     = 0xCAFEBABEu;
    h.flags        = 0u;
    h.reserved0    = 0u;
    h.data_offset  = 4096ull;
    h.file_size    = qwen4::moe_int3_down_expected_file_size(h);
    h.sample_crc32 = 0xDEADBEEFu;
    h.header_crc32 = qwen4::moe_int3_down_compute_header_crc32(h);

    CHECK(sizeof(qwen4::MoeInt3DownHeader) == 256u, "header size != 256");
    CHECK(offsetof(qwen4::MoeInt3DownHeader, header_crc32) == 76u, "header_crc32 offset != 76");
    CHECK(qwen4::moe_int3_down_stored_layers(h) == 37u, "stored_layers != 37");
    CHECK(qwen4::moe_int3_down_groups_per_layer(h) == 2097152ull, "G_l != 2097152");
    CHECK(qwen4::moe_int3_down_layer_bytes(h) == 109051904ull, "layer_bytes != 109051904");
    CHECK(h.file_size == 4096ull + 37ull * 109051904ull, "file_size formula mismatch");
    CHECK(qwen4::validate_moe_int3_down_header(h, h.file_size, 40u, 256u, 2048u, 512u),
          "valid MOEI3DN1 header rejected");

    /* Negative validation cases */
    {
        auto bad = h;
        bad.rht_seed ^= 1u;
        CHECK(!qwen4::validate_moe_int3_down_header(bad, bad.file_size), "corrupted CRC accepted");
    }
    {
        auto bad = h;
        bad.first_layer = 39u;
        bad.end_layer   = 38u;
        bad.file_size   = 4096ull;
        bad.header_crc32 = qwen4::moe_int3_down_compute_header_crc32(bad);
        CHECK(!qwen4::validate_moe_int3_down_header(bad, bad.file_size), "inverted layer range accepted");
    }
    {
        auto bad = h;
        bad.end_layer = 40u;
        bad.header_crc32 = qwen4::moe_int3_down_compute_header_crc32(bad);
        CHECK(!qwen4::validate_moe_int3_down_header(bad, bad.file_size), "OOB end_layer accepted");
    }
    CHECK(!qwen4::validate_moe_int3_down_header(h, h.file_size + 1ull), "file size mismatch accepted");

    /* Verify pointer layout arithmetic */
    const uintptr_t base_addr = 0x20000000ull;
    const uint8_t*  base_ptr  = reinterpret_cast<const uint8_t*>(base_addr);
    const auto lp = qwen4::moe_int3_down_layer_ptrs_from_base(base_ptr, h, 5u);
    CHECK(lp.ready, "stored_layer_idx=5 not ready");
    const uint64_t p_u4 = 2097152ull * 16ull;
    const uint64_t l5   = base_addr + 5ull * 109051904ull;
    CHECK(reinterpret_cast<uintptr_t>(lp.d_w0) == l5, "d_w0 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.d_w1) == l5 + p_u4, "d_w1 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.d_w2) == l5 + 2ull * p_u4, "d_w2 offset mismatch");
    CHECK(reinterpret_cast<uintptr_t>(lp.d_sz) == l5 + 3ull * p_u4, "d_sz offset mismatch");

    /* Model layer helper checks boundary layers 0, 1, 2, 38, 39 */
    CHECK(!qwen4::moe_int3_down_layer_ptrs_for_layer(base_ptr, h, 0u).ready, "layer 0 should not be ready");
    CHECK(!qwen4::moe_int3_down_layer_ptrs_for_layer(base_ptr, h, 1u).ready, "layer 1 should not be ready");
    CHECK(qwen4::moe_int3_down_layer_ptrs_for_layer(base_ptr, h, 2u).d_w0 == reinterpret_cast<const uint4*>(base_addr),
          "layer 2 should map to stored_idx=0");
    CHECK(qwen4::moe_int3_down_layer_ptrs_for_layer(base_ptr, h, 38u).ready, "layer 38 should be ready");
    CHECK(!qwen4::moe_int3_down_layer_ptrs_for_layer(base_ptr, h, 39u).ready, "layer 39 should not be ready");
    CHECK(!qwen4::moe_int3_down_layer_ptrs_from_base(base_ptr, h, 37u).ready, "stored_idx=37 OOB should fail");

    std::printf("  PASS: MOEI3DN1 (256B, crc@76, 37 layers, 4.035 GB) contract verified.\n");
}

/* ============================================================================
 * Test 2: Exact FP32 Parity (< 1e-5) + CUDA Graph Replay Across T x NS
 * ============================================================================ */
void test_moe_int3_down_parity(bool quick) {
    std::printf("[Test 2] INT3-G128 exp_down FP32 parity across T in {1,2,4,8,16,32} x NS in {8,12}...\n");

    constexpr uint32_t kTestE = 32u;
    const size_t n_groups = static_cast<size_t>(kTestE) * kH * kG128;

    std::vector<uint4>    h_w0(n_groups), h_w1(n_groups), h_w2(n_groups);
    std::vector<uint32_t> h_sz(n_groups);

    uint32_t rng = 0x2468ACE1u;
    auto fill_u4 = [&](std::vector<uint4>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = make_uint4(xorshift32(rng), xorshift32(rng), xorshift32(rng), xorshift32(rng));
        }
    };
    fill_u4(h_w0);
    fill_u4(h_w1);
    fill_u4(h_w2);

    uint32_t pal[16];
    for (int i = 0; i < 16; ++i) {
        __half_raw hs = __float2half(0.005f + 0.0011f * static_cast<float>(i));
        __half_raw hz = __float2half((static_cast<float>(i & 7) - 3.5f) * 0.0014f);
        pal[i] = static_cast<uint32_t>(hs.x) | (static_cast<uint32_t>(hz.x) << 16);
    }
    for (size_t i = 0; i < h_sz.size(); ++i) h_sz[i] = pal[xorshift32(rng) & 15u];

    uint4 *d_w0, *d_w1, *d_w2;
    uint32_t *d_sz;
    CUDA_CHECK(cudaMalloc(&d_w0, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_w1, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_w2, n_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_sz, n_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemcpy(d_w0, h_w0.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w1, h_w1.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_w2, h_w2.data(), n_groups * sizeof(uint4), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sz, h_sz.data(), n_groups * sizeof(uint32_t), cudaMemcpyHostToDevice));

    qwen4::MoeInt3DownLayerPtrs wptrs{d_w0, d_w1, d_w2, d_sz, true};

    constexpr uint32_t kMaxT  = 32u;
    constexpr uint32_t kMaxNS = 12u;
    constexpr uint32_t kMaxFlats = kMaxT * kMaxNS;

    std::vector<float> h_mid(static_cast<size_t>(kMaxFlats) * kI);
    for (size_t i = 0; i < h_mid.size(); ++i) {
        h_mid[i] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.75f;
    }
    std::vector<float> h_sh_out(static_cast<size_t>(kMaxT) * kH);
    for (size_t i = 0; i < h_sh_out.size(); ++i) {
        h_sh_out[i] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
    }
    std::vector<float> h_sh_gate(kMaxT);
    std::vector<float> h_inj(static_cast<size_t>(kMaxT) * kHc);
    for (uint32_t t = 0u; t < kMaxT; ++t) {
        h_sh_gate[t] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f;
        for (uint32_t c = 0u; c < kHc; ++c) {
            h_inj[t * kHc + c] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 3.0f;
        }
    }
    std::vector<float> h_R_init(static_cast<size_t>(kMaxT) * kHc * kH);
    for (size_t i = 0; i < h_R_init.size(); ++i) {
        h_R_init[i] = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f;
    }

    float    *d_mid, *d_mid_gs, *d_weights, *d_sh_out, *d_sh_gate, *d_inj, *d_out, *d_part;
    __half   *d_mid_rot;
    int32_t  *d_selected, *d_active_exp;
    uint32_t *d_active_off, *d_active_flats, *d_n_active;
    CUDA_CHECK(cudaMalloc(&d_mid,          static_cast<size_t>(kMaxFlats) * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot,      static_cast<size_t>(kMaxFlats) * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs,       static_cast<size_t>(kMaxFlats) * kG128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights,      static_cast<size_t>(kMaxFlats) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,       static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_gate,      kMaxT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,          static_cast<size_t>(kMaxT) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out,          static_cast<size_t>(kMaxT) * kHc * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part,         static_cast<size_t>(kMaxFlats) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_selected,     static_cast<size_t>(kMaxFlats) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_exp,   kNumExperts * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_off,   (kNumExperts + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_flats, static_cast<size_t>(kMaxFlats) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_active,     sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_mid,     h_mid.data(),     h_mid.size() * sizeof(float),     cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_out,  h_sh_out.data(),  h_sh_out.size() * sizeof(float),  cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gate, h_sh_gate.data(), h_sh_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj,     h_inj.data(),     h_inj.size() * sizeof(float),     cudaMemcpyHostToDevice));

    /* Verify RHT16 + gsum128 for K = 512 across all kMaxFlats rows */
    std::vector<float> h_mid_rot_ref(static_cast<size_t>(kMaxFlats) * kI);
    std::vector<float> h_mid_gs_ref(static_cast<size_t>(kMaxFlats) * kG128);
    host_rht16_sign_f16(
        h_mid.data(), h_mid_rot_ref.data(), h_mid_gs_ref.data(),
        kMaxFlats, kI, qwen4::MOE_INT3_DN_RHT_SEED);

    CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
        d_mid_rot, d_mid_gs, d_mid, kMaxFlats, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr),
        "rht16_rows launch failed");
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<__half> h_mid_rot_gpu(static_cast<size_t>(kMaxFlats) * kI);
    std::vector<float>  h_mid_gs_gpu(static_cast<size_t>(kMaxFlats) * kG128);
    CUDA_CHECK(cudaMemcpy(h_mid_rot_gpu.data(), d_mid_rot, h_mid_rot_gpu.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_mid_gs_gpu.data(),  d_mid_gs,  h_mid_gs_gpu.size() * sizeof(float),   cudaMemcpyDeviceToHost));
    float max_rht_err = 0.0f, max_gs_err = 0.0f;
    for (size_t i = 0; i < h_mid_rot_gpu.size(); ++i) {
        max_rht_err = std::max(max_rht_err, std::fabs(__half2float(h_mid_rot_gpu[i]) - h_mid_rot_ref[i]));
    }
    for (size_t i = 0; i < h_mid_gs_gpu.size(); ++i) {
        max_gs_err = std::max(max_gs_err, std::fabs(h_mid_gs_gpu[i] - h_mid_gs_ref[i]));
    }
    std::printf("  B16-RHT(K=512) + gsum128: max_rot_err=%.3e, max_gsum_err=%.3e\n", max_rht_err, max_gs_err);
    CHECK(max_rht_err < 1e-6f && max_gs_err < 1e-5f, "B16-RHT(K=512) parity failure");

    /* Helper: compute exact CPU FP32 dot for (e, h_row) against rotated FP16 mid[flat] */
    auto cpu_down_dot = [&](uint32_t e, uint32_t h_row, uint32_t flat) -> float {
        const float* xr = h_mid_rot_ref.data() + static_cast<size_t>(flat) * kI;
        const size_t row_g0 = (static_cast<size_t>(e) * kH + h_row) * kG128;
        float dw[128];
        double total = 0.0;
        for (uint32_t g = 0u; g < kG128; ++g) {
            host_decode_g128(h_w0[row_g0 + g], h_w1[row_g0 + g], h_w2[row_g0 + g], h_sz[row_g0 + g], dw);
            const float* xg = xr + g * 128u;
            double gacc = 0.0;
            for (uint32_t k = 0u; k < 128u; ++k) gacc += static_cast<double>(dw[k]) * static_cast<double>(xg[k]);
            total += gacc;
        }
        return static_cast<float>(total);
    };

    auto build_routing = [&](uint32_t T, uint32_t NS, std::vector<int32_t>& h_sel, std::vector<float>& h_wt) {
        h_sel.resize(static_cast<size_t>(T) * NS);
        h_wt.resize(static_cast<size_t>(T) * NS);
        for (uint32_t t = 0u; t < T; ++t) {
            std::vector<uint8_t> used(kTestE, 0u);
            float wsum = 0.0f;
            for (uint32_t s = 0u; s < NS; ++s) {
                uint32_t e;
                if (s == 0u && T >= 8u) {
                    e = 0u; /* Force hot expert (cnt = T > 4!) */
                } else if (s == 1u && T >= 4u) {
                    e = (t < 3u) ? 1u : 2u; /* Force cnt == 3 and cnt > 4 */
                } else {
                    e = (xorshift32(rng) % (kTestE - 3u)) + 3u;
                }
                while (used[e]) e = (e + 1u) % kTestE;
                used[e] = 1u;
                h_sel[static_cast<size_t>(t) * NS + s] = static_cast<int32_t>(e);
                const float w = 0.1f + static_cast<float>(xorshift32(rng) & 0x3FFu) / 1024.0f;
                h_wt[static_cast<size_t>(t) * NS + s] = w;
                wsum += w;
            }
            for (uint32_t s = 0u; s < NS; ++s) h_wt[static_cast<size_t>(t) * NS + s] /= wsum;
        }
    };

    /* 2a. Direct T=1 kernel tests (routed-only AND fused shared + HC inject, eager + CUDA Graph) */
    auto check_t1 = [&](uint32_t NS, bool with_sh_hc, bool via_graph) {
        std::vector<int32_t> h_sel;
        std::vector<float>   h_wt;
        build_routing(1u, NS, h_sel, h_wt);
        CUDA_CHECK(cudaMemcpy(d_selected, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights,  h_wt.data(),  h_wt.size() * sizeof(float),    cudaMemcpyHostToDevice));

        const size_t out_elems = with_sh_hc ? (static_cast<size_t>(kHc) * kH) : static_cast<size_t>(kH);
        if (with_sh_hc) {
            CUDA_CHECK(cudaMemcpy(d_out, h_R_init.data(), out_elems * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            CUDA_CHECK(cudaMemset(d_out, 0, out_elems * sizeof(float)));
        }

        auto run_ops = [&](cudaStream_t st) {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, NS, kI, qwen4::MOE_INT3_DN_RHT_SEED, st), "rht t1 failed");
            CHECK(qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                d_out, d_mid_rot, d_mid_gs, d_selected, d_weights,
                with_sh_hc ? d_sh_out : nullptr,
                with_sh_hc ? d_sh_gate : nullptr,
                with_sh_hc ? d_inj : nullptr,
                wptrs, NS, kH, kI, with_sh_hc ? kHc : 0u, st), "down t1 failed");
        };

        if (via_graph) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_ops(stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        } else {
            run_ops(nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> h_got(out_elems);
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost));

        float max_abs = 0.0f;
        const float sh_g = with_sh_hc ? host_sigmoid(h_sh_gate[0]) : 0.0f;
        for (uint32_t h = 0u; h < kH; ++h) {
            double acc = 0.0;
            for (uint32_t s = 0u; s < NS; ++s) {
                acc += static_cast<double>(h_wt[s]) * static_cast<double>(cpu_down_dot(static_cast<uint32_t>(h_sel[s]), h, s));
            }
            if (with_sh_hc) {
                acc += static_cast<double>(sh_g) * static_cast<double>(h_sh_out[h]);
                for (uint32_t c = 0u; c < kHc; ++c) {
                    const float w_inj = 2.0f * host_sigmoid(h_inj[c] / static_cast<float>(kHc));
                    const float ref = h_R_init[static_cast<size_t>(c) * kH + h] + w_inj * static_cast<float>(acc);
                    const float got = h_got[static_cast<size_t>(c) * kH + h];
                    max_abs = std::max(max_abs, std::fabs(got - ref));
                }
            } else {
                max_abs = std::max(max_abs, std::fabs(h_got[h] - static_cast<float>(acc)));
            }
        }
        std::printf("  t1    NS=%2u %-7s %-5s: max_abs=%.3e\n",
                    NS, with_sh_hc ? "sh+HC" : "routed", via_graph ? "GRAPH" : "eager", max_abs);
        CHECK(max_abs < 1e-5f, "INT3-G128 exp_down T=1 max_abs >= 1e-5");
    };

    check_t1(8u,  false, false);
    check_t1(8u,  true,  false);
    check_t1(8u,  true,  true);
    check_t1(12u, false, false);
    check_t1(12u, true,  false);
    check_t1(12u, true,  true);

    /* 2b. Batched kernel tests across T in {1, 2, 4, 8, 16, 32} x NS in {8, 12} */
    auto check_batch = [&](uint32_t T, uint32_t NS, bool weighted_part, bool via_graph) {
        std::vector<int32_t> h_sel;
        std::vector<float>   h_wt;
        build_routing(T, NS, h_sel, h_wt);
        const uint32_t flats = T * NS;
        CUDA_CHECK(cudaMemcpy(d_selected, h_sel.data(), flats * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_weights,  h_wt.data(),  flats * sizeof(float),   cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_part, 0, static_cast<size_t>(flats) * kH * sizeof(float)));
        const size_t r_elems = static_cast<size_t>(T) * kHc * kH;
        CUDA_CHECK(cudaMemcpy(d_out, h_R_init.data(), r_elems * sizeof(float), cudaMemcpyHostToDevice));

        auto run_ops = [&](cudaStream_t st) {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, flats, kI, qwen4::MOE_INT3_DN_RHT_SEED, st), "rht batch failed");
            CHECK(qwen4::launch_moe_int3_pack_active_experts(
                d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_selected, T, kTestE, NS, st), "pack failed");
            CHECK(qwen4::launch_moe_int3_g128_down_batch(
                d_part, d_mid_rot, d_mid_gs,
                d_active_exp, d_active_off, d_active_flats, d_n_active,
                weighted_part ? d_weights : nullptr,
                wptrs, T, kTestE, NS, kH, kI, st), "down batch failed");
            CHECK(qwen4::launch_moe_int3_reduce_hc_batch(
                d_out, d_part, weighted_part ? nullptr : d_weights,
                d_sh_out, d_sh_gate, d_inj, T, NS, kH, kHc, st), "reduce hc batch failed");
        };

        if (via_graph) {
            cudaStream_t stream;
            CUDA_CHECK(cudaStreamCreate(&stream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            run_ops(stream);
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(stream));
        } else {
            run_ops(nullptr);
            CUDA_CHECK(cudaDeviceSynchronize());
        }

        std::vector<float> h_part_gpu(static_cast<size_t>(flats) * kH);
        std::vector<float> h_R_gpu(r_elems);
        CUDA_CHECK(cudaMemcpy(h_part_gpu.data(), d_part, h_part_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_R_gpu.data(),    d_out,  h_R_gpu.size() * sizeof(float),    cudaMemcpyDeviceToHost));

        float max_part_abs = 0.0f;
        float max_hc_abs   = 0.0f;
        /* In quick (sanitizer) mode, check a strided subset of rows on CPU to keep host loop fast */
        const uint32_t h_step = quick ? 32u : 1u;
        for (uint32_t t = 0u; t < T; ++t) {
            const float sh_g = host_sigmoid(h_sh_gate[t]);
            for (uint32_t h = 0u; h < kH; h += h_step) {
                double r_acc = 0.0;
                for (uint32_t s = 0u; s < NS; ++s) {
                    const uint32_t flat = t * NS + s;
                    const uint32_t e    = static_cast<uint32_t>(h_sel[flat]);
                    const float    dot  = cpu_down_dot(e, h, flat);
                    const float    pref = weighted_part ? (dot * h_wt[flat]) : dot;
                    const float    pgot = h_part_gpu[static_cast<size_t>(flat) * kH + h];
                    max_part_abs = std::max(max_part_abs, std::fabs(pgot - pref));
                    r_acc += static_cast<double>(dot) * static_cast<double>(h_wt[flat]);
                }
                r_acc += static_cast<double>(sh_g) * static_cast<double>(h_sh_out[static_cast<size_t>(t) * kH + h]);
                for (uint32_t c = 0u; c < kHc; ++c) {
                    const float w_inj = 2.0f * host_sigmoid(h_inj[t * kHc + c] / static_cast<float>(kHc));
                    const size_t idx  = (static_cast<size_t>(t) * kHc + c) * kH + h;
                    const float ref   = h_R_init[idx] + w_inj * static_cast<float>(r_acc);
                    max_hc_abs = std::max(max_hc_abs, std::fabs(h_R_gpu[idx] - ref));
                }
            }
        }
        std::printf("  batch T=%2u NS=%2u %-5s %-5s: part_max_abs=%.3e  hc_max_abs=%.3e\n",
                    T, NS, weighted_part ? "wt" : "unwt", via_graph ? "GRAPH" : "eager",
                    max_part_abs, max_hc_abs);
        CHECK(max_part_abs < 1e-5f, "INT3-G128 exp_down batch part max_abs >= 1e-5");
        CHECK(max_hc_abs   < 1e-5f, "INT3-G128 exp_down batch hc max_abs >= 1e-5");
    };

    const uint32_t Ts[]  = {1u, 2u, 4u, 8u, 16u, 32u};
    const uint32_t NSs[] = {8u, 12u};
    for (uint32_t T : Ts) {
        for (uint32_t NS : NSs) {
            check_batch(T, NS, true, false);
        }
    }
    check_batch(4u,  8u,  false, false);
    check_batch(16u, 8u,  true,  true);
    check_batch(16u, 12u, true,  true);
    check_batch(32u, 8u,  false, true);

    CUDA_CHECK(cudaFree(d_w0)); CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_sz));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_mid_rot)); CUDA_CHECK(cudaFree(d_mid_gs));
    CUDA_CHECK(cudaFree(d_weights)); CUDA_CHECK(cudaFree(d_sh_out)); CUDA_CHECK(cudaFree(d_sh_gate));
    CUDA_CHECK(cudaFree(d_inj)); CUDA_CHECK(cudaFree(d_out)); CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_selected)); CUDA_CHECK(cudaFree(d_active_exp));
    CUDA_CHECK(cudaFree(d_active_off)); CUDA_CHECK(cudaFree(d_active_flats)); CUDA_CHECK(cudaFree(d_n_active));
    std::printf("  PASS: All INT3-G128 exp_down parity & CUDA-Graph tests passed (< 1e-5)!\n");
}

/* ============================================================================
 * Test 3: Cold-DRAM GB10 Bandwidth Benchmark (INT3-G128 vs NVFP4 exp_down)
 * ============================================================================ */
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
    std::printf("\n[Bench] Cold-DRAM GB10 exp_down Bandwidth: INT3-G128 vs NVFP4 (E=256, H=2048, I=512, 48 MiB L2 flush)\n");

    /* INT3-G128 exp_down weights (256 experts x 2048 x 4 groups x 52 B = 104 MiB) */
    const size_t n_groups = static_cast<size_t>(kNumExperts) * kH * kG128; /* 2,097,152 */
    const size_t u4_bytes = n_groups * sizeof(uint4);
    const size_t sz_bytes = n_groups * sizeof(uint32_t);
    const double int3_bytes_per_exp = static_cast<double>(static_cast<uint64_t>(kH) * kG128 * 52ull); /* 425,984 B */

    uint4    *d_w0, *d_w1, *d_w2;
    uint32_t *d_sz;
    CUDA_CHECK(cudaMalloc(&d_w0, u4_bytes));
    CUDA_CHECK(cudaMalloc(&d_w1, u4_bytes));
    CUDA_CHECK(cudaMalloc(&d_w2, u4_bytes));
    CUDA_CHECK(cudaMalloc(&d_sz, sz_bytes));
    CUDA_CHECK(cudaMemset(d_w0, 0x5A, u4_bytes));
    CUDA_CHECK(cudaMemset(d_w1, 0xA5, u4_bytes));
    CUDA_CHECK(cudaMemset(d_w2, 0x3C, u4_bytes));
    CUDA_CHECK(cudaMemset(d_sz, 0x3C, sz_bytes));
    qwen4::MoeInt3DownLayerPtrs wptrs{d_w0, d_w1, d_w2, d_sz, true};

    /* NVFP4 exp_down + shared_down weights for direct apples-to-apples latency/BW comparison */
    const uint64_t nv4_eds = static_cast<uint64_t>(kH) * (kI >> 1);  /* 524,288 B/exp */
    const uint64_t nv4_ess = static_cast<uint64_t>(kH) * (kI >> 4);  /*  65,536 B/exp */
    const double nv4_bytes_per_exp = static_cast<double>(nv4_eds + nv4_ess); /* 589,824 B (4.5 bpw) */

    uint8_t *d_nv4_data, *d_nv4_bs, *d_sh_data, *d_sh_bs;
    float   *d_nv4_sc, *d_sh_sc;
    CUDA_CHECK(cudaMalloc(&d_nv4_data, static_cast<size_t>(kNumExperts) * nv4_eds));
    CUDA_CHECK(cudaMalloc(&d_nv4_bs,   static_cast<size_t>(kNumExperts) * nv4_ess));
    CUDA_CHECK(cudaMalloc(&d_nv4_sc,   kNumExperts * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_data,  nv4_eds));
    CUDA_CHECK(cudaMalloc(&d_sh_bs,    nv4_ess));
    CUDA_CHECK(cudaMalloc(&d_sh_sc,    sizeof(float)));
    CUDA_CHECK(cudaMemset(d_nv4_data, 0x33, static_cast<size_t>(kNumExperts) * nv4_eds));
    CUDA_CHECK(cudaMemset(d_nv4_bs,   0x38, static_cast<size_t>(kNumExperts) * nv4_ess));
    CUDA_CHECK(cudaMemset(d_sh_data,  0x33, nv4_eds));
    CUDA_CHECK(cudaMemset(d_sh_bs,    0x38, nv4_ess));
    std::vector<float> h_ones(kNumExperts, 0.02f);
    CUDA_CHECK(cudaMemcpy(d_nv4_sc, h_ones.data(), kNumExperts * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_sc,  h_ones.data(), sizeof(float),               cudaMemcpyHostToDevice));

    /* 48 MiB read-only L2 flush buffer */
    constexpr uint64_t kFlushU4 = (48ull * 1024ull * 1024ull) / sizeof(uint4);
    uint4    *d_flush = nullptr;
    uint32_t *d_sink  = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushU4 * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_sink,  sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x55, kFlushU4 * sizeof(uint4)));

    constexpr uint32_t kMaxT      = 32u;
    constexpr uint32_t kMaxNS     = 12u;
    constexpr uint32_t kMaxFlats  = kMaxT * kMaxNS;
    constexpr uint32_t kRingSlots = 8u;

    __half   *d_mid_rot;
    float    *d_mid, *d_mid_gs, *d_sh_mid, *d_sh_out, *d_sh_gate, *d_inj, *d_weights, *d_R, *d_part;
    int32_t  *d_sel_ring, *d_active_exp;
    uint32_t *d_active_off, *d_active_flats, *d_n_active;
    CUDA_CHECK(cudaMalloc(&d_mid,          static_cast<size_t>(kMaxFlats) * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot,      static_cast<size_t>(kMaxFlats) * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs,       static_cast<size_t>(kMaxFlats) * kG128 * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_mid,       static_cast<size_t>(kMaxT) * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,       static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_gate,      kMaxT * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,          static_cast<size_t>(kMaxT) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_weights,      static_cast<size_t>(kMaxFlats) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R,            static_cast<size_t>(kMaxT) * kHc * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part,         static_cast<size_t>(kMaxFlats) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_ring,     static_cast<size_t>(kRingSlots) * kMaxFlats * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_exp,   static_cast<size_t>(kRingSlots) * kNumExperts * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_off,   static_cast<size_t>(kRingSlots) * (kNumExperts + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_active_flats, static_cast<size_t>(kRingSlots) * kMaxFlats * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_n_active,     static_cast<size_t>(kRingSlots) * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemset(d_mid,     0x3E, static_cast<size_t>(kMaxFlats) * kI * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_mid_rot, 0x38, static_cast<size_t>(kMaxFlats) * kI * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_mid_gs,  0,    static_cast<size_t>(kMaxFlats) * kG128 * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sh_mid,  0x3E, static_cast<size_t>(kMaxT) * kI * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sh_out,  0x3E, static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sh_gate, 0,    kMaxT * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_inj,     0,    static_cast<size_t>(kMaxT) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_R,       0,    static_cast<size_t>(kMaxT) * kHc * kH * sizeof(float)));
    std::vector<float> h_rw(kMaxFlats, 0.125f);
    CUDA_CHECK(cudaMemcpy(d_weights, h_rw.data(), kMaxFlats * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* RHT16(K=512) overhead measurement (hot L2, as after gate_up) */
    for (uint32_t rows : {8u, 12u, 128u, 192u}) {
        for (int i = 0; i < warmup; ++i) {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, rows, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr), "rht bench failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float> ts;
        ts.reserve(static_cast<size_t>(iters));
        for (int i = 0; i < iters; ++i) {
            CUDA_CHECK(cudaEventRecord(ev0));
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, rows, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr), "rht bench failed");
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            ts.push_back(ms);
        }
        std::sort(ts.begin(), ts.end());
        std::printf("  rht16_rows (rows=%3u, K=512): median=%5.2f us\n", rows, static_cast<double>(ts[ts.size() / 2]) * 1000.0);
    }

    /* T=1 Cold-DRAM benchmark: INT3-G128 vs NVFP4 */
    auto run_t1_bench = [&](uint32_t NS) {
        std::vector<int32_t> h_sels(static_cast<size_t>(kRingSlots) * NS);
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            for (uint32_t s = 0u; s < NS; ++s) {
                h_sels[r * NS + s] = static_cast<int32_t>((r * 32u + s * 2u) % kNumExperts);
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel_ring, h_sels.data(), h_sels.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        auto time_fn = [&](auto fn) -> double {
            for (int i = 0; i < warmup; ++i) {
                l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
                fn(static_cast<uint32_t>(i) & (kRingSlots - 1u));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ts;
            ts.reserve(static_cast<size_t>(iters));
            for (int i = 0; i < iters; ++i) {
                l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
                const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
                CUDA_CHECK(cudaEventRecord(ev0));
                fn(r);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return static_cast<double>(ts[ts.size() / 2]) * 1000.0;
        };

        const double int3_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                d_R, d_mid_rot, d_mid_gs, d_sel_ring + r * NS, d_weights,
                d_sh_out, d_sh_gate, d_inj, wptrs, NS, kH, kI, kHc, nullptr), "bench int3 t1 failed");
        });
        const double int3_rht_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, NS, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr), "bench rht t1 failed");
            CHECK(qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                d_R, d_mid_rot, d_mid_gs, d_sel_ring + r * NS, d_weights,
                d_sh_out, d_sh_gate, d_inj, wptrs, NS, kH, kI, kHc, nullptr), "bench int3+rht t1 failed");
        });
        const double nv4_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_moe_down_reduce_hc_decode(
                d_R, d_part, d_mid, d_sh_mid, d_sel_ring + r * NS,
                nullptr, nullptr, nullptr, nullptr,
                d_weights, d_sh_gate, d_inj,
                Q4GB10_DTYPE_NVFP4, d_nv4_data, d_nv4_bs, d_nv4_sc,
                Q4GB10_DTYPE_NVFP4, d_sh_data, d_sh_bs, d_sh_sc,
                1u, kNumExperts, NS, kH, kI, kI, kI, kHc,
                nv4_eds, nv4_ess, false, nullptr), "bench nv4 t1 failed");
        });

        const double int3_bytes = static_cast<double>(NS) * int3_bytes_per_exp;
        const double nv4_bytes  = static_cast<double>(NS + 1u) * nv4_bytes_per_exp;
        const double int3_gbps  = int3_bytes / (int3_us * 1e-6) / 1e9;
        const double nv4_gbps   = nv4_bytes  / (nv4_us  * 1e-6) / 1e9;
        std::printf("  T= 1 NS=%2u | INT3-G128 (%5.2f MiB): %6.2f us (%6.2f GB/s) [+RHT=%6.2f us] | NVFP4+sh (%5.2f MiB): %6.2f us (%6.2f GB/s) | speedup=%.2fx\n",
                    NS, int3_bytes / 1048576.0, int3_us, int3_gbps, int3_rht_us,
                    nv4_bytes / 1048576.0, nv4_us, nv4_gbps, nv4_us / int3_rht_us);
    };

    /* Batched Cold-DRAM benchmark: INT3-G128 vs NVFP4 */
    auto run_batch_bench = [&](uint32_t T, uint32_t NS, uint32_t U_target) {
        uint32_t rng = 0xCAFE5678u + T * 29u + NS * 43u;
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
            int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK(qwen4::launch_moe_int3_pack_active_experts(
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxFlats,
                d_n_active + r,
                d_sel, T, kNumExperts, NS, nullptr), "bench pack failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t h_u = 0u;
        CUDA_CHECK(cudaMemcpy(&h_u, d_n_active, sizeof(uint32_t), cudaMemcpyDeviceToHost));

        auto time_fn = [&](auto fn) -> double {
            for (int i = 0; i < warmup; ++i) {
                l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
                fn(static_cast<uint32_t>(i) & (kRingSlots - 1u));
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> ts;
            ts.reserve(static_cast<size_t>(iters));
            for (int i = 0; i < iters; ++i) {
                l2_flush_read_kernel<<<192, 256>>>(d_flush, d_sink, kFlushU4);
                const uint32_t r = static_cast<uint32_t>(i) & (kRingSlots - 1u);
                CUDA_CHECK(cudaEventRecord(ev0));
                fn(r);
                CUDA_CHECK(cudaEventRecord(ev1));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                ts.push_back(ms);
            }
            std::sort(ts.begin(), ts.end());
            return static_cast<double>(ts[ts.size() / 2]) * 1000.0;
        };

        const double int3_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_moe_int3_g128_down_batch(
                d_part, d_mid_rot, d_mid_gs,
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxFlats,
                d_n_active + r,
                d_weights, wptrs, T, kNumExperts, NS, kH, kI, nullptr), "bench int3 batch failed");
        });
        const double int3_full_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                d_mid_rot, d_mid_gs, d_mid, T * NS, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr), "bench rht batch failed");
            CHECK(qwen4::launch_moe_int3_g128_down_batch(
                d_part, d_mid_rot, d_mid_gs,
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxFlats,
                d_n_active + r,
                d_weights, wptrs, T, kNumExperts, NS, kH, kI, nullptr), "bench int3 full failed");
            CHECK(qwen4::launch_moe_int3_reduce_hc_batch(
                d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, NS, kH, kHc, nullptr), "bench reduce failed");
        });
        const double nv4_us = time_fn([&](uint32_t r) {
            CHECK(qwen4::launch_moe_down_reduce_hc_decode(
                d_R, d_part, d_mid, d_sh_mid, d_sel_ring + static_cast<size_t>(r) * kMaxFlats,
                d_active_exp + r * kNumExperts,
                d_active_off + r * (kNumExperts + 1u),
                d_active_flats + static_cast<size_t>(r) * kMaxFlats,
                d_n_active + r,
                d_weights, d_sh_gate, d_inj,
                Q4GB10_DTYPE_NVFP4, d_nv4_data, d_nv4_bs, d_nv4_sc,
                Q4GB10_DTYPE_NVFP4, d_sh_data, d_sh_bs, d_sh_sc,
                T, kNumExperts, NS, kH, kI, kI, kI, kHc,
                nv4_eds, nv4_ess, (T >= 3u), nullptr), "bench nv4 batch failed");
        });

        const double int3_bytes = static_cast<double>(h_u) * int3_bytes_per_exp;
        const double nv4_bytes  = static_cast<double>(h_u + 1u) * nv4_bytes_per_exp;
        const double int3_gbps  = int3_bytes / (int3_us * 1e-6) / 1e9;
        const double nv4_gbps   = nv4_bytes  / (nv4_us  * 1e-6) / 1e9;
        std::printf("  T=%2u NS=%2u U=%2u | INT3-G128 (%5.2f MiB): %6.2f us (%6.2f GB/s) [full=%6.2f us] | NVFP4+sh (%5.2f MiB): %6.2f us (%6.2f GB/s) | speedup=%.2fx\n",
                    T, NS, h_u, int3_bytes / 1048576.0, int3_us, int3_gbps, int3_full_us,
                    nv4_bytes / 1048576.0, nv4_us, nv4_gbps, nv4_us / int3_full_us);
    };

    run_t1_bench(8u);
    run_t1_bench(12u);
    run_batch_bench(2u,  8u, 14u);
    run_batch_bench(4u,  8u, 24u);
    run_batch_bench(8u,  8u, 44u);
    run_batch_bench(16u, 8u, 64u);
    run_batch_bench(16u, 12u, 88u);
    run_batch_bench(32u, 8u, 96u);

    /* CUDA-Graphed multi-layer cold-DRAM replay (matches Qwen4 37-layer CUDA-Graphed decode/verify:
     * rotates across all 256 experts > 2x L2 with ZERO flush-tail bleed or host launch overhead!) */
    std::printf("\n[Bench] CUDA-Graphed Cold-DRAM Multi-Layer Replay (100%% cold 256-expert rotation, >52 MiB/replay)\n");
    {
        cudaStream_t gstream;
        CUDA_CHECK(cudaStreamCreate(&gstream));

        /* T=1 Graphed: 16 back-to-back layers rotating 256 experts (NS=8: 52 MiB, NS=12: 78 MiB) */
        for (uint32_t NS : {8u, 12u}) {
            constexpr uint32_t kGraphLayers = 16u;
            int32_t* d_sel_g = nullptr;
            CUDA_CHECK(cudaMalloc(&d_sel_g, static_cast<size_t>(kGraphLayers) * NS * sizeof(int32_t)));
            std::vector<int32_t> h_sel_g(static_cast<size_t>(kGraphLayers) * NS);
            for (uint32_t l = 0u; l < kGraphLayers; ++l) {
                for (uint32_t s = 0u; s < NS; ++s) {
                    h_sel_g[l * NS + s] = static_cast<int32_t>((l * 16u + s) % kNumExperts);
                }
            }
            CUDA_CHECK(cudaMemcpy(d_sel_g, h_sel_g.data(), h_sel_g.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

            auto time_graph = [&](auto body_fn) -> double {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
                for (uint32_t l = 0u; l < kGraphLayers; ++l) body_fn(l);
                CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                for (int i = 0; i < warmup; ++i) {
                    l2_flush_read_kernel<<<192, 256, 0, gstream>>>(d_flush, d_sink, kFlushU4);
                    CUDA_CHECK(cudaGraphLaunch(exec, gstream));
                }
                CUDA_CHECK(cudaStreamSynchronize(gstream));
                std::vector<float> ts;
                ts.reserve(static_cast<size_t>(iters));
                for (int i = 0; i < iters; ++i) {
                    l2_flush_read_kernel<<<192, 256, 0, gstream>>>(d_flush, d_sink, kFlushU4);
                    CUDA_CHECK(cudaStreamSynchronize(gstream));
                    CUDA_CHECK(cudaEventRecord(ev0, gstream));
                    CUDA_CHECK(cudaGraphLaunch(exec, gstream));
                    CUDA_CHECK(cudaEventRecord(ev1, gstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    ts.push_back(ms);
                }
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(graph));
                std::sort(ts.begin(), ts.end());
                return static_cast<double>(ts[ts.size() / 2]) * 1000.0 / static_cast<double>(kGraphLayers);
            };

            const double int3_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                    d_R, d_mid_rot, d_mid_gs, d_sel_g + l * NS, d_weights,
                    d_sh_out, d_sh_gate, d_inj, wptrs, NS, kH, kI, kHc, gstream), "graph int3 t1 failed");
            });
            const double int3_rht_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                    d_mid_rot, d_mid_gs, d_mid, NS, kI, qwen4::MOE_INT3_DN_RHT_SEED, gstream), "graph rht t1 failed");
                CHECK(qwen4::launch_moe_int3_g128_down_reduce_hc_t1(
                    d_R, d_mid_rot, d_mid_gs, d_sel_g + l * NS, d_weights,
                    d_sh_out, d_sh_gate, d_inj, wptrs, NS, kH, kI, kHc, gstream), "graph int3+rht t1 failed");
            });
            const double nv4_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_moe_down_reduce_hc_decode(
                    d_R, d_part, d_mid, d_sh_mid, d_sel_g + l * NS,
                    nullptr, nullptr, nullptr, nullptr,
                    d_weights, d_sh_gate, d_inj,
                    Q4GB10_DTYPE_NVFP4, d_nv4_data, d_nv4_bs, d_nv4_sc,
                    Q4GB10_DTYPE_NVFP4, d_sh_data, d_sh_bs, d_sh_sc,
                    1u, kNumExperts, NS, kH, kI, kI, kI, kHc,
                    nv4_eds, nv4_ess, false, gstream), "graph nv4 t1 failed");
            });
            const double int3_bytes = static_cast<double>(NS) * int3_bytes_per_exp;
            const double nv4_bytes  = static_cast<double>(NS + 1u) * nv4_bytes_per_exp;
            std::printf("  GRAPH T= 1 NS=%2u | INT3-G128 (%5.2f MiB/L): %6.2f us/L (%6.2f GB/s) [+RHT=%6.2f us/L] | NVFP4+sh (%5.2f MiB/L): %6.2f us/L (%6.2f GB/s) | speedup=%.2fx\n",
                        NS, int3_bytes / 1048576.0, int3_us, int3_bytes / (int3_us * 1e-6) / 1e9,
                        int3_rht_us, nv4_bytes / 1048576.0, nv4_us, nv4_bytes / (nv4_us * 1e-6) / 1e9,
                        nv4_us / int3_rht_us);
            CUDA_CHECK(cudaFree(d_sel_g));
        }

        /* Batched Graphed: 4 disjoint layers rotating all 256 experts (T=16 NS=8 U=64 -> 104 MiB/replay!) */
        for (uint32_t NS : {8u, 12u}) {
            const uint32_t T = 16u;
            const uint32_t U_target = (NS == 8u) ? 64u : 88u;
            constexpr uint32_t kGraphLayers = 4u;
            uint32_t rng = 0xCAFE9999u + NS * 7u;
            for (uint32_t r = 0u; r < kGraphLayers; ++r) {
                const uint32_t base_e = (r * 64u) % kNumExperts;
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
                int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
                CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK(qwen4::launch_moe_int3_pack_active_experts(
                    d_active_exp + r * kNumExperts,
                    d_active_off + r * (kNumExperts + 1u),
                    d_active_flats + static_cast<size_t>(r) * kMaxFlats,
                    d_n_active + r,
                    d_sel, T, kNumExperts, NS, gstream), "graph pack failed");
            }
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            uint32_t h_u = 0u;
            CUDA_CHECK(cudaMemcpy(&h_u, d_n_active, sizeof(uint32_t), cudaMemcpyDeviceToHost));

            auto time_graph = [&](auto body_fn) -> double {
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
                for (uint32_t l = 0u; l < kGraphLayers; ++l) body_fn(l);
                CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
                CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                for (int i = 0; i < warmup; ++i) {
                    l2_flush_read_kernel<<<192, 256, 0, gstream>>>(d_flush, d_sink, kFlushU4);
                    CUDA_CHECK(cudaGraphLaunch(exec, gstream));
                }
                CUDA_CHECK(cudaStreamSynchronize(gstream));
                std::vector<float> ts;
                ts.reserve(static_cast<size_t>(iters));
                for (int i = 0; i < iters; ++i) {
                    l2_flush_read_kernel<<<192, 256, 0, gstream>>>(d_flush, d_sink, kFlushU4);
                    CUDA_CHECK(cudaStreamSynchronize(gstream));
                    CUDA_CHECK(cudaEventRecord(ev0, gstream));
                    CUDA_CHECK(cudaGraphLaunch(exec, gstream));
                    CUDA_CHECK(cudaEventRecord(ev1, gstream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    float ms = 0.0f;
                    CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                    ts.push_back(ms);
                }
                CUDA_CHECK(cudaGraphExecDestroy(exec));
                CUDA_CHECK(cudaGraphDestroy(graph));
                std::sort(ts.begin(), ts.end());
                return static_cast<double>(ts[ts.size() / 2]) * 1000.0 / static_cast<double>(kGraphLayers);
            };

            const double int3_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_rot, d_mid_gs,
                    d_active_exp + l * kNumExperts,
                    d_active_off + l * (kNumExperts + 1u),
                    d_active_flats + static_cast<size_t>(l) * kMaxFlats,
                    d_n_active + l,
                    d_weights, wptrs, T, kNumExperts, NS, kH, kI, gstream), "graph int3 batch failed");
            });
            const double int3_full_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(
                    d_mid_rot, d_mid_gs, d_mid, T * NS, kI, qwen4::MOE_INT3_DN_RHT_SEED, gstream), "graph rht batch failed");
                CHECK(qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_rot, d_mid_gs,
                    d_active_exp + l * kNumExperts,
                    d_active_off + l * (kNumExperts + 1u),
                    d_active_flats + static_cast<size_t>(l) * kMaxFlats,
                    d_n_active + l,
                    d_weights, wptrs, T, kNumExperts, NS, kH, kI, gstream), "graph int3 full failed");
                CHECK(qwen4::launch_moe_int3_reduce_hc_batch(
                    d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, NS, kH, kHc, gstream), "graph reduce failed");
            });
            const double nv4_us = time_graph([&](uint32_t l) {
                CHECK(qwen4::launch_moe_down_reduce_hc_decode(
                    d_R, d_part, d_mid, d_sh_mid, d_sel_ring + static_cast<size_t>(l) * kMaxFlats,
                    d_active_exp + l * kNumExperts,
                    d_active_off + l * (kNumExperts + 1u),
                    d_active_flats + static_cast<size_t>(l) * kMaxFlats,
                    d_n_active + l,
                    d_weights, d_sh_gate, d_inj,
                    Q4GB10_DTYPE_NVFP4, d_nv4_data, d_nv4_bs, d_nv4_sc,
                    Q4GB10_DTYPE_NVFP4, d_sh_data, d_sh_bs, d_sh_sc,
                    T, kNumExperts, NS, kH, kI, kI, kI, kHc,
                    nv4_eds, nv4_ess, true, gstream), "graph nv4 batch failed");
            });
            const double int3_bytes = static_cast<double>(h_u) * int3_bytes_per_exp;
            const double nv4_bytes  = static_cast<double>(h_u + 1u) * nv4_bytes_per_exp;
            std::printf("  GRAPH T=%2u NS=%2u U=%2u | INT3-G128 (%5.2f MiB/L): %6.2f us/L (%6.2f GB/s) [full=%6.2f us/L] | NVFP4+sh (%5.2f MiB/L): %6.2f us/L (%6.2f GB/s) | speedup=%.2fx\n",
                        T, NS, h_u, int3_bytes / 1048576.0, int3_us, int3_bytes / (int3_us * 1e-6) / 1e9,
                        int3_full_us, nv4_bytes / 1048576.0, nv4_us, nv4_bytes / (nv4_us * 1e-6) / 1e9,
                        nv4_us / int3_full_us);
        }
        CUDA_CHECK(cudaStreamDestroy(gstream));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_w0)); CUDA_CHECK(cudaFree(d_w1));
    CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_sz));
    CUDA_CHECK(cudaFree(d_nv4_data)); CUDA_CHECK(cudaFree(d_nv4_bs)); CUDA_CHECK(cudaFree(d_nv4_sc));
    CUDA_CHECK(cudaFree(d_sh_data)); CUDA_CHECK(cudaFree(d_sh_bs)); CUDA_CHECK(cudaFree(d_sh_sc));
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_mid_rot)); CUDA_CHECK(cudaFree(d_mid_gs));
    CUDA_CHECK(cudaFree(d_sh_mid)); CUDA_CHECK(cudaFree(d_sh_out)); CUDA_CHECK(cudaFree(d_sh_gate));
    CUDA_CHECK(cudaFree(d_inj)); CUDA_CHECK(cudaFree(d_weights)); CUDA_CHECK(cudaFree(d_R));
    CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_sel_ring));
    CUDA_CHECK(cudaFree(d_active_exp)); CUDA_CHECK(cudaFree(d_active_off));
    CUDA_CHECK(cudaFree(d_active_flats)); CUDA_CHECK(cudaFree(d_n_active));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool run_bench = true;
    bool quick     = false;
    int  warmup    = 8;
    int  iters     = 35;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        else if (std::strcmp(argv[i], "--quick") == 0) { quick = true; run_bench = false; }
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Sprint 31A-2 MOEI3DN1 (INT3-G128 exp_down) Test Suite (%s, SM %d.%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_header_contract();
    test_moe_int3_down_parity(quick);
    if (run_bench) {
        bench_gb10_bandwidth(warmup, iters);
    }
    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
