/*
 * Track 36A Standalone Unit Parity, CUDA-Graph, Sanitizer, and Cold-DRAM
 * Head-to-Head A/B Microbench: 16x16 Trellis MoE ("MOETRL1") vs MOEI3 ("MOEI3GU1/DN1")
 * for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Clean-room MIT implementation. ZERO hardcoded local paths, ZERO libcuda.so.
 *
 * Build (into build/test_s36a_moe_trellis):
 *   nvcc -gencode arch=compute_121a,code=sm_121a -O3 -lineinfo -std=c++17 \
 *        --ptxas-options=--warn-on-local-memory-usage \
 *        -Xcompiler "-Wall -Wextra -Wno-unused-parameter -pthread" \
 *        -Isrc -Isrc/core -Isrc/models/qwen4 \
 *        tests/test_s36a_moe_trellis.cu \
 *        src/models/qwen4/kernels_moe_trellis.cu \
 *        build/models/qwen4/kernels_moe_int3.o \
 *        -o build/test_s36a_moe_trellis
 */

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "kernels_moe_trellis.h"
#include "sidecar_format.h"
#include "trellis_format.h"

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
constexpr uint32_t kHc         = 4u;
constexpr float    kInvSqrt128 = 0.08838834764831845f;
constexpr float    kCMul1      = 0.00676727294921875f;

uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

float host_sigmoid(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

float host_silu(float x) {
    return x * host_sigmoid(x);
}

void host_fwht128_inplace(float* buf) {
    for (uint32_t len = 1u; len < 128u; len <<= 1) {
        for (uint32_t i = 0u; i < 128u; i += 2u * len) {
            for (uint32_t j = 0u; j < len; ++j) {
                const float u = buf[i + j];
                const float v = buf[i + j + len];
                buf[i + j]       = u + v;
                buf[i + j + len] = u - v;
            }
        }
    }
    for (uint32_t i = 0u; i < 128u; ++i) buf[i] *= kInvSqrt128;
}

float host_f16_bits_to_f32(uint16_t bits) {
    __half_raw r{bits};
    return __half2float(__half(r));
}

float host_round_e4m3(float v) {
    __half h = __float2half(v);
    __nv_fp8_storage_t q = __nv_cvt_halfraw_to_fp8(static_cast<__half_raw>(h), __NV_SATFINITE, __NV_E4M3);
    __half_raw hr = __nv_cvt_fp8_to_halfraw(q, __NV_E4M3);
    return __half2float(__half(hr));
}

void host_decode_pair(uint32_t state, uint32_t cb_id, float& v0, float& v1) {
    if (cb_id == qwen4::MOE_TRELLIS_CB_PMCGX_F16 || cb_id == qwen4::MOE_TRELLIS_CB_PMCGX_E4M3) {
        uint32_t x1 = ((state * 0xCBAC1FEDu) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        uint32_t x2 = ((state * 0xBCA14C51u) & 0x8FFF8FFFu) ^ 0x3B603B60u;
        float a0 = host_f16_bits_to_f32(static_cast<uint16_t>(x1 & 0xFFFFu));
        float a1 = host_f16_bits_to_f32(static_cast<uint16_t>(x1 >> 16));
        float b0 = host_f16_bits_to_f32(static_cast<uint16_t>(x2 & 0xFFFFu));
        float b1 = host_f16_bits_to_f32(static_cast<uint16_t>(x2 >> 16));
        v0 = __half2float(__float2half(a0 + b1));
        v1 = __half2float(__float2half(a1 + b0));
        if (cb_id == qwen4::MOE_TRELLIS_CB_PMCGX_E4M3) {
            v0 = host_round_e4m3(v0);
            v1 = host_round_e4m3(v1);
        }
    } else {
        uint32_t x1 = state * 0x13755EC1u;
        uint32_t x2 = state * 0xF8D9B559u;
        auto byte_at = [](uint32_t x, uint32_t b) -> uint32_t { return (x >> (8u * b)) & 0xFFu; };
        uint32_t s0 = byte_at(x1, 0) + byte_at(x1, 1) + byte_at(x2, 2) + byte_at(x2, 3);
        uint32_t s1 = byte_at(x1, 2) + byte_at(x1, 3) + byte_at(x2, 0) + byte_at(x2, 1);
        if (cb_id == qwen4::MOE_TRELLIS_CB_PMUL1X_F16) {
            v0 = static_cast<float>(static_cast<int>(s0) - 510) * kCMul1;
            v1 = static_cast<float>(static_cast<int>(s1) - 510) * kCMul1;
        } else {
            double c = static_cast<double>(host_f16_bits_to_f32(0x1EEEu));
            double d = static_cast<double>(host_f16_bits_to_f32(0xC931u));
            float h0 = __half2float(__float2half(static_cast<float>((1024.0 + static_cast<double>(s0)) * c + d)));
            float h1 = __half2float(__float2half(static_cast<float>((1024.0 + static_cast<double>(s1)) * c + d)));
            v0 = host_round_e4m3(h0);
            v1 = host_round_e4m3(h1);
        }
    }
}

void host_decode_tile_nk(const uint32_t* tile, uint32_t k2, uint32_t cb_id, float out_nk[16][16]) {
    const uint32_t nw = 4u * k2;
    const uint32_t total = 32u * nw;
    auto get_bit = [&](uint32_t bit_idx) -> uint32_t {
        const uint32_t b = bit_idx % total;
        const uint32_t w = b >> 5;
        const uint32_t s = 31u - (b & 31u);
        return (tile[w] >> s) & 1u;
    };
    for (uint32_t t = 0u; t < 32u; ++t) {
        const uint32_t grp  = t >> 2;
        const uint32_t tid4 = t & 3u;
        const uint32_t k0   = 2u * tid4;
        const uint32_t coords[4][2] = {
            {grp, k0}, {grp, k0 + 8u}, {grp + 8u, k0}, {grp + 8u, k0 + 8u}
        };
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t p = 4u * t + q;
            int start = static_cast<int>((p + 1u) * k2) - 12;
            if (start < 0) start += static_cast<int>(total);
            uint32_t st = 0u;
            for (uint32_t b = 0u; b < 12u; ++b) {
                st = (st << 1) | get_bit(static_cast<uint32_t>(start) + b);
            }
            float v0, v1;
            host_decode_pair(st, cb_id, v0, v1);
            out_nk[coords[q][0]][coords[q][1]]      = v0;
            out_nk[coords[q][0]][coords[q][1] + 1u] = v1;
        }
    }
}

/* ============================================================================
 * L2 Flush Kernel (64 MiB cold-DRAM guarantee on GB10 24 MiB L2)
 * ============================================================================ */

__global__ void l2_flush_read_kernel(const uint4* __restrict__ buf, uint32_t* __restrict__ sink, size_t n_u4) {
    const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t acc = 0u;
    for (size_t i = tid; i < n_u4; i += stride) {
        const uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (tid == 0u) sink[0] = acc;
}

/* ============================================================================
 * Test 1: MOETRL1 Binary Header Contract & Pointer Arithmetic
 * ============================================================================ */

void test_header_contract() {
    std::printf("[Test 1] MOETRL1 binary header contract & pointer resolver...\n");

    const char* vec = "123456789";
    CHECK(qwen4::trellis_crc32(vec, 9) == 0xCBF43926u, "IEEE CRC32 check vector mismatch");

    for (uint32_t pk : {uint32_t(qwen4::MOE_TRELLIS_PROJ_GATE_UP), uint32_t(qwen4::MOE_TRELLIS_PROJ_DOWN)}) {
        for (uint32_t k2 : {4u, 5u, 6u}) {
            qwen4::MoeTrellisHeader h{};
            std::memcpy(h.magic, qwen4::MOE_TRELLIS_MAGIC, 8);
            h.version      = qwen4::MOE_TRELLIS_VERSION;
            h.proj_kind    = pk;
            h.num_layers   = 40u;
            h.first_layer  = 2u;
            h.end_layer    = 38u;
            h.num_experts  = kNumExperts;
            h.H            = kH;
            h.I            = kI;
            h.k2           = k2;
            h.state_bits   = qwen4::MOE_TRELLIS_STATE_BITS;
            h.codebook_id  = qwen4::MOE_TRELLIS_CB_PMUL1X_F16;
            h.had_block    = qwen4::MOE_TRELLIS_HAD_BLOCK;
            h.sign_seed    = (pk == qwen4::MOE_TRELLIS_PROJ_GATE_UP) ? qwen4::MOE_TRELLIS_SIGN_SEED_IN
                                                                     : qwen4::MOE_TRELLIS_SIGN_SEED_OUT;
            h.data_offset  = qwen4::MOE_TRELLIS_DATA_OFFSET;
            h.file_size    = qwen4::moe_trellis_expected_file_size(h);
            h.sample_crc32 = 0x12345678u;
            h.header_crc32 = qwen4::moe_trellis_compute_header_crc32(h);

            CHECK(qwen4::moe_trellis_stored_layers(h) == 37u, "stored_layers != 37");
            CHECK(qwen4::validate_moe_trellis_header(h, h.file_size, pk, 40u, kNumExperts, kH, kI),
                  "valid MOETRL1 header rejected");

            auto bad = h;
            bad.sign_seed ^= 1u;
            CHECK(!qwen4::validate_moe_trellis_header(bad, bad.file_size), "corrupted CRC accepted");
            CHECK(!qwen4::validate_moe_trellis_header(h, h.file_size + 1ull), "file size mismatch accepted");

            const uintptr_t base = 0x40000000ull;
            const uint8_t* ptr   = reinterpret_cast<const uint8_t*>(base);
            if (pk == qwen4::MOE_TRELLIS_PROJ_GATE_UP) {
                CHECK(!qwen4::moe_trellis_gu_layer_ptrs_for_layer(ptr, h, 1u).ready, "L1 should not be ready");
                auto lp2 = qwen4::moe_trellis_gu_layer_ptrs_for_layer(ptr, h, 2u);
                CHECK(lp2.ready && reinterpret_cast<uintptr_t>(lp2.g_tiles) == base, "L2 g_tiles mismatch");
                CHECK(qwen4::moe_trellis_gu_layer_ptrs_for_layer(ptr, h, 38u).ready, "L38 should be ready");
                CHECK(!qwen4::moe_trellis_gu_layer_ptrs_for_layer(ptr, h, 39u).ready, "L39 should not be ready");
            } else {
                CHECK(!qwen4::moe_trellis_down_layer_ptrs_for_layer(ptr, h, 1u).ready, "L1 dn should not be ready");
                auto lp2 = qwen4::moe_trellis_down_layer_ptrs_for_layer(ptr, h, 2u);
                CHECK(lp2.ready && reinterpret_cast<uintptr_t>(lp2.d_tiles) == base, "L2 d_tiles mismatch");
                CHECK(qwen4::moe_trellis_down_layer_ptrs_for_layer(ptr, h, 38u).ready, "L38 dn should be ready");
                CHECK(!qwen4::moe_trellis_down_layer_ptrs_for_layer(ptr, h, 39u).ready, "L39 dn should not be ready");
            }
        }
    }
    std::printf("  PASS: MOETRL1 (256B, crc@84, k2={4,5,6}, GU+DN, 37 layers) contract verified.\n");
}

/* ============================================================================
 * Test 2: End-to-End FP32 Parity + CUDA Graph Replay Across k2, CB, T, NS
 * ============================================================================ */

void test_trellis_parity_case(uint32_t k2, uint32_t cb_id, const std::vector<uint32_t>& t_list, bool test_graph) {
    constexpr uint32_t kTestE = 8u;
    const uint32_t nw = 4u * k2;
    const size_t gu_tiles_words = static_cast<size_t>(kTestE) * (kI / 16u) * (kH / 16u) * nw;
    const size_t dn_tiles_words = static_cast<size_t>(kTestE) * (kH / 16u) * (kI / 16u) * nw;

    uint32_t rng = 0x13579BDFu ^ (k2 * 1009u) ^ (cb_id * 7919u);
    std::vector<uint32_t> h_g_tiles(gu_tiles_words), h_u_tiles(gu_tiles_words), h_d_tiles(dn_tiles_words);
    for (size_t i = 0; i < gu_tiles_words; ++i) {
        h_g_tiles[i] = xorshift32(rng);
        h_u_tiles[i] = xorshift32(rng);
        h_d_tiles[i] = xorshift32(rng);
    }

    std::vector<__half> h_g_su(kTestE * (kH / 128u)), h_u_su(kTestE * (kH / 128u)), h_d_sv(kTestE * (kH / 128u));
    std::vector<__half> h_g_svh(kTestE * kI), h_u_svh(kTestE * kI), h_d_suh(kTestE * kI);
    auto rand_f16 = [&](float lo, float hi) -> __half {
        float u = static_cast<float>(xorshift32(rng) & 0xFFFFu) / 65535.0f;
        return __float2half(lo + u * (hi - lo));
    };
    for (size_t i = 0; i < h_g_su.size(); ++i) {
        h_g_su[i] = rand_f16(0.015f, 0.045f);
        h_u_su[i] = rand_f16(0.015f, 0.045f);
        h_d_sv[i] = rand_f16(0.015f, 0.045f);
    }
    for (size_t i = 0; i < h_g_svh.size(); ++i) {
        float s0 = (xorshift32(rng) & 1u) ? -1.0f : 1.0f;
        float s1 = (xorshift32(rng) & 1u) ? -1.0f : 1.0f;
        float s2 = (xorshift32(rng) & 1u) ? -1.0f : 1.0f;
        h_g_svh[i] = __float2half(s0 * (0.02f + 0.03f * (static_cast<float>(xorshift32(rng) & 255u) / 255.0f)));
        h_u_svh[i] = __float2half(s1 * (0.02f + 0.03f * (static_cast<float>(xorshift32(rng) & 255u) / 255.0f)));
        h_d_suh[i] = __float2half(s2 * (0.02f + 0.03f * (static_cast<float>(xorshift32(rng) & 255u) / 255.0f)));
    }

    /* Decode exact FP32 rotated weight matrices T_g, T_u, T_d on CPU for exact reference */
    std::vector<float> h_Tg(static_cast<size_t>(kTestE) * kI * kH);
    std::vector<float> h_Tu(static_cast<size_t>(kTestE) * kI * kH);
    std::vector<float> h_Td(static_cast<size_t>(kTestE) * kH * kI);
    float tile_buf[16][16];
    for (uint32_t e = 0u; e < kTestE; ++e) {
        for (uint32_t n16 = 0u; n16 < kI / 16u; ++n16) {
            for (uint32_t k16 = 0u; k16 < kH / 16u; ++k16) {
                const size_t toff = ((static_cast<size_t>(e) * (kI / 16u) + n16) * (kH / 16u) + k16) * nw;
                host_decode_tile_nk(&h_g_tiles[toff], k2, cb_id, tile_buf);
                for (uint32_t r = 0u; r < 16u; ++r)
                    for (uint32_t c = 0u; c < 16u; ++c)
                        h_Tg[(static_cast<size_t>(e) * kI + n16 * 16u + r) * kH + k16 * 16u + c] = tile_buf[r][c];
                host_decode_tile_nk(&h_u_tiles[toff], k2, cb_id, tile_buf);
                for (uint32_t r = 0u; r < 16u; ++r)
                    for (uint32_t c = 0u; c < 16u; ++c)
                        h_Tu[(static_cast<size_t>(e) * kI + n16 * 16u + r) * kH + k16 * 16u + c] = tile_buf[r][c];
            }
        }
        for (uint32_t n16 = 0u; n16 < kH / 16u; ++n16) {
            for (uint32_t k16 = 0u; k16 < kI / 16u; ++k16) {
                const size_t toff = ((static_cast<size_t>(e) * (kH / 16u) + n16) * (kI / 16u) + k16) * nw;
                host_decode_tile_nk(&h_d_tiles[toff], k2, cb_id, tile_buf);
                for (uint32_t r = 0u; r < 16u; ++r)
                    for (uint32_t c = 0u; c < 16u; ++c)
                        h_Td[(static_cast<size_t>(e) * kH + n16 * 16u + r) * kI + k16 * 16u + c] = tile_buf[r][c];
            }
        }
    }

    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_gsv, *d_usu, *d_usv, *d_dsu, *d_dsv;
    CUDA_CHECK(cudaMalloc(&d_gt, gu_tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ut, gu_tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dt, dn_tiles_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_gsu, h_g_su.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usu, h_u_su.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsv, h_d_sv.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gsv, h_g_svh.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usv, h_u_svh.size() * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsu, h_d_suh.size() * sizeof(__half)));

    CUDA_CHECK(cudaMemcpy(d_gt, h_g_tiles.data(), gu_tiles_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ut, h_u_tiles.data(), gu_tiles_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_d_tiles.data(), dn_tiles_words * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsu, h_g_su.data(), h_g_su.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usu, h_u_su.data(), h_u_su.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsv, h_d_sv.data(), h_d_sv.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gsv, h_g_svh.data(), h_g_svh.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_usv, h_u_svh.data(), h_u_svh.size() * sizeof(__half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dsu, h_d_suh.data(), h_d_suh.size() * sizeof(__half), cudaMemcpyHostToDevice));

    const uint32_t seed_in  = qwen4::trellis_layer_sign_seed(qwen4::MOE_TRELLIS_SIGN_SEED_IN, 7u);
    const uint32_t seed_out = qwen4::trellis_layer_sign_seed(qwen4::MOE_TRELLIS_SIGN_SEED_OUT, 7u);
    qwen4::MoeTrellisGuLayerPtrs   gu_w{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2, cb_id, seed_in, true};
    qwen4::MoeTrellisDownLayerPtrs dn_w{d_dt, d_dsu, d_dsv, k2, cb_id, seed_out, true};

    uint32_t max_T = 1u;
    for (uint32_t t : t_list) max_T = std::max(max_T, t);
    constexpr uint32_t kNS = 8u;
    const uint32_t max_slots = max_T * kNS;

    std::vector<float> h_x(static_cast<size_t>(max_T) * kH);
    std::vector<float> h_sh_out(static_cast<size_t>(max_T) * kH);
    std::vector<float> h_sh_gate(max_T);
    std::vector<float> h_inj(static_cast<size_t>(max_T) * kHc);
    std::vector<float> h_R_init(static_cast<size_t>(max_T) * kHc * kH);
    std::vector<float> h_rw(max_slots);
    for (auto& v : h_x)      v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.8f;
    for (auto& v : h_sh_out) v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.3f;
    for (auto& v : h_sh_gate) v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.0f;
    for (auto& v : h_inj)    v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 2.5f;
    for (auto& v : h_R_init) v = (static_cast<float>(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.4f;
    for (auto& v : h_rw)     v = 0.05f + 0.2f * (static_cast<float>(xorshift32(rng) & 255u) / 255.0f);

    float *d_x, *d_gu_rot, *d_mid, *d_part, *d_yrot, *d_rw, *d_sh_out, *d_sh_gate, *d_inj, *d_R;
    __half *d_x_rot, *d_mid_rot;
    int32_t *d_sel, *d_aexp;
    uint32_t *d_aoff, *d_aflats, *d_nact;

    CUDA_CHECK(cudaMalloc(&d_x,       static_cast<size_t>(max_T) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot,   static_cast<size_t>(max_T) * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gu_rot,  static_cast<size_t>(max_slots) * 2u * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid,     static_cast<size_t>(max_slots) * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot, static_cast<size_t>(max_slots) * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_part,    static_cast<size_t>(max_slots) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yrot,    static_cast<size_t>(max_T) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rw,      static_cast<size_t>(max_slots) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,  static_cast<size_t>(max_T) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_gate, static_cast<size_t>(max_T) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,     static_cast<size_t>(max_T) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R,       static_cast<size_t>(max_T) * kHc * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel,     static_cast<size_t>(max_slots) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aexp,    kTestE * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aoff,    (kTestE + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_aflats,  static_cast<size_t>(max_slots) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nact,    sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpy(d_x,       h_x.data(),       h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_rw,      h_rw.data(),      h_rw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_out,  h_sh_out.data(),  h_sh_out.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_sh_gate, h_sh_gate.data(), h_sh_gate.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_inj,     h_inj.data(),     h_inj.size() * sizeof(float), cudaMemcpyHostToDevice));

    double worst_rel = 0.0;
    for (uint32_t T : t_list) {
        std::vector<int32_t> h_sel(static_cast<size_t>(T) * kNS);
        for (uint32_t t = 0u; t < T; ++t) {
            /* Deterministic mix of cnt=1, cnt=2, and cnt>=3 (up to cnt>16 for T>=32!) */
            for (uint32_t s = 0u; s < kNS; ++s) {
                if (T == 1u) {
                    h_sel[t * kNS + s] = static_cast<int32_t>(s % kTestE);
                } else if (s == 0u) {
                    h_sel[t * kNS + s] = 0; /* hot expert: cnt == T (tests M_CHUNK>16 at T=24,32,64!) */
                } else {
                    h_sel[t * kNS + s] = static_cast<int32_t>((t + s) % kTestE);
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_R, h_R_init.data(), static_cast<size_t>(T) * kHc * kH * sizeof(float), cudaMemcpyHostToDevice));

        auto run_pipeline = [&](cudaStream_t st) {
            CHECK(qwen4::launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, kH, seed_in, st), "had128_in failed");
            if (T == 1u) {
                CHECK(qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, gu_w, kNS, kI, kH, st), "gu_t1 failed");
                CHECK(qwen4::launch_moe_trellis_swiglu_had128(d_mid, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, kNS, kI, st), "swiglu failed");
                CHECK(qwen4::launch_moe_trellis_down_t1(d_yrot, d_mid_rot, d_sel, d_rw, dn_w, kNS, kH, kI, st), "dn_t1 failed");
                CHECK(qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_yrot, nullptr, d_sh_out, d_sh_gate, d_inj, 1u, 1u, kH, kHc, seed_out, st), "red_t1 failed");
            } else {
                CHECK(qwen4::launch_moe_trellis_pack_active_experts(d_aexp, d_aoff, d_aflats, d_nact, d_sel, T, kTestE, kNS, st), "pack failed");
                CHECK(qwen4::launch_moe_trellis_gate_up_batch(d_gu_rot, d_x_rot, d_aexp, d_aoff, d_aflats, d_nact, gu_w, T, kTestE, kNS, kI, kH, st), "gu_batch failed");
                CHECK(qwen4::launch_moe_trellis_swiglu_had128(d_mid, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, T * kNS, kI, st), "swiglu batch failed");
                CHECK(qwen4::launch_moe_trellis_down_batch(d_part, d_mid_rot, d_aexp, d_aoff, d_aflats, d_nact, d_rw, dn_w, T, kTestE, kNS, kH, kI, st), "dn_batch failed");
                CHECK(qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, kNS, kH, kHc, seed_out, st), "red_batch failed");
            }
        };

        run_pipeline(nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float> h_R_gpu(static_cast<size_t>(T) * kHc * kH);
        CUDA_CHECK(cudaMemcpy(h_R_gpu.data(), d_R, h_R_gpu.size() * sizeof(float), cudaMemcpyDeviceToHost));

        /* Exact FP32 CPU reference (checking tokens 0, T/2, T-1 for speed when T is large) */
        std::vector<uint32_t> check_toks = {0u};
        if (T > 2u) check_toks.push_back(T / 2u);
        if (T > 1u) check_toks.push_back(T - 1u);

        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t tok : check_toks) {
            std::vector<float> xr(kH);
            for (uint32_t blk = 0u; blk < kH / 128u; ++blk) {
                float buf[128];
                for (uint32_t i = 0u; i < 128u; ++i) {
                    const uint32_t h = blk * 128u + i;
                    buf[i] = h_x[static_cast<size_t>(tok) * kH + h] * qwen4::trellis_rht_sign(h, seed_in);
                }
                host_fwht128_inplace(buf);
                for (uint32_t i = 0u; i < 128u; ++i) {
                    xr[blk * 128u + i] = __half2float(__float2half(buf[i]));
                }
            }

            std::vector<float> y_rot_sum(kH, 0.0f);
            for (uint32_t s = 0u; s < kNS; ++s) {
                const uint32_t flat = tok * kNS + s;
                const uint32_t e = static_cast<uint32_t>(h_sel[flat]);
                std::vector<float> gr(kI, 0.0f), ur(kI, 0.0f);
                for (uint32_t r = 0u; r < kI; ++r) {
                    double gs_acc = 0.0, us_acc = 0.0;
                    for (uint32_t blk = 0u; blk < kH / 128u; ++blk) {
                        const double gsu = __half2float(h_g_su[e * (kH / 128u) + blk]);
                        const double usu = __half2float(h_u_su[e * (kH / 128u) + blk]);
                        double gb = 0.0, ub = 0.0;
                        const size_t row_off = (static_cast<size_t>(e) * kI + r) * kH + blk * 128u;
                        for (uint32_t i = 0u; i < 128u; ++i) {
                            gb += static_cast<double>(h_Tg[row_off + i]) * static_cast<double>(xr[blk * 128u + i]);
                            ub += static_cast<double>(h_Tu[row_off + i]) * static_cast<double>(xr[blk * 128u + i]);
                        }
                        gs_acc += gb * gsu;
                        us_acc += ub * usu;
                    }
                    gr[r] = static_cast<float>(gs_acc);
                    ur[r] = static_cast<float>(us_acc);
                }
                std::vector<float> mr(kI);
                for (uint32_t blk = 0u; blk < kI / 128u; ++blk) {
                    host_fwht128_inplace(&gr[blk * 128u]);
                    host_fwht128_inplace(&ur[blk * 128u]);
                    float mb[128];
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        const uint32_t idx = blk * 128u + i;
                        const float g = gr[idx] * __half2float(h_g_svh[e * kI + idx]);
                        const float u = ur[idx] * __half2float(h_u_svh[e * kI + idx]);
                        mb[i] = host_silu(g) * u * __half2float(h_d_suh[e * kI + idx]);
                    }
                    host_fwht128_inplace(mb);
                    for (uint32_t i = 0u; i < 128u; ++i) {
                        mr[blk * 128u + i] = __half2float(__float2half(mb[i]));
                    }
                }
                const float rw = h_rw[flat];
                for (uint32_t r = 0u; r < kH; ++r) {
                    const float sv = __half2float(h_d_sv[e * (kH / 128u) + (r >> 7)]) * rw;
                    double acc = 0.0;
                    const size_t row_off = (static_cast<size_t>(e) * kH + r) * kI;
                    for (uint32_t c = 0u; c < kI; ++c) {
                        acc += static_cast<double>(h_Td[row_off + c]) * static_cast<double>(mr[c]);
                    }
                    y_rot_sum[r] += static_cast<float>(acc) * sv;
                }
            }

            for (uint32_t blk = 0u; blk < kH / 128u; ++blk) {
                host_fwht128_inplace(&y_rot_sum[blk * 128u]);
            }
            const float sh_g = host_sigmoid(h_sh_gate[tok]);
            for (uint32_t h = 0u; h < kH; ++h) {
                const float y_tot = y_rot_sum[h] * qwen4::trellis_rht_sign(h, seed_out) +
                                    sh_g * h_sh_out[static_cast<size_t>(tok) * kH + h];
                for (uint32_t c = 0u; c < kHc; ++c) {
                    const float w_inj = 2.0f * host_sigmoid(h_inj[static_cast<size_t>(tok) * kHc + c] / static_cast<float>(kHc));
                    const size_t idx = (static_cast<size_t>(tok) * kHc + c) * kH + h;
                    const float ref = h_R_init[idx] + w_inj * y_tot;
                    const float got = h_R_gpu[idx];
                    const double d = static_cast<double>(got) - static_cast<double>(ref);
                    err2 += d * d;
                    ref2 += static_cast<double>(ref) * static_cast<double>(ref);
                }
            }
        }
        const double rel = std::sqrt(err2 / std::max(ref2, 1e-18));
        worst_rel = std::max(worst_rel, rel);
        CHECK(rel < 1.5e-4, "End-to-end FP32 parity rel_l2 exceeded 1.5e-4!");

        /* Optional CUDA Graph capture & bit-exact replay check on T=1 and T=16 */
        if (test_graph && (T == 1u || T == 16u)) {
            cudaStream_t gstream;
            CUDA_CHECK(cudaStreamCreate(&gstream));
            CUDA_CHECK(cudaMemcpyAsync(d_R, h_R_init.data(), static_cast<size_t>(T) * kHc * kH * sizeof(float), cudaMemcpyHostToDevice, gstream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(gstream, cudaStreamCaptureModeGlobal));
            run_pipeline(gstream);
            CUDA_CHECK(cudaStreamEndCapture(gstream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, gstream));
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            std::vector<float> h_R_graph(static_cast<size_t>(T) * kHc * kH);
            CUDA_CHECK(cudaMemcpy(h_R_graph.data(), d_R, h_R_graph.size() * sizeof(float), cudaMemcpyDeviceToHost));
            double gdiff = 0.0;
            for (size_t i = 0; i < h_R_graph.size(); ++i) {
                gdiff = std::max(gdiff, std::fabs(static_cast<double>(h_R_graph[i]) - static_cast<double>(h_R_gpu[i])));
            }
            CHECK(gdiff < 1e-6, "CUDA Graph replay mismatch vs eager launch!");
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));
            CUDA_CHECK(cudaStreamDestroy(gstream));
        }
    }

    std::printf("  PASS: k2=%u (K=%.1f) cb=%u parity across %zu T-sizes (worst rel_l2=%.2e)%s\n",
                k2, 0.5 * k2, cb_id, t_list.size(), worst_rel, test_graph ? " [+CUDA Graph]" : "");

    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_gu_rot));
    CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_mid_rot)); CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_yrot)); CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sh_out));
    CUDA_CHECK(cudaFree(d_sh_gate)); CUDA_CHECK(cudaFree(d_inj)); CUDA_CHECK(cudaFree(d_R));
    CUDA_CHECK(cudaFree(d_sel)); CUDA_CHECK(cudaFree(d_aexp)); CUDA_CHECK(cudaFree(d_aoff));
    CUDA_CHECK(cudaFree(d_aflats)); CUDA_CHECK(cudaFree(d_nact));
}

/* ============================================================================
 * Test 3: Cold-DRAM L2-Flushed A/B Microbench vs MOEI3 (T = 1..64)
 * ============================================================================ */

void bench_vs_moei3(uint32_t k2_gu, uint32_t k2_dn, uint32_t cb_id, int warmup, int iters) {
    const double bpw_gu = 0.5 * k2_gu + 0.008;
    const double bpw_dn = 0.5 * k2_dn + 0.008;
    const double bpw_avg = (2.0 * bpw_gu + bpw_dn) / 3.0;
    std::printf("\n[Bench A/B] MOETRL1 (GU K=%.1f, DN K=%.1f, cb=%u, %.3f bpw, %+.1f%% bytes) vs MOEI3 (3.250 bpw)\n",
                0.5 * k2_gu, 0.5 * k2_dn, cb_id, bpw_avg, 100.0 * (bpw_avg - 3.250) / 3.250);

    constexpr uint32_t kNS = 8u;
    constexpr uint32_t kMaxT = 64u;
    constexpr uint32_t kMaxFlats = kMaxT * kNS;
    constexpr uint32_t kRingSlots = 8u;

    /* Allocate 1 full 256-expert layer for MOETRL1 AND 1 full 256-expert layer for MOEI3 */
    const size_t trl_gu_words = static_cast<size_t>(kNumExperts) * (kI / 16u) * (kH / 16u) * (4u * k2_gu);
    const size_t trl_dn_words = static_cast<size_t>(kNumExperts) * (kH / 16u) * (kI / 16u) * (4u * k2_dn);
    const size_t i3_gu_groups = static_cast<size_t>(kNumExperts) * kI * (kH / 128u);
    const size_t i3_dn_groups = static_cast<size_t>(kNumExperts) * kH * (kI / 128u);

    uint32_t *d_gt, *d_ut, *d_dt;
    __half *d_gsu, *d_gsv, *d_usu, *d_usv, *d_dsu, *d_dsv;
    CUDA_CHECK(cudaMalloc(&d_gt,  trl_gu_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_ut,  trl_gu_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_dt,  trl_dn_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_gsu, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usu, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsv, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_gsv, kNumExperts * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_usv, kNumExperts * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_dsu, kNumExperts * kI * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_gt, 0x5A, trl_gu_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_ut, 0xA5, trl_gu_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_dt, 0x3C, trl_dn_words * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_gsu, 0x3C, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_usu, 0x3C, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_dsv, 0x3C, kNumExperts * (kH / 128u) * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_gsv, 0x3C, kNumExperts * kI * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_usv, 0x3C, kNumExperts * kI * sizeof(__half)));
    CUDA_CHECK(cudaMemset(d_dsu, 0x3C, kNumExperts * kI * sizeof(__half)));

    uint4 *d_i3_gw0, *d_i3_gw1, *d_i3_gw2, *d_i3_uw0, *d_i3_uw1, *d_i3_uw2, *d_i3_dw0, *d_i3_dw1, *d_i3_dw2;
    uint32_t *d_i3_gsz, *d_i3_usz, *d_i3_dsz;
    CUDA_CHECK(cudaMalloc(&d_i3_gw0, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_gw1, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_gw2, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_gsz, i3_gu_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_i3_uw0, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_uw1, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_uw2, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_usz, i3_gu_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_i3_dw0, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_dw1, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_dw2, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_i3_dsz, i3_dn_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_i3_gw0, 0x55, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_gw1, 0xAA, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_gw2, 0x33, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_gsz, 0x3C, i3_gu_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_i3_uw0, 0x55, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_uw1, 0xAA, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_uw2, 0x33, i3_gu_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_usz, 0x3C, i3_gu_groups * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_i3_dw0, 0x55, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_dw1, 0xAA, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_dw2, 0x33, i3_dn_groups * sizeof(uint4)));
    CUDA_CHECK(cudaMemset(d_i3_dsz, 0x3C, i3_dn_groups * sizeof(uint32_t)));

    qwen4::MoeTrellisGuLayerPtrs   trl_gu{d_gt, d_gsu, d_gsv, d_ut, d_usu, d_usv, k2_gu, cb_id, qwen4::MOE_TRELLIS_SIGN_SEED_IN, true};
    qwen4::MoeTrellisDownLayerPtrs trl_dn{d_dt, d_dsu, d_dsv, k2_dn, cb_id, qwen4::MOE_TRELLIS_SIGN_SEED_OUT, true};
    qwen4::MoeInt3GuLayerPtrs      i3_gu{d_i3_gw0, d_i3_gw1, d_i3_gw2, d_i3_gsz, d_i3_uw0, d_i3_uw1, d_i3_uw2, d_i3_usz, true};
    qwen4::MoeInt3DownLayerPtrs    i3_dn{d_i3_dw0, d_i3_dw1, d_i3_dw2, d_i3_dsz, true};

    /* 64 MiB L2 flush buffer */
    constexpr size_t kFlushBytes = 64ull * 1024ull * 1024ull;
    constexpr size_t kFlushU4 = kFlushBytes / sizeof(uint4);
    uint4* d_flush = nullptr;
    uint32_t* d_sink = nullptr;
    CUDA_CHECK(cudaMalloc(&d_flush, kFlushBytes));
    CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flush, 0x11, kFlushBytes));

    /* Activation & routing buffers */
    float *d_x, *d_x_gs, *d_gu_rot, *d_mid, *d_mid_gs, *d_part, *d_yrot, *d_rw, *d_sh_out, *d_sh_gate, *d_inj, *d_R;
    __half *d_x_rot, *d_mid_rot;
    int32_t *d_sel_ring, *d_aexp;
    uint32_t *d_aoff, *d_aflats, *d_nact;

    CUDA_CHECK(cudaMalloc(&d_x,        static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x_rot,    static_cast<size_t>(kMaxT) * kH * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_x_gs,     static_cast<size_t>(kMaxT) * (kH / 128u) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gu_rot,   static_cast<size_t>(kMaxFlats) * 2u * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid,      static_cast<size_t>(kMaxFlats) * kI * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot,  static_cast<size_t>(kMaxFlats) * kI * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_mid_gs,   static_cast<size_t>(kMaxFlats) * (kI / 128u) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_part,     static_cast<size_t>(kMaxFlats) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_yrot,     static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rw,       static_cast<size_t>(kMaxFlats) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_out,   static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sh_gate,  static_cast<size_t>(kMaxT) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_inj,      static_cast<size_t>(kMaxT) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_R,        static_cast<size_t>(kMaxT) * kHc * kH * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sel_ring, static_cast<size_t>(kRingSlots) * kMaxFlats * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aexp,     static_cast<size_t>(kRingSlots) * kNumExperts * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_aoff,     static_cast<size_t>(kRingSlots) * (kNumExperts + 1u) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_aflats,   static_cast<size_t>(kRingSlots) * kMaxFlats * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_nact,     static_cast<size_t>(kRingSlots) * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemset(d_x, 0, static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_rw, 0, static_cast<size_t>(kMaxFlats) * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sh_out, 0, static_cast<size_t>(kMaxT) * kH * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_sh_gate, 0, static_cast<size_t>(kMaxT) * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_inj, 0, static_cast<size_t>(kMaxT) * kHc * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_R, 0, static_cast<size_t>(kMaxT) * kHc * kH * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    struct BenchCase { uint32_t T; uint32_t U; };
    const BenchCase cases[] = {
        {1u, 8u}, {2u, 14u}, {4u, 24u}, {6u, 34u}, {8u, 44u},
        {12u, 62u}, {16u, 78u}, {24u, 108u}, {32u, 132u}, {64u, 196u}
    };

    const double trl_bytes_per_exp =
        2.0 * (static_cast<double>(kI / 16u) * (kH / 16u) * (16.0 * k2_gu) + (kH / 128u + kI) * 2.0) +
        1.0 * (static_cast<double>(kH / 16u) * (kI / 16u) * (16.0 * k2_dn) + (kH / 128u + kI) * 2.0);
    const double i3_bytes_per_exp =
        3.0 * static_cast<double>(kI) * static_cast<double>(kH) * 3.25 / 8.0;

    std::printf("  %3s %3s | %10s %10s %8s | %10s %10s %8s | %8s | %10s\n",
                "T", "U", "MOETRL(us)", "GU/DN(us)", "GB/s", "MOEI3(us)", "GU/DN(us)", "GB/s", "Speedup", "37L Save");
    std::printf("  %s\n", std::string(106, '-').c_str());

    for (const auto& bc : cases) {
        const uint32_t T = bc.T;
        const uint32_t U_target = bc.U;
        uint32_t rng = 0xCAFE1234u + T * 97u;
        for (uint32_t r = 0u; r < kRingSlots; ++r) {
            const uint32_t base_e = (r * 32u) % kNumExperts;
            std::vector<int32_t> h_sel(static_cast<size_t>(T) * kNS);
            for (uint32_t t = 0u; t < T; ++t) {
                std::vector<uint8_t> used(U_target, 0u);
                for (uint32_t s = 0u; s < kNS; ++s) {
                    uint32_t u = (t * kNS + s < U_target) ? (t * kNS + s) : (xorshift32(rng) % U_target);
                    while (used[u]) u = (u + 1u) % U_target;
                    used[u] = 1u;
                    h_sel[static_cast<size_t>(t) * kNS + s] = static_cast<int32_t>((base_e + u) % kNumExperts);
                }
            }
            int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
            CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CHECK(qwen4::launch_moe_trellis_pack_active_experts(
                d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r,
                d_sel, T, kNumExperts, kNS, nullptr), "bench pack failed");
        }
        CUDA_CHECK(cudaDeviceSynchronize());

        uint32_t h_u = 0u;
        CUDA_CHECK(cudaMemcpy(&h_u, d_nact, sizeof(uint32_t), cudaMemcpyDeviceToHost));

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
                CUDA_CHECK(cudaDeviceSynchronize());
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

        /* Full MOETRL1 layer */
        const double trl_tot = time_fn([&](uint32_t r) {
            const int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
            qwen4::launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, kH, trl_gu.sign_seed, nullptr);
            if (T == 1u) {
                qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, trl_gu, kNS, kI, kH, nullptr);
                qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, kNS, kI, nullptr);
                qwen4::launch_moe_trellis_down_t1(d_yrot, d_mid_rot, d_sel, d_rw, trl_dn, kNS, kH, kI, nullptr);
                qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_yrot, nullptr, d_sh_out, d_sh_gate, d_inj, 1u, 1u, kH, kHc, trl_dn.sign_seed, nullptr);
            } else {
                qwen4::launch_moe_trellis_gate_up_batch(
                    d_gu_rot, d_x_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, trl_gu, T, kNumExperts, kNS, kI, kH, nullptr);
                qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, T * kNS, kI, nullptr);
                qwen4::launch_moe_trellis_down_batch(
                    d_part, d_mid_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, trl_dn, T, kNumExperts, kNS, kH, kI, nullptr);
                qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, kNS, kH, kHc, trl_dn.sign_seed, nullptr);
            }
        });
        const double trl_gu_us = time_fn([&](uint32_t r) {
            if (T == 1u) {
                qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel_ring + static_cast<size_t>(r) * kMaxFlats, trl_gu, kNS, kI, kH, nullptr);
            } else {
                qwen4::launch_moe_trellis_gate_up_batch(
                    d_gu_rot, d_x_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, trl_gu, T, kNumExperts, kNS, kI, kH, nullptr);
            }
        });
        const double trl_dn_us = time_fn([&](uint32_t r) {
            if (T == 1u) {
                qwen4::launch_moe_trellis_down_t1(d_yrot, d_mid_rot, d_sel_ring + static_cast<size_t>(r) * kMaxFlats, d_rw, trl_dn, kNS, kH, kI, nullptr);
            } else {
                qwen4::launch_moe_trellis_down_batch(
                    d_part, d_mid_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, trl_dn, T, kNumExperts, kNS, kH, kI, nullptr);
            }
        });

        /* Full MOEI3 layer (identical workload!) */
        const double i3_tot = time_fn([&](uint32_t r) {
            const int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
            qwen4::launch_rht16_sign_f32_to_f16_gsum128(d_x_rot, d_x_gs, d_x, T, kH, qwen4::MOE_INT3_GU_RHT_SEED, nullptr);
            if (T == 1u) {
                qwen4::launch_moe_int3_g128_gate_up_t1(d_mid, d_x_rot, d_x_gs, d_sel, i3_gu, kNS, kI, kH, nullptr);
                qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_rot, d_mid_gs, d_mid, kNS, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr);
                qwen4::launch_moe_int3_g128_down_reduce_hc_t1(d_R, d_mid_rot, d_mid_gs, d_sel, d_rw, d_sh_out, d_sh_gate, d_inj, i3_dn, kNS, kH, kI, kHc, nullptr);
            } else {
                qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_rot, d_x_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, i3_gu, T, kNumExperts, kNS, kI, kH, nullptr);
                qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_rot, d_mid_gs, d_mid, T * kNS, kI, qwen4::MOE_INT3_DN_RHT_SEED, nullptr);
                qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_rot, d_mid_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, i3_dn, T, kNumExperts, kNS, kH, kI, nullptr);
                qwen4::launch_moe_int3_reduce_hc_batch(d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, kNS, kH, kHc, nullptr);
            }
        });
        const double i3_gu_us = time_fn([&](uint32_t r) {
            if (T == 1u) {
                qwen4::launch_moe_int3_g128_gate_up_t1(d_mid, d_x_rot, d_x_gs, d_sel_ring + static_cast<size_t>(r) * kMaxFlats, i3_gu, kNS, kI, kH, nullptr);
            } else {
                qwen4::launch_moe_int3_g128_gate_up_batch(
                    d_mid, d_x_rot, d_x_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, i3_gu, T, kNumExperts, kNS, kI, kH, nullptr);
            }
        });
        const double i3_dn_us = time_fn([&](uint32_t r) {
            if (T == 1u) {
                qwen4::launch_moe_int3_g128_down_reduce_hc_t1(d_R, d_mid_rot, d_mid_gs, d_sel_ring + static_cast<size_t>(r) * kMaxFlats, d_rw, d_sh_out, d_sh_gate, d_inj, i3_dn, kNS, kH, kI, kHc, nullptr);
            } else {
                qwen4::launch_moe_int3_g128_down_batch(
                    d_part, d_mid_rot, d_mid_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, i3_dn, T, kNumExperts, kNS, kH, kI, nullptr);
            }
        });

        const double trl_gbps = (static_cast<double>(h_u) * trl_bytes_per_exp) / (trl_tot * 1e-6) / 1e9;
        const double i3_gbps  = (static_cast<double>(h_u) * i3_bytes_per_exp)  / (i3_tot  * 1e-6) / 1e9;
        const double pct      = 100.0 * (trl_tot - i3_tot) / i3_tot;
        const double save_ms  = (trl_tot - i3_tot) * 37.0 / 1000.0;
        std::printf("  %3u %3u | %8.1f   %4.0f/%4.0f   %6.1f | %8.1f   %4.0f/%4.0f   %6.1f | %+6.1f%% | %+7.2f ms\n",
                    T, h_u, trl_tot, trl_gu_us, trl_dn_us, trl_gbps,
                    i3_tot, i3_gu_us, i3_dn_us, i3_gbps, pct, save_ms);
    }

    /* CUDA-Graphed Multi-Layer Cold-DRAM Replay (matches live Qwen4 CUDA-Graphed decode/verify!) */
    std::printf("\n[Bench GRAPH] CUDA-Graphed Multi-Layer Cold-DRAM A/B (zero host launch gap)\n");
    std::printf("  %3s %3s | %10s %8s | %10s %8s | %8s | %10s\n",
                "T", "U", "MOETRL(us)", "GB/s", "MOEI3(us)", "GB/s", "Speedup", "37L Save");
    std::printf("  %s\n", std::string(78, '-').c_str());
    {
        cudaStream_t gstream;
        CUDA_CHECK(cudaStreamCreate(&gstream));
        for (const auto& bc : cases) {
            const uint32_t T = bc.T;
            const uint32_t U_target = bc.U;
            const uint32_t kGraphLayers = (T <= 4u) ? 8u : 4u;
            uint32_t rng = 0xBEEF1234u + T * 53u;
            for (uint32_t r = 0u; r < kGraphLayers; ++r) {
                const uint32_t base_e = (r * (kNumExperts / kGraphLayers)) % kNumExperts;
                std::vector<int32_t> h_sel(static_cast<size_t>(T) * kNS);
                for (uint32_t t = 0u; t < T; ++t) {
                    std::vector<uint8_t> used(U_target, 0u);
                    for (uint32_t s = 0u; s < kNS; ++s) {
                        uint32_t u = (t * kNS + s < U_target) ? (t * kNS + s) : (xorshift32(rng) % U_target);
                        while (used[u]) u = (u + 1u) % U_target;
                        used[u] = 1u;
                        h_sel[static_cast<size_t>(t) * kNS + s] = static_cast<int32_t>((base_e + u) % kNumExperts);
                    }
                }
                int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
                CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
                CHECK(qwen4::launch_moe_trellis_pack_active_experts(
                    d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                    d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r,
                    d_sel, T, kNumExperts, kNS, gstream), "graph pack failed");
            }
            CUDA_CHECK(cudaStreamSynchronize(gstream));
            uint32_t h_u = 0u;
            CUDA_CHECK(cudaMemcpy(&h_u, d_nact, sizeof(uint32_t), cudaMemcpyDeviceToHost));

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

            const double trl_g = time_graph([&](uint32_t r) {
                const int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
                qwen4::launch_had128_sign_f32_to_f16(d_x_rot, d_x, T, kH, trl_gu.sign_seed, gstream);
                if (T == 1u) {
                    qwen4::launch_moe_trellis_gate_up_t1(d_gu_rot, d_x_rot, d_sel, trl_gu, kNS, kI, kH, gstream);
                    qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, kNS, kI, gstream);
                    qwen4::launch_moe_trellis_down_t1(d_yrot, d_mid_rot, d_sel, d_rw, trl_dn, kNS, kH, kI, gstream);
                    qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_yrot, nullptr, d_sh_out, d_sh_gate, d_inj, 1u, 1u, kH, kHc, trl_dn.sign_seed, gstream);
                } else {
                    qwen4::launch_moe_trellis_gate_up_batch(
                        d_gu_rot, d_x_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                        d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, trl_gu, T, kNumExperts, kNS, kI, kH, gstream);
                    qwen4::launch_moe_trellis_swiglu_had128(nullptr, d_mid_rot, d_gu_rot, d_sel, d_gsv, d_usv, d_dsu, T * kNS, kI, gstream);
                    qwen4::launch_moe_trellis_down_batch(
                        d_part, d_mid_rot, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                        d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, trl_dn, T, kNumExperts, kNS, kH, kI, gstream);
                    qwen4::launch_moe_trellis_reduce_had128_hc(d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, kNS, kH, kHc, trl_dn.sign_seed, gstream);
                }
            });
            const double i3_g = time_graph([&](uint32_t r) {
                const int32_t* d_sel = d_sel_ring + static_cast<size_t>(r) * kMaxFlats;
                qwen4::launch_rht16_sign_f32_to_f16_gsum128(d_x_rot, d_x_gs, d_x, T, kH, qwen4::MOE_INT3_GU_RHT_SEED, gstream);
                if (T == 1u) {
                    qwen4::launch_moe_int3_g128_gate_up_t1(d_mid, d_x_rot, d_x_gs, d_sel, i3_gu, kNS, kI, kH, gstream);
                    qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_rot, d_mid_gs, d_mid, kNS, kI, qwen4::MOE_INT3_DN_RHT_SEED, gstream);
                    qwen4::launch_moe_int3_g128_down_reduce_hc_t1(d_R, d_mid_rot, d_mid_gs, d_sel, d_rw, d_sh_out, d_sh_gate, d_inj, i3_dn, kNS, kH, kI, kHc, gstream);
                } else {
                    qwen4::launch_moe_int3_g128_gate_up_batch(
                        d_mid, d_x_rot, d_x_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                        d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, i3_gu, T, kNumExperts, kNS, kI, kH, gstream);
                    qwen4::launch_rht16_sign_f32_to_f16_gsum128_rows(d_mid_rot, d_mid_gs, d_mid, T * kNS, kI, qwen4::MOE_INT3_DN_RHT_SEED, gstream);
                    qwen4::launch_moe_int3_g128_down_batch(
                        d_part, d_mid_rot, d_mid_gs, d_aexp + r * kNumExperts, d_aoff + r * (kNumExperts + 1u),
                        d_aflats + static_cast<size_t>(r) * kMaxFlats, d_nact + r, d_rw, i3_dn, T, kNumExperts, kNS, kH, kI, gstream);
                    qwen4::launch_moe_int3_reduce_hc_batch(d_R, d_part, nullptr, d_sh_out, d_sh_gate, d_inj, T, kNS, kH, kHc, gstream);
                }
            });
            const double trl_gbps = (static_cast<double>(h_u) * trl_bytes_per_exp) / (trl_g * 1e-6) / 1e9;
            const double i3_gbps  = (static_cast<double>(h_u) * i3_bytes_per_exp)  / (i3_g  * 1e-6) / 1e9;
            const double pct      = 100.0 * (trl_g - i3_g) / i3_g;
            const double save_ms  = (trl_g - i3_g) * 37.0 / 1000.0;
            std::printf("  %3u %3u | %8.1f   %6.1f | %8.1f   %6.1f | %+6.1f%% | %+7.2f ms\n",
                        T, h_u, trl_g, trl_gbps, i3_g, i3_gbps, pct, save_ms);
        }
        CUDA_CHECK(cudaStreamDestroy(gstream));
    }

    CUDA_CHECK(cudaEventDestroy(ev0)); CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_gt)); CUDA_CHECK(cudaFree(d_ut)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_gsu)); CUDA_CHECK(cudaFree(d_usu)); CUDA_CHECK(cudaFree(d_dsv));
    CUDA_CHECK(cudaFree(d_gsv)); CUDA_CHECK(cudaFree(d_usv)); CUDA_CHECK(cudaFree(d_dsu));
    CUDA_CHECK(cudaFree(d_i3_gw0)); CUDA_CHECK(cudaFree(d_i3_gw1)); CUDA_CHECK(cudaFree(d_i3_gw2)); CUDA_CHECK(cudaFree(d_i3_gsz));
    CUDA_CHECK(cudaFree(d_i3_uw0)); CUDA_CHECK(cudaFree(d_i3_uw1)); CUDA_CHECK(cudaFree(d_i3_uw2)); CUDA_CHECK(cudaFree(d_i3_usz));
    CUDA_CHECK(cudaFree(d_i3_dw0)); CUDA_CHECK(cudaFree(d_i3_dw1)); CUDA_CHECK(cudaFree(d_i3_dw2)); CUDA_CHECK(cudaFree(d_i3_dsz));
    CUDA_CHECK(cudaFree(d_flush)); CUDA_CHECK(cudaFree(d_sink));
    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_x_rot)); CUDA_CHECK(cudaFree(d_x_gs));
    CUDA_CHECK(cudaFree(d_gu_rot)); CUDA_CHECK(cudaFree(d_mid)); CUDA_CHECK(cudaFree(d_mid_rot));
    CUDA_CHECK(cudaFree(d_mid_gs)); CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_yrot));
    CUDA_CHECK(cudaFree(d_rw)); CUDA_CHECK(cudaFree(d_sh_out)); CUDA_CHECK(cudaFree(d_sh_gate));
    CUDA_CHECK(cudaFree(d_inj)); CUDA_CHECK(cudaFree(d_R));
    CUDA_CHECK(cudaFree(d_sel_ring)); CUDA_CHECK(cudaFree(d_aexp)); CUDA_CHECK(cudaFree(d_aoff));
    CUDA_CHECK(cudaFree(d_aflats)); CUDA_CHECK(cudaFree(d_nact));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool run_bench      = true;
    uint32_t k2_gu      = 5u;
    uint32_t k2_dn      = 5u;
    uint32_t cb_id      = qwen4::MOE_TRELLIS_CB_PMCGX_F16;
    int warmup          = 6;
    int iters           = 25;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) { sanitizer_mode = true; run_bench = false; }
        else if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
        else if (std::strcmp(argv[i], "--k2-gu") == 0 && i + 1 < argc) k2_gu = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--k2-dn") == 0 && i + 1 < argc) k2_dn = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--cb") == 0 && i + 1 < argc) cb_id = static_cast<uint32_t>(std::atoi(argv[++i]));
        else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--warmup") == 0 && i + 1 < argc) warmup = std::atoi(argv[++i]);
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("=== Track 36A MOETRL1 (16x16 Trellis MoE) Test Suite (%s, SM %d.%d, %d SMs) ===\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_header_contract();

    if (sanitizer_mode) {
        std::printf("[Test 2 --sanitizer] Compact (< 1 GiB) full-codepath parity across k2={4,5,6}, T={1,2,4,16}...\n");
        const std::vector<uint32_t> san_t = {1u, 2u, 4u, 16u};
        test_trellis_parity_case(4u, qwen4::MOE_TRELLIS_CB_PMCGX_F16, san_t, false);
        test_trellis_parity_case(5u, qwen4::MOE_TRELLIS_CB_PMCGX_E4M3, san_t, false);
        test_trellis_parity_case(6u, qwen4::MOE_TRELLIS_CB_PMUL1X_F16, san_t, false);
        std::printf("=== SANITIZER SUITE PASSED ===\n");
        return 0;
    }

    std::printf("[Test 2] Full FP32 parity across ALL T in {1,2,4,6,8,12,16,24,32,64} + CUDA Graph...\n");
    const std::vector<uint32_t> all_t = {1u, 2u, 4u, 6u, 8u, 12u, 16u, 24u, 32u, 64u};
    test_trellis_parity_case(5u, qwen4::MOE_TRELLIS_CB_PMCGX_F16, all_t, true);
    const std::vector<uint32_t> spot_t = {1u, 2u, 8u, 24u};
    test_trellis_parity_case(4u, qwen4::MOE_TRELLIS_CB_PMCGX_E4M3, spot_t, false);
    test_trellis_parity_case(6u, qwen4::MOE_TRELLIS_CB_PMUL1X_E4M3, spot_t, false);
    test_trellis_parity_case(5u, qwen4::MOE_TRELLIS_CB_PMUL1X_F16, spot_t, false);

    if (run_bench) {
        bench_vs_moei3(k2_gu, k2_dn, cb_id, warmup, iters);
    }

    std::printf("=== ALL TESTS PASSED ===\n");
    return 0;
}
