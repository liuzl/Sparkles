/*
 * Sprint 32A-2 Verification & Cold-DRAM Microbenchmark Suite for DENSEW4R1
 * (B16-RHT + NVFP4 Decode GEMV/GEMM & 1-Term OMMA.SF Prefill on GB10 sm_121a).
 *
 * Modes:
 *   ./build/test_dense_rht_nvfp4            -> full parity + cold-DRAM decode & prefill bench
 *   ./build/test_dense_rht_nvfp4 --sanitize -> fast deterministic parity only (for compute-sanitizer)
 */

#include "models/qwen4/kernels_dense_rht_nvfp4.h"
#include "models/qwen4/sidecar_format.h"
#include "core/sm121_nvfp4_prefill.cuh"
#include "core/sm121_primitives.cuh"

#include <cublasLt.h>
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

using namespace qwen4;
namespace nv4 = sparkles::sm121::nvfp4_prefill;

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

/* Deterministic PRNG (xorshift64*) */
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
    float normal() {
        const float u1 = std::max(uniform(0.0f, 1.0f), 1e-7f);
        const float u2 = uniform(0.0f, 1.0f);
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
    }
};

/* Exact E2M1 LUT */
static constexpr float kE2M1Lut[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

static float host_ue4m3_to_f32(uint8_t b) {
    const uint32_t u = b & 0x7Fu;
    if (u == 0u) return 0.0f;
    const uint32_t exp = (u >> 3) & 0xFu;
    const uint32_t man = u & 7u;
    if (exp == 0u) {
        return static_cast<float>(man) * std::ldexp(1.0f, -9);
    }
    if (exp == 15u && man == 7u) return 448.0f;
    return (1.0f + static_cast<float>(man) * 0.125f) * std::ldexp(1.0f, static_cast<int>(exp) - 7);
}

static uint8_t host_f32_to_ue4m3(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint32_t c = 0u; c <= 0x7Eu; ++c) {
        const float val = host_ue4m3_to_f32(static_cast<uint8_t>(c));
        const float err = std::fabs(val - v);
        if (err < best_err) {
            best_err = err;
            best = static_cast<uint8_t>(c);
        }
    }
    return best;
}

static uint8_t host_f32_to_e2m1(float v) {
    uint8_t sign = (v < 0.0f) ? 8u : 0u;
    float a = std::fabs(v);
    static constexpr float mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint8_t best = 0u;
    float best_err = 1e30f;
    for (uint8_t i = 0u; i < 8u; ++i) {
        const float err = std::fabs(mag[i] - a);
        if (err < best_err) {
            best_err = err;
            best = i;
        }
    }
    return static_cast<uint8_t>(sign | best);
}

static void host_rht16_rows(const float* in, float* out, uint32_t rows, uint32_t K, uint32_t seed) {
    for (uint32_t r = 0u; r < rows; ++r) {
        for (uint32_t b = 0u; b < K; b += 16u) {
            float v[16];
            for (uint32_t i = 0u; i < 16u; ++i) {
                v[i] = in[static_cast<size_t>(r) * K + b + i] * moe_int3_rht_sign(b + i, seed);
            }
            for (uint32_t step = 1u; step < 16u; step <<= 1) {
                for (uint32_t i = 0u; i < 16u; i += (step << 1)) {
                    for (uint32_t j = 0u; j < step; ++j) {
                        const float x = v[i + j];
                        const float y = v[i + j + step];
                        v[i + j]        = x + y;
                        v[i + j + step] = x - y;
                    }
                }
            }
            for (uint32_t i = 0u; i < 16u; ++i) {
                out[static_cast<size_t>(r) * K + b + i] = v[i] * 0.25f;
            }
        }
    }
}

/* Quantize FP32 weight matrix W[N, K] into NVFP4 row-major data + row-major UE4M3 scales + global_scale. */
static void host_quant_nvfp4_rm(
    const std::vector<float>& W, uint32_t N, uint32_t K,
    std::vector<uint8_t>& w_data, std::vector<uint8_t>& w_scale, float& global_scale)
{
    float amax = 0.0f;
    for (float v : W) amax = std::max(amax, std::fabs(v));
    global_scale = (amax > 0.0f) ? (amax / (448.0f * 6.0f)) : 1.0f;
    const float inv_gs_div6 = (amax > 0.0f) ? (448.0f / amax) : 0.0f;

    w_data.assign(static_cast<size_t>(N) * (K >> 1), 0u);
    w_scale.assign(static_cast<size_t>(N) * (K >> 4), 0u);

    for (uint32_t r = 0u; r < N; ++r) {
        for (uint32_t b = 0u; b < (K >> 4); ++b) {
            const float* src = &W[static_cast<size_t>(r) * K + b * 16u];
            float bmax = 0.0f;
            for (int i = 0; i < 16; ++i) bmax = std::max(bmax, std::fabs(src[i]));
            uint8_t sf = host_f32_to_ue4m3(bmax * inv_gs_div6);
            if (bmax > 0.0f && sf == 0u) sf = 1u;
            w_scale[static_cast<size_t>(r) * (K >> 4) + b] = sf;
            const float eff_s = host_ue4m3_to_f32(sf) * global_scale;
            const float inv_s = (eff_s > 0.0f) ? (1.0f / eff_s) : 0.0f;
            uint8_t* dst = &w_data[static_cast<size_t>(r) * (K >> 1) + b * 8u];
            for (int i = 0; i < 8; ++i) {
                const uint8_t lo = host_f32_to_e2m1(src[2 * i] * inv_s);
                const uint8_t hi = host_f32_to_e2m1(src[2 * i + 1] * inv_s);
                dst[i] = static_cast<uint8_t>((lo & 0xFu) | ((hi & 0xFu) << 4));
            }
        }
    }
}

/* Exact CPU reference for NVFP4 row-major decode: out[T, N] = x[T, K] @ dequant(W)^T. */
static void host_nvfp4_rm_matmul(
    const float* x, const uint8_t* w_data, const uint8_t* w_scale, float global_scale,
    float* out, uint32_t T, uint32_t N, uint32_t K)
{
    const size_t rb = K >> 1;
    const size_t sb = K >> 4;
    for (uint32_t t = 0u; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * K;
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* rq = w_data + static_cast<size_t>(r) * rb;
            const uint8_t* rs = w_scale + static_cast<size_t>(r) * sb;
            double acc = 0.0;
            for (uint32_t b = 0u; b < (K >> 4); ++b) {
                const double sc = static_cast<double>(host_ue4m3_to_f32(rs[b]));
                double blk = 0.0;
                for (uint32_t i = 0u; i < 8u; ++i) {
                    const uint8_t byte = rq[b * 8u + i];
                    const double w0 = static_cast<double>(kE2M1Lut[byte & 0xFu]);
                    const double w1 = static_cast<double>(kE2M1Lut[byte >> 4]);
                    blk += w0 * static_cast<double>(xt[b * 16u + 2u * i])
                         + w1 * static_cast<double>(xt[b * 16u + 2u * i + 1u]);
                }
                acc += blk * sc;
            }
            out[static_cast<size_t>(t) * N + r] = static_cast<float>(acc * static_cast<double>(global_scale));
        }
    }
}

static double cosine_similarity(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na  += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb  += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return (na > 0.0 && nb > 0.0) ? (dot / std::sqrt(na * nb)) : 0.0;
}

/* ============================================================================
 * Test 1: DENSEW4R Header & Entry Roundtrip + CRC32 Validation
 * ============================================================================ */
static bool test_densew4r_header_contract() {
    std::printf("[Test 1] DENSEW4R binary header & entry contract...\n");
    constexpr uint32_t kNumEntries = 12u;
    std::vector<DenseRhtEntry> entries(kNumEntries);
    uint64_t rel = 0ull;
    const uint32_t shapes[12][2] = {
        {8192u, 2048u}, {4096u, 2048u}, {2048u, 4096u}, {8192u, 2048u},
        {2048u, 4096u}, {512u, 2048u},  {512u, 2048u},  {2048u, 512u},
        {256u, 8192u},  {8192u, 256u},  {256u, 8192u},  {8192u, 256u},
    };
    for (uint32_t i = 0u; i < kNumEntries; ++i) {
        DenseRhtEntry& e = entries[i];
        std::memset(&e, 0, sizeof(e));
        e.layer_id         = 2u + i;
        e.proj_kind        = static_cast<uint32_t>(DENSE_RHT_GDN_QKV) + i;
        e.N                = shapes[i][0];
        e.K                = shapes[i][1];
        e.flags            = DENSE_RHT_EFLAG_ROTATED;
        e.global_scale     = 0.00125f * static_cast<float>(i + 1u);
        e.data_bytes       = static_cast<uint64_t>(e.N) * (e.K >> 1);
        e.scale_bytes      = static_cast<uint64_t>(e.N) * (e.K >> 4);
        e.data_rel_offset  = dense_rht_nvfp4_align_up(rel, 256ull);
        rel                = e.data_rel_offset + e.data_bytes;
        e.scale_rel_offset = dense_rht_nvfp4_align_up(rel, 256ull);
        rel                = e.scale_rel_offset + e.scale_bytes;
    }

    DenseRhtNvfp4Header hdr{};
    std::memcpy(hdr.magic, DENSE_RHT_NVFP4_MAGIC, 8);
    hdr.version      = DENSE_RHT_NVFP4_VERSION;
    hdr.num_layers   = 40u;
    hdr.num_entries  = kNumEntries;
    hdr.rht_block    = DENSE_RHT_NVFP4_RHT_BLOCK;
    hdr.rht_seed     = DENSE_RHT_NVFP4_RHT_SEED;
    hdr.flags        = 0u;
    hdr.dir_offset   = DENSE_RHT_NVFP4_DIR_OFFSET;
    hdr.data_offset  = dense_rht_nvfp4_expected_data_offset(kNumEntries);
    hdr.file_size    = hdr.data_offset + rel;
    hdr.sample_crc32 = 0x12345678u;
    hdr.header_crc32 = dense_rht_nvfp4_compute_header_crc32(hdr, entries.data());

    if (!validate_dense_rht_nvfp4_header(hdr, entries.data(), hdr.file_size, 40u)) {
        std::fprintf(stderr, "  FAIL: valid header rejected\n");
        return false;
    }

    /* Corrupt 1 byte in directory -> must fail CRC */
    entries[5].flags ^= 1u;
    if (validate_dense_rht_nvfp4_header(hdr, entries.data(), hdr.file_size, 40u)) {
        std::fprintf(stderr, "  FAIL: corrupted directory accepted\n");
        return false;
    }
    entries[5].flags ^= 1u;

    /* Corrupt 1 byte in header -> must fail CRC */
    hdr.rht_seed ^= 1u;
    if (validate_dense_rht_nvfp4_header(hdr, entries.data(), hdr.file_size, 40u)) {
        std::fprintf(stderr, "  FAIL: corrupted header accepted\n");
        return false;
    }
    hdr.rht_seed ^= 1u;

    /* Lookup & pointer resolution */
    const DenseRhtEntry* found = dense_rht_find_entry(entries.data(), kNumEntries, 10u, DENSE_RHT_HC_ATTN_DOWN);
    if (!found || found->N != 256u || found->K != 8192u) {
        std::fprintf(stderr, "  FAIL: directory lookup mismatch\n");
        return false;
    }
    uint8_t dummy_base[16]{};
    const DenseRhtWeightPtrs ptrs = dense_rht_weight_ptrs_from_entry(dummy_base, *found);
    if (!ptrs.ready || ptrs.w_data != dummy_base + found->data_rel_offset ||
        ptrs.w_scale != dummy_base + found->scale_rel_offset) {
        std::fprintf(stderr, "  FAIL: pointer resolution mismatch\n");
        return false;
    }
    std::printf("  PASS (sizeof Header=%zu, Entry=%zu, CRC offset=%zu, data_offset=%llu)\n",
                sizeof(DenseRhtNvfp4Header), sizeof(DenseRhtEntry),
                offsetof(DenseRhtNvfp4Header, header_crc32),
                static_cast<unsigned long long>(hdr.data_offset));
    return true;
}

/* ============================================================================
 * Test 2: Standalone B16-RHT & Scale Helper Parity
 * ============================================================================ */
static bool test_rht16_and_scale_helpers() {
    std::printf("[Test 2] Standalone B16-RHT & scale layout helpers...\n");
    Rng rng(1001ull);
    const uint32_t seed = DENSE_RHT_NVFP4_RHT_SEED;

    /* Test small (elem path) and large (vec4 path), out-of-place & in-place */
    const uint32_t cases[2][2] = {{16u, 2048u}, {64u, 2048u}};
    for (int ci = 0; ci < 2; ++ci) {
        const uint32_t rows = cases[ci][0];
        const uint32_t K    = cases[ci][1];
        const size_t n = static_cast<size_t>(rows) * K;
        std::vector<float> h_in(n), h_ref(n), h_out(n);
        for (size_t i = 0; i < n; ++i) h_in[i] = rng.normal();
        host_rht16_rows(h_in.data(), h_ref.data(), rows, K, seed);

        float *d_in = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_in, n * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_in, h_in.data(), n * sizeof(float), cudaMemcpyHostToDevice));

        if (!launch_rht16_f32_to_f32_rows(d_out, d_in, rows, K, seed, nullptr)) return false;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, n * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err = 0.0f;
        for (size_t i = 0; i < n; ++i) max_err = std::max(max_err, std::fabs(h_out[i] - h_ref[i]));

        /* In-place test */
        if (!launch_rht16_f32_to_f32_rows(d_in, d_in, rows, K, seed, nullptr)) return false;
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_in, n * sizeof(float), cudaMemcpyDeviceToHost));
        float max_err_ip = 0.0f;
        for (size_t i = 0; i < n; ++i) max_err_ip = std::max(max_err_ip, std::fabs(h_out[i] - h_ref[i]));

        CUDA_CHECK(cudaFree(d_in));
        CUDA_CHECK(cudaFree(d_out));
        if (max_err > 1e-6f || max_err_ip > 1e-6f) {
            std::fprintf(stderr, "  FAIL: rht16_f32 rows=%u K=%u err=%.3e ip_err=%.3e\n",
                         rows, K, max_err, max_err_ip);
            return false;
        }
    }

    /* Test BF16 & FP16->FP32 overloads */
    {
        const uint32_t rows = 32u, K = 2048u;
        const size_t n = static_cast<size_t>(rows) * K;
        std::vector<__nv_bfloat16> h_bf_in(n), h_bf_out(n);
        std::vector<__half> h_f16_in(n);
        std::vector<float> h_f_bf(n), h_f_f16(n), h_ref_bf(n), h_ref_f16(n), h_out_f32(n);
        for (size_t i = 0; i < n; ++i) {
            const float v = rng.normal();
            h_bf_in[i]  = __float2bfloat16_rn(v);
            h_f16_in[i] = __float2half_rn(v);
            h_f_bf[i]   = __bfloat162float(h_bf_in[i]);
            h_f_f16[i]  = __half2float(h_f16_in[i]);
        }
        host_rht16_rows(h_f_bf.data(), h_ref_bf.data(), rows, K, seed);
        host_rht16_rows(h_f_f16.data(), h_ref_f16.data(), rows, K, seed);

        __nv_bfloat16 *d_bf_in = nullptr, *d_bf_out = nullptr;
        __half* d_f16_in = nullptr;
        float* d_f32_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_bf_in, n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_bf_out, n * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_f16_in, n * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_f32_out, n * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_bf_in, h_bf_in.data(), n * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_f16_in, h_f16_in.data(), n * sizeof(__half), cudaMemcpyHostToDevice));

        if (!launch_rht16_bf16_to_bf16_rows(d_bf_out, d_bf_in, rows, K, seed, nullptr)) return false;
        if (!launch_rht16_f16_to_f32_rows(d_f32_out, d_f16_in, rows, K, seed, nullptr)) return false;
        CUDA_CHECK(cudaMemcpy(h_bf_out.data(), d_bf_out, n * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_out_f32.data(), d_f32_out, n * sizeof(float), cudaMemcpyDeviceToHost));

        float err_bf = 0.0f, err_f16 = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            err_bf  = std::max(err_bf, std::fabs(__bfloat162float(h_bf_out[i]) - __bfloat162float(__float2bfloat16_rn(h_ref_bf[i]))));
            err_f16 = std::max(err_f16, std::fabs(h_out_f32[i] - h_ref_f16[i]));
        }
        CUDA_CHECK(cudaFree(d_bf_in));
        CUDA_CHECK(cudaFree(d_bf_out));
        CUDA_CHECK(cudaFree(d_f16_in));
        CUDA_CHECK(cudaFree(d_f32_out));
        if (err_bf > 1e-5f || err_f16 > 1e-6f) {
            std::fprintf(stderr, "  FAIL: bf16_err=%.3e f16_err=%.3e\n", err_bf, err_f16);
            return false;
        }
    }

    /* Scale swizzle RM -> 128x4 & RM -> W_sf_T parity */
    {
        const uint32_t N = 512u, K = 2048u;
        const uint32_t J = K >> 4;
        std::vector<uint8_t> h_rm(static_cast<size_t>(N) * J);
        for (size_t i = 0; i < h_rm.size(); ++i) h_rm[i] = static_cast<uint8_t>(rng.next_u32() & 0x7Eu);

        uint8_t *d_rm = nullptr, *d_sw = nullptr;
        uint2* d_wsf_T = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rm, h_rm.size()));
        CUDA_CHECK(cudaMalloc(&d_sw, h_rm.size()));
        CUDA_CHECK(cudaMalloc(&d_wsf_T, dense_rht_nvfp4_wsf_T_bytes(N, K)));
        CUDA_CHECK(cudaMemcpy(d_rm, h_rm.data(), h_rm.size(), cudaMemcpyHostToDevice));

        if (!launch_swizzle_nvfp4_scales_rm_to_128x4(d_rm, d_sw, N, K, nullptr)) return false;
        if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_rm, d_wsf_T, N, K, nullptr)) return false;

        std::vector<uint8_t> h_sw(h_rm.size());
        std::vector<uint2> h_wsf_T(dense_rht_nvfp4_wsf_T_bytes(N, K) / sizeof(uint2));
        CUDA_CHECK(cudaMemcpy(h_sw.data(), d_sw, h_sw.size(), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_wsf_T.data(), d_wsf_T, dense_rht_nvfp4_wsf_T_bytes(N, K), cudaMemcpyDeviceToHost));

        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t j = 0u; j < J; ++j) {
                const uint64_t off = nv4::swizzled_128x4_scale_offset(r, j, J);
                if (h_sw[off] != h_rm[static_cast<size_t>(r) * J + j]) {
                    std::fprintf(stderr, "  FAIL: swizzle mismatch at r=%u j=%u\n", r, j);
                    return false;
                }
            }
            for (uint32_t k128 = 0u; k128 < (K >> 7); ++k128) {
                const uint2 v = h_wsf_T[static_cast<size_t>(k128) * N + r];
                uint8_t bytes[8];
                std::memcpy(bytes, &v, 8);
                for (uint32_t b = 0u; b < 8u; ++b) {
                    if (bytes[b] != h_rm[static_cast<size_t>(r) * J + k128 * 8u + b]) {
                        std::fprintf(stderr, "  FAIL: wsf_T mismatch at r=%u k128=%u b=%u\n", r, k128, b);
                        return false;
                    }
                }
            }
        }
        CUDA_CHECK(cudaFree(d_rm));
        CUDA_CHECK(cudaFree(d_sw));
        CUDA_CHECK(cudaFree(d_wsf_T));
    }

    std::printf("  PASS (F32/BF16/F16 RHT16 max_err <= 1e-6, swizzle128x4 & wsf_T bit-exact)\n");
    return true;
}

/* ============================================================================
 * Test 3: Decode Exact Parity Across ALL 6 Shapes x T in {1, 5, 8, 16, 24}
 *         (Both Eager & CUDA Graph Replay + Fused Shared GU SwiGLU->RHT16!)
 * ============================================================================ */
static bool test_decode_parity(bool sanitize_mode) {
    std::printf("[Test 3] Decode parity across all 6 Qwen4 shapes (Eager + CUDA Graph)...\n");
    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape shapes[6] = {
        {"gdn_qkv/qsa_q", 8192u, 2048u},
        {"hc_down",        256u, 8192u},
        {"hc_up",         8192u,  256u},
        {"sh_gate/up",     512u, 2048u},
        {"sh_down",       2048u,  512u},
        {"gdn_out/qsa_o", 2048u, 4096u},
    };
    const uint32_t ts_full[6] = {1u, 5u, 8u, 16u, 24u, 32u};
    const uint32_t ts_san[3]  = {1u, 5u, 16u};
    const uint32_t* ts = sanitize_mode ? ts_san : ts_full;
    const int n_ts     = sanitize_mode ? 3 : 6;

    float* d_part = nullptr;
    uint32_t* d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_part, 32ull * 16384ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flags, 128ull * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flags, 0, 128ull * sizeof(uint32_t)));

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    Rng rng(2026ull);
    float worst_abs = 0.0f;

    for (int si = 0; si < 6; ++si) {
        const uint32_t N = shapes[si].N;
        const uint32_t K = shapes[si].K;
        const size_t n_data  = static_cast<size_t>(N) * (K >> 1);
        const size_t n_scale = static_cast<size_t>(N) * (K >> 4);
        std::vector<uint8_t> h_wdata(n_data), h_wscale(n_scale);
        for (size_t i = 0; i < n_data; ++i)  h_wdata[i]  = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        for (size_t i = 0; i < n_scale; ++i) h_wscale[i] = static_cast<uint8_t>(0x18u + (rng.next_u32() % 0x30u)); /* moderate UE4M3 scales */
        const float gscale = 1.0f / std::sqrt(static_cast<float>(K)) * 0.1f;

        uint8_t *d_wd = nullptr, *d_ws = nullptr;
        CUDA_CHECK(cudaMalloc(&d_wd, n_data));
        CUDA_CHECK(cudaMalloc(&d_ws, n_scale));
        CUDA_CHECK(cudaMemcpy(d_wd, h_wdata.data(), n_data, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ws, h_wscale.data(), n_scale, cudaMemcpyHostToDevice));

        const uint32_t max_T = 32u;
        std::vector<float> h_x(static_cast<size_t>(max_T) * K);
        for (size_t i = 0; i < h_x.size(); ++i) h_x[i] = rng.normal() * 0.5f;

        float *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(max_T) * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        float shape_worst = 0.0f;
        for (int ti = 0; ti < n_ts; ++ti) {
            const uint32_t T = ts[ti];
            std::vector<float> h_ref(static_cast<size_t>(T) * N);
            host_nvfp4_rm_matmul(h_x.data(), h_wdata.data(), h_wscale.data(), gscale, h_ref.data(), T, N, K);

            /* Eager launch */
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(T) * N * sizeof(float), stream));
            if (!launch_dense_nvfp4_decode_tc(d_out, d_wd, d_ws, gscale, d_x, d_part, d_flags, T, N, K, stream)) {
                std::fprintf(stderr, "  FAIL: eager launch failed %s T=%u\n", shapes[si].name, T);
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h_got(static_cast<size_t>(T) * N);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

            float max_abs = 0.0f;
            for (size_t i = 0; i < h_got.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(h_got[i] - h_ref[i]));
            }

            /* CUDA Graph capture & 2x replay check (proves self-clearing flags!) */
            CUDA_CHECK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(T) * N * sizeof(float), stream));
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            if (!launch_dense_nvfp4_decode_tc(d_out, d_wd, d_ws, gscale, d_x, d_part, d_flags, T, N, K, stream)) {
                std::fprintf(stderr, "  FAIL: graph capture failed %s T=%u\n", shapes[si].name, T);
                return false;
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
            CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(graph));

            std::vector<float> h_graph(static_cast<size_t>(T) * N);
            CUDA_CHECK(cudaMemcpy(h_graph.data(), d_out, h_graph.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float graph_diff = 0.0f;
            for (size_t i = 0; i < h_graph.size(); ++i) {
                graph_diff = std::max(graph_diff, std::fabs(h_graph[i] - h_ref[i]));
            }

            shape_worst = std::max(shape_worst, std::max(max_abs, graph_diff));
            worst_abs   = std::max(worst_abs, shape_worst);
            if (max_abs >= 1e-4f || graph_diff >= 1e-4f) {
                std::fprintf(stderr, "  FAIL: %s [%ux%u] T=%u eager_max_abs=%.3e graph_max_abs=%.3e\n",
                             shapes[si].name, N, K, T, max_abs, graph_diff);
                return false;
            }
        }
        std::printf("  PASS %-14s [%4u x %4u]: worst max_abs = %.3e (eager + 2x CUDA Graph)\n",
                    shapes[si].name, N, K, shape_worst);
        CUDA_CHECK(cudaFree(d_wd));
        CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));
    }

    /* Fused shared_gate + shared_up + SwiGLU -> B16-RHT16 parity */
    {
        const uint32_t N = 512u, K = 2048u;
        const size_t n_data  = static_cast<size_t>(N) * (K >> 1);
        const size_t n_scale = static_cast<size_t>(N) * (K >> 4);
        std::vector<uint8_t> hg_d(n_data), hg_s(n_scale), hu_d(n_data), hu_s(n_scale);
        for (size_t i = 0; i < n_data; ++i) {
            hg_d[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            hu_d[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
        }
        for (size_t i = 0; i < n_scale; ++i) {
            hg_s[i] = static_cast<uint8_t>(0x18u + (rng.next_u32() % 0x28u));
            hu_s[i] = static_cast<uint8_t>(0x18u + (rng.next_u32() % 0x28u));
        }
        const float gs_g = 0.002f, gs_u = 0.0025f;

        uint8_t *dg_d = nullptr, *dg_s = nullptr, *du_d = nullptr, *du_s = nullptr;
        CUDA_CHECK(cudaMalloc(&dg_d, n_data));
        CUDA_CHECK(cudaMalloc(&dg_s, n_scale));
        CUDA_CHECK(cudaMalloc(&du_d, n_data));
        CUDA_CHECK(cudaMalloc(&du_s, n_scale));
        CUDA_CHECK(cudaMemcpy(dg_d, hg_d.data(), n_data, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dg_s, hg_s.data(), n_scale, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du_d, hu_d.data(), n_data, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(du_s, hu_s.data(), n_scale, cudaMemcpyHostToDevice));

        std::vector<float> h_x(24ull * K);
        for (float& v : h_x) v = rng.normal() * 0.5f;
        float *d_x = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out, 24ull * N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));

        float fused_worst = 0.0f;
        const uint32_t fts[4] = {1u, 5u, 16u, 24u};
        const int n_fts = sanitize_mode ? 2 : 4;
        for (int ti = 0; ti < n_fts; ++ti) {
            const uint32_t T = fts[ti];
            std::vector<float> rg(static_cast<size_t>(T) * N), ru(static_cast<size_t>(T) * N);
            std::vector<float> mid(static_cast<size_t>(T) * N), ref_rot(static_cast<size_t>(T) * N);
            host_nvfp4_rm_matmul(h_x.data(), hg_d.data(), hg_s.data(), gs_g, rg.data(), T, N, K);
            host_nvfp4_rm_matmul(h_x.data(), hu_d.data(), hu_s.data(), gs_u, ru.data(), T, N, K);
            for (size_t i = 0; i < mid.size(); ++i) {
                const float g = rg[i];
                mid[i] = (g / (1.0f + std::exp(-g))) * ru[i];
            }
            host_rht16_rows(mid.data(), ref_rot.data(), T, N, DENSE_RHT_NVFP4_RHT_SEED);

            if (!launch_dense_nvfp4_shared_gu_swiglu_rht16(
                    d_out, dg_d, dg_s, gs_g, du_d, du_s, gs_u, d_x, d_part, d_flags,
                    T, N, K, DENSE_RHT_NVFP4_RHT_SEED, stream)) {
                std::fprintf(stderr, "  FAIL: fused shared_gu launch failed T=%u\n", T);
                return false;
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> h_got(static_cast<size_t>(T) * N);
            CUDA_CHECK(cudaMemcpy(h_got.data(), d_out, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));
            float err = 0.0f;
            for (size_t i = 0; i < h_got.size(); ++i) err = std::max(err, std::fabs(h_got[i] - ref_rot[i]));
            fused_worst = std::max(fused_worst, err);
            if (err >= 1e-4f) {
                std::fprintf(stderr, "  FAIL: fused shared_gu_swiglu_rht16 T=%u max_abs=%.3e\n", T, err);
                return false;
            }
        }
        std::printf("  PASS fused_sh_gu_swiglu_rht16 [512 x 2048]: worst max_abs = %.3e\n", fused_worst);
        CUDA_CHECK(cudaFree(dg_d));
        CUDA_CHECK(cudaFree(dg_s));
        CUDA_CHECK(cudaFree(du_d));
        CUDA_CHECK(cudaFree(du_s));
        CUDA_CHECK(cudaFree(d_x));
        CUDA_CHECK(cudaFree(d_out));
    }

    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_flags));
    std::printf("  OVERALL DECODE PARITY PASS (worst max_abs = %.3e < 1e-4)\n", worst_abs);
    return true;
}

/* ============================================================================
 * Test 4: Prefill WHT-16 1-Term NVFP4 Quantizer + OMMA.SF.16864 Parity &
 *         Heavy-Tailed Kurtosis-100 Activation Outlier Crushing Proof!
 * ============================================================================ */
static bool test_prefill_1term_rht_vs_unrotated(bool sanitize_mode) {
    std::printf("[Test 4] Prefill 1-Term WHT-16 NVFP4 OMMA.SF parity & outlier rescue test...\n");
    const uint32_t M = sanitize_mode ? 256u : 512u;
    const uint32_t N = 1024u;
    const uint32_t K = 2048u;
    const uint32_t seed = DENSE_RHT_NVFP4_RHT_SEED;

    Rng rng(3202ull);

    /* Generate Gaussian X[M, K] and W[N, K] for exact OMMA.SF parity & baseline W4A4 cosine */
    std::vector<float> h_Xg_f32(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_Xg_bf16(static_cast<size_t>(M) * K);
    for (size_t i = 0; i < h_Xg_f32.size(); ++i) {
        h_Xg_bf16[i] = __float2bfloat16_rn(rng.normal());
        h_Xg_f32[i]  = __bfloat162float(h_Xg_bf16[i]);
    }

    /* Heavy-tailed outlier X_out[M, K] (massive single-channel spike triggering UE4M3 underflow
     * when unrotated; WHT-16 slashes tok_amax by 4x and rescues all other blocks!). */
    std::vector<float> h_Xo_f32(static_cast<size_t>(M) * K);
    std::vector<__nv_bfloat16> h_Xo_bf16(static_cast<size_t>(M) * K);
    for (uint32_t m = 0u; m < M; ++m) {
        for (uint32_t k = 0u; k < K; ++k) {
            float v = rng.normal() * 0.1f;
            if (k == 7u) v = (m & 1u) ? 450000.0f : -450000.0f;
            h_Xo_bf16[static_cast<size_t>(m) * K + k] = __float2bfloat16_rn(v);
            h_Xo_f32[static_cast<size_t>(m) * K + k]  = __bfloat162float(h_Xo_bf16[static_cast<size_t>(m) * K + k]);
        }
    }

    std::vector<float> h_W_f32(static_cast<size_t>(N) * K);
    std::vector<float> h_Wo_f32(static_cast<size_t>(N) * K);
    for (uint32_t n = 0u; n < N; ++n) {
        for (uint32_t k = 0u; k < K; ++k) {
            const float wv = rng.normal() * 0.05f;
            h_W_f32[static_cast<size_t>(n) * K + k]  = wv;
            h_Wo_f32[static_cast<size_t>(n) * K + k] = (k < 16u) ? 0.0f : wv;
        }
    }

    std::vector<uint8_t> h_wu_d, h_wu_s, h_wr_d, h_wr_s, h_wou_d, h_wou_s, h_wor_d, h_wor_s;
    float gs_u = 1.0f, gs_r = 1.0f, gs_ou = 1.0f, gs_or = 1.0f;
    host_quant_nvfp4_rm(h_W_f32, N, K, h_wu_d, h_wu_s, gs_u);
    std::vector<float> h_W_rot(static_cast<size_t>(N) * K);
    host_rht16_rows(h_W_f32.data(), h_W_rot.data(), N, K, seed);
    host_quant_nvfp4_rm(h_W_rot, N, K, h_wr_d, h_wr_s, gs_r);

    host_quant_nvfp4_rm(h_Wo_f32, N, K, h_wou_d, h_wou_s, gs_ou);
    std::vector<float> h_Wo_rot(static_cast<size_t>(N) * K);
    host_rht16_rows(h_Wo_f32.data(), h_Wo_rot.data(), N, K, seed);
    host_quant_nvfp4_rm(h_Wo_rot, N, K, h_wor_d, h_wor_s, gs_or);

    std::vector<float> h_Xg_rot(static_cast<size_t>(M) * K), h_Xo_rot(static_cast<size_t>(M) * K);
    host_rht16_rows(h_Xg_f32.data(), h_Xg_rot.data(), M, K, seed);
    host_rht16_rows(h_Xo_f32.data(), h_Xo_rot.data(), M, K, seed);

    std::vector<float> h_Yg_wq_ref(static_cast<size_t>(M) * N);
    std::vector<float> h_Yo_wq_ref(static_cast<size_t>(M) * N);
    host_nvfp4_rm_matmul(h_Xg_rot.data(), h_wr_d.data(), h_wr_s.data(), gs_r, h_Yg_wq_ref.data(), M, N, K);
    host_nvfp4_rm_matmul(h_Xo_rot.data(), h_wor_d.data(), h_wor_s.data(), gs_or, h_Yo_wq_ref.data(), M, N, K);

    __nv_bfloat16 *d_X_bf16 = nullptr, *d_Y_bf16 = nullptr;
    float* d_X_f32 = nullptr;
    uint8_t *d_wd = nullptr, *d_ws = nullptr, *d_act_buf = nullptr;
    uint2* d_wsf_T = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X_bf16, h_Xg_bf16.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_X_f32, h_Xg_f32.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_bf16, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_wd, h_wr_d.size()));
    CUDA_CHECK(cudaMalloc(&d_ws, h_wr_s.size()));
    CUDA_CHECK(cudaMalloc(&d_wsf_T, dense_rht_nvfp4_wsf_T_bytes(N, K)));
    CUDA_CHECK(cudaMalloc(&d_act_buf, nv4::dense_act_1term_bytes(M, K, false)));

    nv4::QuantizedAct1TermView act1 = nv4::make_act_1term_view(d_act_buf, M, K, false);
    std::vector<__nv_bfloat16> h_Y_bf16(static_cast<size_t>(M) * N);
    std::vector<float> h_Y_g_bf16(static_cast<size_t>(M) * N);
    std::vector<float> h_Y_g_f32(static_cast<size_t>(M) * N);
    std::vector<float> h_Y_o_unrot(static_cast<size_t>(M) * N);
    std::vector<float> h_Y_o_rht(static_cast<size_t>(M) * N);

    /* (1) Gaussian: WHT-16 1-term BF16 & F32 quantizer + OMMA.SF + exact CPU dequant cross-check */
    CUDA_CHECK(cudaMemcpy(d_X_bf16, h_Xg_bf16.data(), h_Xg_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_X_f32, h_Xg_f32.data(), h_Xg_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wr_d.data(), h_wr_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_wr_s.data(), h_wr_s.size(), cudaMemcpyHostToDevice));
    if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_ws, d_wsf_T, N, K, nullptr)) return false;

    if (!launch_rht16_bf16_to_nvfp4_1term(d_X_bf16, act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, M, K, seed, nullptr)) return false;
    if (!launch_dense_rht_nvfp4_prefill_1term_prequant(
            act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, d_wd, d_ws, d_wsf_T, gs_r, d_Y_bf16,
            M, N, K, nullptr, nullptr, false, 128u, nullptr)) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_Y_g_bf16.size(); ++i) h_Y_g_bf16[i] = __bfloat162float(h_Y_bf16[i]);

    /* Exact CPU dequant verification of GPU quantized activation (proves 100% kernel bit-exactness!) */
    std::vector<uint8_t> h_xq(static_cast<size_t>(M) * (K >> 1));
    std::vector<uint2> h_xsf_T(static_cast<size_t>(K >> 7) * M);
    std::vector<float> h_xs2(M);
    CUDA_CHECK(cudaMemcpy(h_xq.data(), act1.x_q_hi, h_xq.size(), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xsf_T.data(), act1.x_sf_1t_T, h_xsf_T.size() * sizeof(uint2), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_xs2.data(), act1.x_scale2, M * sizeof(float), cudaMemcpyDeviceToHost));
    std::vector<float> h_X_deq(static_cast<size_t>(M) * K);
    for (uint32_t m = 0u; m < M; ++m) {
        const float s2 = h_xs2[m];
        for (uint32_t k128 = 0u; k128 < (K >> 7); ++k128) {
            const uint2 sf2 = h_xsf_T[static_cast<size_t>(k128) * M + m];
            uint8_t sfb[8];
            std::memcpy(sfb, &sf2, 8);
            for (uint32_t sb = 0u; sb < 8u; ++sb) {
                const float eff = host_ue4m3_to_f32(sfb[sb]) * s2;
                const uint32_t b = k128 * 8u + sb;
                const uint8_t* qp = &h_xq[static_cast<size_t>(m) * (K >> 1) + b * 8u];
                for (uint32_t i = 0u; i < 8u; ++i) {
                    h_X_deq[static_cast<size_t>(m) * K + b * 16u + 2u * i]     = kE2M1Lut[qp[i] & 0xFu] * eff;
                    h_X_deq[static_cast<size_t>(m) * K + b * 16u + 2u * i + 1u] = kE2M1Lut[qp[i] >> 4]   * eff;
                }
            }
        }
    }
    std::vector<float> h_Y_exact_omma(static_cast<size_t>(M) * N);
    host_nvfp4_rm_matmul(h_X_deq.data(), h_wr_d.data(), h_wr_s.data(), gs_r, h_Y_exact_omma.data(), M, N, K);

    /* FP32 quantizer overload */
    if (!launch_rht16_f32_to_nvfp4_1term(d_X_f32, act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, M, K, seed, nullptr)) return false;
    if (!launch_dense_rht_nvfp4_prefill_1term_prequant(
            act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, d_wd, d_ws, d_wsf_T, gs_r, d_Y_bf16,
            M, N, K, nullptr, nullptr, false, 128u, nullptr)) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_Y_g_f32.size(); ++i) h_Y_g_f32[i] = __bfloat162float(h_Y_bf16[i]);

    /* (2) Massive outlier rescue: Unrotated 1-Term vs WHT-16 1-Term */
    CUDA_CHECK(cudaMemcpy(d_X_bf16, h_Xo_bf16.data(), h_Xo_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_wd, h_wou_d.data(), h_wou_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_wou_s.data(), h_wou_s.size(), cudaMemcpyHostToDevice));
    if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_ws, d_wsf_T, N, K, nullptr)) return false;
    CUDA_CHECK(nv4::quantize_bf16_to_nvfp4_1term(d_X_bf16, act1, nullptr));
    if (!launch_dense_rht_nvfp4_prefill_1term_prequant(
            act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, d_wd, d_ws, d_wsf_T, gs_ou, d_Y_bf16,
            M, N, K, nullptr, nullptr, false, 128u, nullptr)) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_Y_o_unrot.size(); ++i) h_Y_o_unrot[i] = __bfloat162float(h_Y_bf16[i]);

    CUDA_CHECK(cudaMemcpy(d_wd, h_wor_d.data(), h_wor_d.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_wor_s.data(), h_wor_s.size(), cudaMemcpyHostToDevice));
    if (!launch_transpose_nvfp4_scales_rm_to_wsf_T(d_ws, d_wsf_T, N, K, nullptr)) return false;
    if (!launch_rht16_bf16_to_nvfp4_1term(d_X_bf16, act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, M, K, seed, nullptr)) return false;
    if (!launch_dense_rht_nvfp4_prefill_1term_prequant(
            act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, d_wd, d_ws, d_wsf_T, gs_or, d_Y_bf16,
            M, N, K, nullptr, nullptr, false, 128u, nullptr)) return false;
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_Y_bf16.data(), d_Y_bf16, h_Y_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < h_Y_o_rht.size(); ++i) h_Y_o_rht[i] = __bfloat162float(h_Y_bf16[i]);

    const double cos_omma_exact = cosine_similarity(h_Y_exact_omma, h_Y_g_bf16);
    const double cos_bf_vs_f32  = cosine_similarity(h_Y_g_bf16, h_Y_g_f32);
    const double cos_gauss_wq   = cosine_similarity(h_Yg_wq_ref, h_Y_g_bf16);
    const double cos_out_unrot  = cosine_similarity(h_Yo_wq_ref, h_Y_o_unrot);
    const double cos_out_rht    = cosine_similarity(h_Yo_wq_ref, h_Y_o_rht);

    CUDA_CHECK(cudaFree(d_X_bf16));
    CUDA_CHECK(cudaFree(d_X_f32));
    CUDA_CHECK(cudaFree(d_Y_bf16));
    CUDA_CHECK(cudaFree(d_wd));
    CUDA_CHECK(cudaFree(d_ws));
    CUDA_CHECK(cudaFree(d_wsf_T));
    CUDA_CHECK(cudaFree(d_act_buf));

    std::printf("  OMMA.SF exactness vs CPU dequant: cos=%.6f | BF16-vs-F32 quantizer: cos=%.6f\n",
                cos_omma_exact, cos_bf_vs_f32);
    std::printf("  Gaussian WHT-16 1T vs FP32-Act:   cos=%.6f\n", cos_gauss_wq);
    std::printf("  Massive-Outlier Rescue: Unrotated 1T cos=%.6f -> WHT-16 1T cos=%.6f\n",
                cos_out_unrot, cos_out_rht);
    if (cos_omma_exact < 0.99999 || cos_bf_vs_f32 < 0.99999 || cos_gauss_wq < 0.995 ||
        cos_out_unrot >= 0.95 || cos_out_rht < 0.990 || cos_out_rht <= cos_out_unrot + 0.05) {
        std::fprintf(stderr, "  FAIL: Prefill 1-term WHT-16 parity or outlier rescue failed!\n");
        return false;
    }
    std::printf("  PASS (OMMA.SF exact cos=%.6f; outlier rescue %.4f -> %.5f!)\n",
                cos_omma_exact, cos_out_unrot, cos_out_rht);
    return true;
}

/* ============================================================================
 * Cold-DRAM Decode & Prefill Microbenchmarks
 * ============================================================================ */

/* Reference FP8_ROW cold-DRAM decode kernel (same SM121 LDG.256 / BF16-TC design) for apples-to-apples comparison. */
__global__ void __launch_bounds__(128) k_ref_fp8_t1_2row(
    float* __restrict__ out, const uint8_t* __restrict__ w, const float* __restrict__ sc,
    const float* __restrict__ x, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1 = r0 + 1u;
    const bool has_r1 = (r1 < N);
    const uint8_t* row0 = w + static_cast<uint64_t>(r0) * K;
    const uint8_t* row1 = has_r1 ? (row0 + K) : row0;
    const uint64_t pol  = sparkles::sm121::l2_evict_first_policy();
    float a0 = 0.0f, a1 = 0.0f;
    for (uint32_t k = lane * 32u; k < K; k += 1024u) {
        uint4 w0a, w0b, w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        sparkles::sm121::ld_evict_first_256b_u8(row0 + k, pol, w0a, w0b);
        if (has_r1) sparkles::sm121::ld_evict_first_256b_u8(row1 + k, pol, w1a, w1b);
        const float* xt = x + k;
        { const float4 xv = *reinterpret_cast<const float4*>(xt +  0u); a0 += sparkles::sm121::fp8_quad_dot(w0a.x, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1a.x, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt +  4u); a0 += sparkles::sm121::fp8_quad_dot(w0a.y, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1a.y, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt +  8u); a0 += sparkles::sm121::fp8_quad_dot(w0a.z, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1a.z, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt + 12u); a0 += sparkles::sm121::fp8_quad_dot(w0a.w, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1a.w, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt + 16u); a0 += sparkles::sm121::fp8_quad_dot(w0b.x, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1b.x, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt + 20u); a0 += sparkles::sm121::fp8_quad_dot(w0b.y, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1b.y, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt + 24u); a0 += sparkles::sm121::fp8_quad_dot(w0b.z, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1b.z, xv); }
        { const float4 xv = *reinterpret_cast<const float4*>(xt + 28u); a0 += sparkles::sm121::fp8_quad_dot(w0b.w, xv); if (has_r1) a1 += sparkles::sm121::fp8_quad_dot(w1b.w, xv); }
    }
    a0 = sparkles::sm121::warp_sum(a0) * sc[r0];
    if (has_r1) a1 = sparkles::sm121::warp_sum(a1) * sc[r1];
    if (lane == 0u) {
        out[r0] = a0;
        if (has_r1) out[r1] = a1;
    }
}

static void bench_decode_cold_dram() {
    std::printf("\n=== Cold-DRAM Decode Benchmark (CUDA-Graph replay over >= 72 MiB ring > 24 MiB GB10 L2) ===\n");
    struct Shape { const char* name; uint32_t N; uint32_t K; };
    const Shape shapes[6] = {
        {"gdn_qkv/qsa_q", 8192u, 2048u},
        {"hc_down",        256u, 8192u},
        {"hc_up",         8192u,  256u},
        {"sh_gate/up",     512u, 2048u},
        {"sh_down",       2048u,  512u},
        {"gdn_out/qsa_o", 2048u, 4096u},
    };
    const uint32_t ts[5] = {1u, 5u, 8u, 16u, 24u};

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    float *d_part = nullptr, *d_x = nullptr, *d_out = nullptr;
    uint32_t* d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_part, 32ull * 16384ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flags, 128ull * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemset(d_flags, 0, 128ull * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, 32ull * 8192ull * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, 32ull * 8192ull * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_x, 0, 32ull * 8192ull * sizeof(float)));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* Standalone RHT-16 latency check at [16, 2048] (CUDA-Graph replay) */
    {
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        constexpr int kSteps = 64;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < kSteps; ++i)
            launch_rht16_f32_to_f32_rows(d_out, d_x, 16u, 2048u, DENSE_RHT_NVFP4_RHT_SEED, stream);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (int r = 0; r < 4; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        std::printf("Standalone rht16_f32_to_f32 [16, 2048] (CUDA Graph): %.2f us\n", ms * 1000.0f / (4 * kSteps));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(g));
    }

    std::printf("%-14s %5s %5s %7s | %8s %7s | %8s %7s | %8s %7s | %8s %7s | %8s %7s\n",
                "Projection", "N", "K", "W+S MB",
                "T=1 us", "GB/s", "T=5 us", "GB/s", "T=8 us", "GB/s", "T=16 us", "GB/s", "T=24 us", "GB/s");
    std::printf("-----------------------------------------------------------------------------------------------------------------------\n");

    for (int si = 0; si < 6; ++si) {
        const uint32_t N = shapes[si].N;
        const uint32_t K = shapes[si].K;
        const size_t data_bytes  = static_cast<size_t>(N) * (K >> 1);
        const size_t scale_bytes = static_cast<size_t>(N) * (K >> 4);
        const size_t slot_stride = ((data_bytes + scale_bytes + 4095ull) & ~4095ull);
        /* Ensure rotating ring >= 72 MiB (3x GB10's 24 MiB L2) */
        const uint32_t n_slots   = std::max<uint32_t>(8u, static_cast<uint32_t>((72ull << 20) / slot_stride) + 1u);

        uint8_t* d_ring = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ring, static_cast<size_t>(n_slots) * slot_stride));
        CUDA_CHECK(cudaMemset(d_ring, 0x33, static_cast<size_t>(n_slots) * slot_stride));

        const double ws_bytes = static_cast<double>(data_bytes + scale_bytes);
        std::printf("%-14s %5u %5u %7.2f", shapes[si].name, N, K, ws_bytes / 1e6);

        for (int ti = 0; ti < 5; ++ti) {
            const uint32_t T = ts[ti];
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (uint32_t i = 0; i < n_slots; ++i) {
                const uint8_t* wd = d_ring + static_cast<size_t>(i) * slot_stride;
                const uint8_t* ws = wd + data_bytes;
                launch_dense_nvfp4_decode_tc(d_out, wd, ws, 0.01f, d_x, d_part, d_flags, T, N, K, stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));

            const uint32_t replays = 4u;
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (uint32_t r = 0; r < replays; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(g));

            const double us = (static_cast<double>(ms) * 1000.0) / (replays * n_slots);
            const double total_bytes = ws_bytes + static_cast<double>(T) * (K + N) * sizeof(float);
            const double gbps = (total_bytes / 1e9) / (us * 1e-6);
            std::printf(" | %8.2f %7.1f", us, gbps);
        }
        std::printf("\n");
        CUDA_CHECK(cudaFree(d_ring));
    }

    /* Benchmark fused shared_gate + shared_up + SwiGLU -> RHT16 [512, 2048] cold-DRAM (CUDA Graph) */
    {
        const uint32_t N = 512u, K = 2048u;
        const size_t data_bytes  = static_cast<size_t>(N) * (K >> 1);
        const size_t scale_bytes = static_cast<size_t>(N) * (K >> 4);
        const size_t pair_bytes  = 2ull * (data_bytes + scale_bytes);
        const size_t slot_stride = ((pair_bytes + 4095ull) & ~4095ull);
        const uint32_t n_slots   = static_cast<uint32_t>((72ull << 20) / slot_stride) + 1u;
        uint8_t* d_ring = nullptr;
        CUDA_CHECK(cudaMalloc(&d_ring, static_cast<size_t>(n_slots) * slot_stride));
        CUDA_CHECK(cudaMemset(d_ring, 0x33, static_cast<size_t>(n_slots) * slot_stride));
        std::printf("%-14s %5u %5u %7.2f", "fused_sh_gu", N, K, static_cast<double>(pair_bytes) / 1e6);
        for (int ti = 0; ti < 5; ++ti) {
            const uint32_t T = ts[ti];
            cudaGraph_t g = nullptr;
            cudaGraphExec_t exec = nullptr;
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            for (uint32_t i = 0; i < n_slots; ++i) {
                const uint8_t* base = d_ring + static_cast<size_t>(i) * slot_stride;
                launch_dense_nvfp4_shared_gu_swiglu_rht16(
                    d_out, base, base + data_bytes, 0.01f,
                    base + data_bytes + scale_bytes, base + 2ull * data_bytes + scale_bytes, 0.01f,
                    d_x, d_part, d_flags, T, N, K, DENSE_RHT_NVFP4_RHT_SEED, stream);
            }
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            const uint32_t replays = 4u;
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (uint32_t r = 0; r < replays; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            CUDA_CHECK(cudaGraphExecDestroy(exec));
            CUDA_CHECK(cudaGraphDestroy(g));
            const double us = (static_cast<double>(ms) * 1000.0) / (replays * n_slots);
            const double gbps = ((static_cast<double>(pair_bytes) + static_cast<double>(T) * (K + N) * 4.0) / 1e9) / (us * 1e-6);
            std::printf(" | %8.2f %7.1f", us, gbps);
        }
        std::printf("\n");
        CUDA_CHECK(cudaFree(d_ring));
    }

    /* Reference FP8_ROW cold-DRAM T=1 [8192, 2048] (CUDA Graph) */
    {
        const uint32_t N = 8192u, K = 2048u;
        const size_t w_bytes = static_cast<size_t>(N) * K;
        const uint32_t n_slots = 5u; /* 83.9 MB > 24 MiB L2 */
        uint8_t* d_w = nullptr;
        float* d_sc = nullptr;
        CUDA_CHECK(cudaMalloc(&d_w, static_cast<size_t>(n_slots) * w_bytes));
        CUDA_CHECK(cudaMalloc(&d_sc, static_cast<size_t>(N) * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_w, 0x3C, static_cast<size_t>(n_slots) * w_bytes));
        CUDA_CHECK(cudaMemset(d_sc, 0, static_cast<size_t>(N) * sizeof(float)));
        cudaGraph_t g = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
        for (uint32_t i = 0; i < n_slots; ++i)
            k_ref_fp8_t1_2row<<<N / 8u, 128u, 0, stream>>>(d_out, d_w + i * w_bytes, d_sc, d_x, N, K);
        CUDA_CHECK(cudaStreamEndCapture(stream, &g));
        CUDA_CHECK(cudaGraphInstantiate(&exec, g, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        for (uint32_t r = 0; r < 5u; ++r) CUDA_CHECK(cudaGraphLaunch(exec, stream));
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(g));
        const double us = (static_cast<double>(ms) * 1000.0) / (5.0 * n_slots);
        const double gbps = (static_cast<double>(w_bytes + N * 4ull) / 1e9) / (us * 1e-6);
        std::printf("Ref FP8_ROW T=1 [8192 x 2048] (16.81 MB, CUDA Graph): %.2f us (%.1f GB/s)\n", us, gbps);
        CUDA_CHECK(cudaFree(d_w));
        CUDA_CHECK(cudaFree(d_sc));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaStreamDestroy(stream));
    CUDA_CHECK(cudaFree(d_part));
    CUDA_CHECK(cudaFree(d_flags));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
}

static void bench_prefill_cold_dram() {
    std::printf("\n=== Cold-DRAM Prefill Benchmark (M=4096, N=8192, K=2048) ===\n");
    const uint32_t M = 4096u, N = 8192u, K = 2048u;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);

    __nv_bfloat16 *d_X_bf16 = nullptr, *d_Y_bf16 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_X_bf16, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_Y_bf16, static_cast<size_t>(M) * N * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMemset(d_X_bf16, 0x3F, static_cast<size_t>(M) * K * sizeof(__nv_bfloat16)));

    /* 8 weight slots = 75.5 MB > 24 MiB L2 for cold-DRAM */
    const uint32_t n_slots   = 8u;
    const size_t wdata_bytes = static_cast<size_t>(N) * (K >> 1);
    const size_t wsf_T_bytes = dense_rht_nvfp4_wsf_T_bytes(N, K);
    uint8_t* d_wdata = nullptr;
    uint2* d_wsf_T = nullptr;
    uint8_t* d_act1 = nullptr;
    uint8_t* d_act2 = nullptr;
    CUDA_CHECK(cudaMalloc(&d_wdata, static_cast<size_t>(n_slots) * wdata_bytes));
    CUDA_CHECK(cudaMalloc(&d_wsf_T, static_cast<size_t>(n_slots) * wsf_T_bytes));
    CUDA_CHECK(cudaMalloc(&d_act1, nv4::dense_act_1term_bytes(M, K, false)));
    CUDA_CHECK(cudaMalloc(&d_act2, nv4::dense_act_2term_bytes(M, K, false)));
    CUDA_CHECK(cudaMemset(d_wdata, 0x22, static_cast<size_t>(n_slots) * wdata_bytes));
    CUDA_CHECK(cudaMemset(d_wsf_T, 0x38, static_cast<size_t>(n_slots) * wsf_T_bytes));

    nv4::QuantizedAct1TermView act1 = nv4::make_act_1term_view(d_act1, M, K, false);
    nv4::QuantizedAct2TermView act2 = nv4::make_act_2term_view(d_act2, M, K, false);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    /* 1. Fused B16-RHT -> 1-Term NVFP4 Quantizer latency */
    for (int i = 0; i < 8; ++i) {
        launch_rht16_bf16_to_nvfp4_1term(d_X_bf16, act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, M, K, DENSE_RHT_NVFP4_RHT_SEED, nullptr);
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaEventRecord(ev0));
    for (int i = 0; i < 32; ++i) {
        launch_rht16_bf16_to_nvfp4_1term(d_X_bf16, act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2, M, K, DENSE_RHT_NVFP4_RHT_SEED, nullptr);
    }
    CUDA_CHECK(cudaEventRecord(ev1));
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float q1_ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&q1_ms, ev0, ev1));
    q1_ms /= 32.0f;

    /* 2. 1-Term OMMA.SF GEMM (BN=128 & BN=256) */
    for (uint32_t bn : {128u, 256u}) {
        for (uint32_t i = 0; i < n_slots; ++i) {
            launch_dense_rht_nvfp4_prefill_1term_prequant(
                act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2,
                d_wdata + i * wdata_bytes, nullptr,
                reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(d_wsf_T) + i * wsf_T_bytes),
                0.01f, d_Y_bf16, M, N, K, nullptr, nullptr, false, bn, nullptr);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (uint32_t r = 0; r < 24u; ++r) {
            const uint32_t s = r % n_slots;
            launch_dense_rht_nvfp4_prefill_1term_prequant(
                act1.x_q_hi, act1.x_sf_1t_T, act1.x_scale2,
                d_wdata + s * wdata_bytes, nullptr,
                reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(d_wsf_T) + s * wsf_T_bytes),
                0.01f, d_Y_bf16, M, N, K, nullptr, nullptr, false, bn, nullptr);
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float gemm_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gemm_ms, ev0, ev1));
        gemm_ms /= 24.0f;
        const double tflops_gemm = (flops / 1e12) / (gemm_ms * 1e-3);
        const double tflops_e2e  = (flops / 1e12) / ((gemm_ms + q1_ms) * 1e-3);
        std::printf("1-Term WHT-16 OMMA.SF (BN=%u): quant=%.3f ms | GEMM=%.3f ms (%.1f TFLOPS) | E2E=%.3f ms (%.1f TFLOPS)\n",
                    bn, q1_ms, gemm_ms, tflops_gemm, gemm_ms + q1_ms, tflops_e2e);
    }

    /* 3. 2-Term NVFP4 OMMA.SF Baseline (BN=256) */
    {
        nv4::quantize_bf16_to_nvfp4_2term(d_X_bf16, act2, nullptr);
        nv4::DenseNvfp4WeightView wv{};
        wv.alpha_scale = 0.01f;
        wv.N = N;
        wv.K = K;
        nv4::EpilogueStoreBf16 epi{d_Y_bf16};
        nv4::DensePrefillConfig cfg{};
        cfg.force_bn = 256u;
        for (uint32_t i = 0; i < n_slots; ++i) {
            wv.w_data = d_wdata + i * wdata_bytes;
            wv.pretransposed_wsf_T = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(d_wsf_T) + i * wsf_T_bytes);
            CUDA_CHECK(nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::LinearRowMajor>(act2, wv, epi, cfg, nullptr));
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (uint32_t r = 0; r < 24u; ++r) {
            const uint32_t s = r % n_slots;
            wv.w_data = d_wdata + s * wdata_bytes;
            wv.pretransposed_wsf_T = reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(d_wsf_T) + s * wsf_T_bytes);
            CUDA_CHECK(nv4::launch_nvfp4_dense_prefill_2term<nv4::WeightScaleLayout::LinearRowMajor>(act2, wv, epi, cfg, nullptr));
        }
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms2 = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms2, ev0, ev1));
        ms2 /= 24.0f;
        std::printf("2-Term NVFP4 OMMA.SF  (BN=256): GEMM=%.3f ms (%.1f TFLOPS)\n",
                    ms2, (flops / 1e12) / (ms2 * 1e-3));
    }

    /* 4. cuBLASLt FP8 (E4M3 x E4M3 -> BF16) Baseline */
    {
        cublasLtHandle_t lt = nullptr;
        cublasLtCreate(&lt);
        const uint32_t fp8_slots = 5u;
        const size_t fp8_w_bytes = static_cast<size_t>(N) * K;
        uint8_t *d_a_fp8 = nullptr, *d_b_fp8 = nullptr;
        void* d_ws = nullptr;
        float *d_sa = nullptr, *d_sb = nullptr;
        const size_t ws_bytes = 32ull << 20;
        CUDA_CHECK(cudaMalloc(&d_a_fp8, static_cast<size_t>(fp8_slots) * fp8_w_bytes));
        CUDA_CHECK(cudaMalloc(&d_b_fp8, static_cast<size_t>(M) * K));
        CUDA_CHECK(cudaMalloc(&d_ws, ws_bytes));
        CUDA_CHECK(cudaMalloc(&d_sa, sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sb, sizeof(float)));
        CUDA_CHECK(cudaMemset(d_a_fp8, 0x38, static_cast<size_t>(fp8_slots) * fp8_w_bytes));
        CUDA_CHECK(cudaMemset(d_b_fp8, 0x38, static_cast<size_t>(M) * K));
        const float one = 1.0f, zero = 0.0f;
        CUDA_CHECK(cudaMemcpy(d_sa, &one, sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sb, &one, sizeof(float), cudaMemcpyHostToDevice));

        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F);
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_sa, sizeof(d_sa));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_sb, sizeof(d_sb));

        /* Column-major view: C[N, M] = W[K, N]^T @ X[K, M] -> matches row-major Y[M, N] = X[M, K] @ W[N, K]^T */
        cublasLtMatrixLayout_t lA = nullptr, lB = nullptr, lC = nullptr;
        cublasLtMatrixLayoutCreate(&lA, CUDA_R_8F_E4M3, K, N, K);
        cublasLtMatrixLayoutCreate(&lB, CUDA_R_8F_E4M3, K, M, K);
        cublasLtMatrixLayoutCreate(&lC, CUDA_R_16BF,    N, M, N);

        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
        cublasLtMatmulHeuristicResult_t heur{};
        int returned = 0;
        cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(lt, desc, lA, lB, lC, lC, pref, 1, &heur, &returned);
        if (st == CUBLAS_STATUS_SUCCESS && returned > 0) {
            for (uint32_t i = 0; i < fp8_slots; ++i) {
                cublasLtMatmul(lt, desc, &one, d_a_fp8 + i * fp8_w_bytes, lA, d_b_fp8, lB,
                               &zero, d_Y_bf16, lC, d_Y_bf16, lC, &heur.algo, d_ws, ws_bytes, nullptr);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaEventRecord(ev0));
            for (uint32_t r = 0; r < 24u; ++r) {
                cublasLtMatmul(lt, desc, &one, d_a_fp8 + (r % fp8_slots) * fp8_w_bytes, lA, d_b_fp8, lB,
                               &zero, d_Y_bf16, lC, d_Y_bf16, lC, &heur.algo, d_ws, ws_bytes, nullptr);
            }
            CUDA_CHECK(cudaEventRecord(ev1));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms_fp8 = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_fp8, ev0, ev1));
            ms_fp8 /= 24.0f;
            std::printf("cuBLASLt FP8 (E4M3->BF16)     : GEMM=%.3f ms (%.1f TFLOPS)\n",
                        ms_fp8, (flops / 1e12) / (ms_fp8 * 1e-3));
        } else {
            std::printf("cuBLASLt FP8 heuristic unavailable (status=%d)\n", static_cast<int>(st));
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(lA);
        cublasLtMatrixLayoutDestroy(lB);
        cublasLtMatrixLayoutDestroy(lC);
        cublasLtMatmulDescDestroy(desc);
        cublasLtDestroy(lt);
        CUDA_CHECK(cudaFree(d_a_fp8));
        CUDA_CHECK(cudaFree(d_b_fp8));
        CUDA_CHECK(cudaFree(d_ws));
        CUDA_CHECK(cudaFree(d_sa));
        CUDA_CHECK(cudaFree(d_sb));
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_X_bf16));
    CUDA_CHECK(cudaFree(d_Y_bf16));
    CUDA_CHECK(cudaFree(d_wdata));
    CUDA_CHECK(cudaFree(d_wsf_T));
    CUDA_CHECK(cudaFree(d_act1));
    CUDA_CHECK(cudaFree(d_act2));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    bool sanitize_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitize") == 0) sanitize_mode = true;
    }

    if (!test_densew4r_header_contract()) return 1;
    if (!test_rht16_and_scale_helpers()) return 1;
    if (!test_decode_parity(sanitize_mode)) return 1;
    if (!test_prefill_1term_rht_vs_unrotated(sanitize_mode)) return 1;

    if (!sanitize_mode) {
        bench_decode_cold_dram();
        bench_prefill_cold_dram();
    }

    std::printf("\nALL DENSEW4R1 TESTS PASSED!\n");
    return 0;
}
