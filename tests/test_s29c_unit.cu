/*
 * Sprint 29C Standalone Unit, Parity, Latency & Sanitizer Test Suite:
 *   1. AffQ4-b64 Sampled LM-Head (exact top_k <= 64 when min_p == 0 + M5 min_p > 0 regression)
 *      tested on 512 realistic hidden vectors against real Qwen4 FP8_ROW lm_head.weight
 *      (passed via --model <path.q4gb10>, zero hardcoded paths!).
 *   2. DFlash2 T = 64 linear Q2-greedy suffix big-jump gating (ml >= 16 && cons >= 48),
 *      linear64 accept & GDN scan/commit parity, startup verify_cost_ms(T) probe, and
 *      8-bin online EMA confidence calibration (SPARKLES_DF2_CAL8 default 0).
 *
 * Build:
 *   nvcc -O3 -std=c++17 -arch=sm_121a --use_fast_math -Isrc -Isrc/core -Isrc/models/qwen4 \
 *        -rdc=false tests/test_s29c_unit.cu \
 *        build/models/qwen4/kernels_lm_head_q2.o \
 *        build/models/qwen4/dflash2.o \
 *        build/models/qwen4/kernels_decode.o \
 *        -lcublas -lcublasLt -o build/test_s29c_unit
 */

#include "core/lm_head_pca32.cuh"
#include "core/suffix_draft.h"
#include "q4gb10_format.h"
#include "qwen4_kernels.h"
#include "kernels_lm_head_q2.h"
#include "dflash2.h"

#include <cuda_runtime.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <numeric>
#include <string>
#include <unistd.h>
#include <vector>

#define CUDA_CHECK(call) do {                                                     \
    cudaError_t _e = (call);                                                      \
    if (_e != cudaSuccess) {                                                      \
        std::fprintf(stderr, "CUDA error %s:%d: %s (%d)\n",                       \
                     __FILE__, __LINE__, cudaGetErrorString(_e), (int)_e);        \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

#define TEST_ASSERT(cond, ...) do {                                               \
    if (!(cond)) {                                                                \
        std::fprintf(stderr, "ASSERT FAILED %s:%d: ", __FILE__, __LINE__);        \
        std::fprintf(stderr, __VA_ARGS__);                                        \
        std::fprintf(stderr, "\n");                                               \
        std::exit(1);                                                             \
    }                                                                             \
} while (0)

namespace {

static bool pread_all(int fd, void* dst, size_t nbytes, uint64_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < nbytes) {
        const ssize_t r = pread(fd, p + done, nbytes - done, static_cast<off_t>(off + done));
        if (r <= 0) return false;
        done += static_cast<size_t>(r);
    }
    return true;
}

struct LoadedFp8LmHead {
    uint8_t* d_w_fp8    = nullptr;
    float*   d_scales   = nullptr;
    uint32_t V          = 0u;
    uint32_t H          = 0u;
    bool     from_file  = false;
    std::vector<uint8_t> h_w_fp8;
    std::vector<float>   h_scales;

    void free_gpu() {
        if (d_w_fp8)  { cudaFree(d_w_fp8);  d_w_fp8  = nullptr; }
        if (d_scales) { cudaFree(d_scales); d_scales = nullptr; }
    }
};

static bool load_fp8_lm_head_from_q4gb10(const char* path, LoadedFp8LmHead& out) {
    const int fd = open(path, O_RDONLY);
    if (fd < 0) {
        std::fprintf(stderr, "ERROR: cannot open model file: %s\n", path);
        return false;
    }
    q4gb10_header_t hdr{};
    if (!pread_all(fd, &hdr, sizeof(hdr), 0u) ||
        std::memcmp(hdr.magic, Q4GB10_MAGIC, 8u) != 0 ||
        hdr.version != Q4GB10_VERSION) {
        std::fprintf(stderr, "ERROR: invalid Q4GB10 header in %s\n", path);
        close(fd);
        return false;
    }

    std::vector<q4gb10_record_t> recs(hdr.record_count);
    if (!pread_all(fd, recs.data(), recs.size() * sizeof(q4gb10_record_t), hdr.record_table_offset)) {
        std::fprintf(stderr, "ERROR: failed reading Q4GB10 record table\n");
        close(fd);
        return false;
    }

    const q4gb10_record_t* found = nullptr;
    for (const auto& r : recs) {
        if (std::strcmp(r.name, "lm_head.weight") == 0 ||
            std::strcmp(r.name, "model.lm_head.weight") == 0) {
            found = &r;
            break;
        }
    }
    if (!found) {
        std::fprintf(stderr, "ERROR: lm_head.weight not found in %s\n", path);
        close(fd);
        return false;
    }
    if (found->dtype != Q4GB10_DTYPE_FP8_ROW || found->rank != 2u) {
        std::fprintf(stderr, "ERROR: lm_head.weight dtype=%u rank=%u (expected FP8_ROW rank 2)\n",
                     found->dtype, found->rank);
        close(fd);
        return false;
    }

    const uint32_t V = static_cast<uint32_t>(found->logical_dims[0]);
    const uint32_t H = static_cast<uint32_t>(found->logical_dims[1]);
    const size_t data_bytes  = static_cast<size_t>(V) * static_cast<size_t>(H);
    const size_t scale_bytes = static_cast<size_t>(V) * sizeof(float);
    if (found->data_length < data_bytes || found->global_or_row_scale_length < scale_bytes) {
        std::fprintf(stderr, "ERROR: lm_head.weight record lengths too small\n");
        close(fd);
        return false;
    }

    out.h_w_fp8.resize(data_bytes);
    out.h_scales.resize(V);
    if (!pread_all(fd, out.h_w_fp8.data(), data_bytes, found->data_offset) ||
        !pread_all(fd, out.h_scales.data(), scale_bytes, found->global_or_row_scale_offset)) {
        std::fprintf(stderr, "ERROR: failed reading lm_head.weight payload\n");
        close(fd);
        return false;
    }
    close(fd);

    CUDA_CHECK(cudaMalloc(&out.d_w_fp8, data_bytes));
    CUDA_CHECK(cudaMalloc(&out.d_scales, scale_bytes));
    CUDA_CHECK(cudaMemcpy(out.d_w_fp8, out.h_w_fp8.data(), data_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(out.d_scales, out.h_scales.data(), scale_bytes, cudaMemcpyHostToDevice));
    out.V = V;
    out.H = H;
    out.from_file = true;
    return true;
}

static uint64_t splitmix64_host(uint64_t& x) {
    uint64_t z = (x += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_norm_host(uint64_t& st) {
    /* Sum of 4 uniforms in [-1, 1] scaled to unit variance */
    uint64_t a = splitmix64_host(st);
    uint64_t b = splitmix64_host(st);
    float u0 = (static_cast<int32_t>(a & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    float u1 = (static_cast<int32_t>((a >> 16) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    float u2 = (static_cast<int32_t>(b & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    float u3 = (static_cast<int32_t>((b >> 16) & 0xFFFFu) - 32768) * (1.0f / 32768.0f);
    return (u0 + u1 + u2 + u3) * 0.8660254f;
}

static float e4m3_byte_to_f32_host(uint8_t b) {
    __nv_fp8_e4m3 v{};
    std::memcpy(&v, &b, 1u);
    return static_cast<float>(v);
}

static uint8_t f32_to_e4m3_byte_host(float x) {
    __nv_fp8_e4m3 v(x);
    uint8_t b = 0u;
    std::memcpy(&b, &v, 1u);
    return b;
}

static void build_synthetic_fp8_lm_head(uint32_t V, uint32_t H, LoadedFp8LmHead& out) {
    out.V = V;
    out.H = H;
    out.from_file = false;
    out.h_w_fp8.resize(static_cast<size_t>(V) * H);
    out.h_scales.resize(V);
    uint64_t rng = 0x29c5eed123456789ull;
    const float std_dev = 0.025f;
    for (uint32_t r = 0u; r < V; ++r) {
        const float rsc = (std_dev * 4.0f / 256.0f) * (0.8f + 0.4f * static_cast<float>(r & 255u) / 255.0f);
        out.h_scales[r] = rsc;
        const float inv = 1.0f / rsc;
        uint8_t* rp = out.h_w_fp8.data() + static_cast<size_t>(r) * H;
        for (uint32_t k = 0u; k < H; ++k) {
            rp[k] = f32_to_e4m3_byte_host(rand_norm_host(rng) * std_dev * inv);
        }
    }
    CUDA_CHECK(cudaMalloc(&out.d_w_fp8, out.h_w_fp8.size()));
    CUDA_CHECK(cudaMalloc(&out.d_scales, out.h_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(out.d_w_fp8, out.h_w_fp8.data(), out.h_w_fp8.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(out.d_scales, out.h_scales.data(), out.h_scales.size() * sizeof(float), cudaMemcpyHostToDevice));
}

/* Generate realistic post-RMSNorm Qwen4 hidden vectors aligned with sparse vocab combinations
 * (producing realistic peaked & mid-entropy next-token distributions over real lm_head rows). */
static void generate_realistic_hidden_vectors(
    const LoadedFp8LmHead& lm,
    uint32_t num_vecs,
    std::vector<float>& h_x)
{
    const uint32_t V = lm.V;
    const uint32_t H = lm.H;
    h_x.assign(static_cast<size_t>(num_vecs) * H, 0.0f);
    uint64_t rng = 0x529cCAFEBABE0001ull;

    std::vector<float> row_f32(H);
    for (uint32_t t = 0u; t < num_vecs; ++t) {
        float* dst = h_x.data() + static_cast<size_t>(t) * H;
        /* Mix 3..6 real vocab directions (top candidate + runners-up) + isotropic background */
        const uint32_t n_mix = 3u + static_cast<uint32_t>(splitmix64_host(rng) % 4u);
        const bool harder_entropy = ((t % 16u) == 15u);
        const float noise_amp = harder_entropy ? 0.55f : 0.30f;
        for (uint32_t k = 0u; k < H; ++k) {
            dst[k] = rand_norm_host(rng) * noise_amp;
        }
        for (uint32_t m = 0u; m < n_mix; ++m) {
            const uint32_t row = static_cast<uint32_t>(splitmix64_host(rng) % V);
            const uint8_t* wp  = lm.h_w_fp8.data() + static_cast<size_t>(row) * H;
            const float    rsc = lm.h_scales[row];
            double norm2 = 0.0;
            for (uint32_t k = 0u; k < H; ++k) {
                const float wv = e4m3_byte_to_f32_host(wp[k]) * rsc;
                row_f32[k] = wv;
                norm2 += static_cast<double>(wv) * static_cast<double>(wv);
            }
            const float inv_n = (norm2 > 1e-12) ? static_cast<float>(1.0 / std::sqrt(norm2)) : 0.0f;
            const float weight = (m == 0u) ? (harder_entropy ? 1.0f : 1.8f)
                                           : ((harder_entropy ? 0.75f : 1.15f) / static_cast<float>(m + 1u));
            for (uint32_t k = 0u; k < H; ++k) {
                dst[k] += row_f32[k] * (inv_n * weight * std::sqrt(static_cast<float>(H)));
            }
        }
        /* RMS-normalize to realistic Qwen4 final_norm output scale (~RMS = 2.0..2.8) */
        double rms2 = 0.0;
        for (uint32_t k = 0u; k < H; ++k) rms2 += static_cast<double>(dst[k]) * static_cast<double>(dst[k]);
        const float target_rms = harder_entropy ? 1.8f : (2.2f + 0.1f * static_cast<float>(t % 6u));
        const float scale = (rms2 > 1e-12) ? (target_rms / static_cast<float>(std::sqrt(rms2 / H))) : 1.0f;
        for (uint32_t k = 0u; k < H; ++k) dst[k] *= scale;
    }
}

/* Brute-force exact FP8_ROW full-vocab reference logits kernel (100% independent reference). */
__global__ void k_ref_fp8_lm_head(
    const uint8_t* __restrict__ w_fp8,
    const float* __restrict__ row_scales,
    const float* __restrict__ x,
    float* __restrict__ out_logits,
    uint32_t T,
    uint32_t V,
    uint32_t H)
{
    const uint32_t t    = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * 4u + warp;
    if (t >= T || row >= V) return;

    const uint8_t* wp = w_fp8 + static_cast<uint64_t>(row) * H;
    const float*   xp = x     + static_cast<uint64_t>(t) * H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < H; k += 512u) {
        const uint4 wv = sparkles::sm121::ld_cs_u4(wp + k);
        acc += sparkles::sm121::lm_head_q2::detail::fp8_quad_dot_f16cvt(wv.x, *reinterpret_cast<const float4*>(xp + k + 0u));
        acc += sparkles::sm121::lm_head_q2::detail::fp8_quad_dot_f16cvt(wv.y, *reinterpret_cast<const float4*>(xp + k + 4u));
        acc += sparkles::sm121::lm_head_q2::detail::fp8_quad_dot_f16cvt(wv.z, *reinterpret_cast<const float4*>(xp + k + 8u));
        acc += sparkles::sm121::lm_head_q2::detail::fp8_quad_dot_f16cvt(wv.w, *reinterpret_cast<const float4*>(xp + k + 12u));
    }
    const float dot = sparkles::sm121::warp_sum(acc);
    if (lane == 0u) {
        out_logits[static_cast<uint64_t>(t) * V + row] = dot * row_scales[row];
    }
}

static void run_ref_fp8_logits(
    const LoadedFp8LmHead& lm,
    const float* d_x,
    float* d_ref_logits,
    uint32_t T,
    cudaStream_t stream)
{
    const dim3 grid((lm.V + 3u) / 4u, T);
    k_ref_fp8_lm_head<<<grid, 128, 0, stream>>>(lm.d_w_fp8, lm.d_scales, d_x, d_ref_logits, T, lm.V, lm.H);
    CUDA_CHECK(cudaGetLastError());
}

/* Host reference matching exact_philox_u01 in lm_head_pca32.cuh for M5 regression test. */
static float host_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ (static_cast<uint64_t>(salt) * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return static_cast<float>((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static int32_t host_m5_ref_sample_minp(
    const float* logits,
    uint32_t V,
    uint32_t b,
    float temp,
    float min_p,
    uint64_t seed,
    uint64_t counter)
{
    float max_v = -FLT_MAX;
    int32_t max_i = static_cast<int32_t>(V);
    for (uint32_t v = 0u; v < V; ++v) {
        if (logits[v] > max_v) { max_v = logits[v]; max_i = static_cast<int32_t>(v); }
    }
    const float thr = max_v + temp * std::log(std::min(min_p, 1.0f));
    const float inv_t = 1.0f / temp;
    float g_best = -FLT_MAX;
    int32_t g_idx = max_i;
    for (uint32_t v = 0u; v < V; ++v) {
        if (logits[v] < thr) continue;
        const float u = std::max(host_philox_u01(seed, counter, v + b * 2654435761u), 1e-7f);
        const float g = (logits[v] - max_v) * inv_t - std::log(-std::log(u));
        if (g > g_best || (g == g_best && static_cast<int32_t>(v) < g_idx)) {
            g_best = g;
            g_idx  = static_cast<int32_t>(v);
        }
    }
    return g_idx;
}

struct ModeCheckResult {
    uint32_t total_vecs   = 0u;
    uint32_t exact_pass   = 0u;
    float    max_abs_err  = 0.0f;
    double   avg_surv     = 0.0;
    double   fallback_pct = 0.0;
};

static ModeCheckResult verify_affq4_mode(
    const Qwen4LmHeadAffQ4& st,
    const LoadedFp8LmHead& lm,
    const std::vector<float>& h_x_all,
    uint32_t total_vecs,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k,
    cudaStream_t stream)
{
    const uint32_t V = lm.V;
    const uint32_t H = lm.H;
    constexpr uint32_t kMaxBatch = 24u;
    const uint32_t batch_sizes[4] = {1u, 8u, 16u, 24u};

    float* d_x = nullptr;
    float* d_out = nullptr;
    float* d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(kMaxBatch) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(kMaxBatch) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(kMaxBatch) * V * sizeof(float)));

    std::vector<float> h_out(static_cast<size_t>(kMaxBatch) * V);
    std::vector<float> h_ref(static_cast<size_t>(kMaxBatch) * V);
    std::vector<std::pair<float, int32_t>> ref_topk;
    std::vector<std::pair<float, int32_t>> out_topk;

    TEST_ASSERT(qwen4_lm_head_affq4_reset_stats(&st, stream), "reset_stats failed");
    ModeCheckResult res{};

    uint32_t off = 0u;
    uint32_t bi  = 0u;
    while (off < total_vecs) {
        const uint32_t T = std::min<uint32_t>(batch_sizes[bi % 4u], total_vecs - off);
        ++bi;
        TEST_ASSERT(qwen4_lm_head_affq4_can_use(&st, T, temperature, min_p, top_k,
                                                false, false, 0.0f, 1.0f, false, false, 0u, true),
                    "can_use returned false for valid mode T=%u min_p=%.3f top_k=%u", T, min_p, top_k);

        CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_all.data() + static_cast<size_t>(off) * H,
                                   static_cast<size_t>(T) * H * sizeof(float),
                                   cudaMemcpyHostToDevice, stream));
        TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(
                        &st, d_x, T, temperature, top_p, min_p, top_k, d_out, stream, nullptr, true),
                    "affq4_launch_uniform failed");
        run_ref_fp8_logits(lm, d_x, d_ref, T, stream);

        CUDA_CHECK(cudaMemcpyAsync(h_out.data(), d_out, static_cast<size_t>(T) * V * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_ref, static_cast<size_t>(T) * V * sizeof(float),
                                   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (uint32_t t = 0u; t < T; ++t) {
            const float* ref_row = h_ref.data() + static_cast<size_t>(t) * V;
            const float* out_row = h_out.data() + static_cast<size_t>(t) * V;
            bool row_ok = true;

            if (min_p == 0.0f && top_k >= 1u) {
                ref_topk.clear();
                out_topk.clear();
                ref_topk.reserve(V);
                out_topk.reserve(256u);
                for (uint32_t v = 0u; v < V; ++v) {
                    ref_topk.emplace_back(ref_row[v], static_cast<int32_t>(v));
                    if (std::isfinite(out_row[v])) {
                        out_topk.emplace_back(out_row[v], static_cast<int32_t>(v));
                        const float diff = std::fabs(out_row[v] - ref_row[v]);
                        if (diff > res.max_abs_err) res.max_abs_err = diff;
                        if (diff >= 1e-5f) row_ok = false;
                    }
                }
                auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
                    return (a.first > b.first) || (a.first == b.first && a.second < b.second);
                };
                const uint32_t k_eff = std::min(top_k, V);
                std::partial_sort(ref_topk.begin(), ref_topk.begin() + k_eff, ref_topk.end(), cmp);
                if (out_topk.size() < k_eff) {
                    row_ok = false;
                } else {
                    std::partial_sort(out_topk.begin(), out_topk.begin() + k_eff, out_topk.end(), cmp);
                    for (uint32_t i = 0u; i < k_eff; ++i) {
                        if (out_topk[i].second != ref_topk[i].second) {
                            /* Allow exact logit tie at the k-th boundary */
                            if (std::fabs(out_topk[i].first - ref_topk[k_eff - 1u].first) > 1e-5f) {
                                row_ok = false;
                                break;
                            }
                        }
                        const float diff = std::fabs(out_topk[i].first - ref_topk[i].first);
                        if (diff > res.max_abs_err) res.max_abs_err = diff;
                        if (diff >= 1e-5f) row_ok = false;
                    }
                }
            } else {
                float ref_max = -FLT_MAX;
                int32_t ref_arg = 0;
                for (uint32_t v = 0u; v < V; ++v) {
                    if (ref_row[v] > ref_max) { ref_max = ref_row[v]; ref_arg = static_cast<int32_t>(v); }
                }
                const float thr = ref_max + temperature * std::log(std::min(min_p, 1.0f));
                float out_max = -FLT_MAX;
                int32_t out_arg = -1;
                for (uint32_t v = 0u; v < V; ++v) {
                    if (std::isfinite(out_row[v])) {
                        const float diff = std::fabs(out_row[v] - ref_row[v]);
                        if (diff > res.max_abs_err) res.max_abs_err = diff;
                        if (diff >= 1e-5f) row_ok = false;
                        if (out_row[v] > out_max) { out_max = out_row[v]; out_arg = static_cast<int32_t>(v); }
                    } else if (ref_row[v] >= thr) {
                        row_ok = false;
                    }
                }
                if (out_arg != ref_arg) row_ok = false;
            }

            ++res.total_vecs;
            if (row_ok) ++res.exact_pass;
        }
        off += T;
    }

    Qwen4LmHeadAffQ4Stats stats{};
    TEST_ASSERT(qwen4_lm_head_affq4_read_stats(&st, &stats, stream), "read_stats failed");
    const uint64_t ok_rows = (stats.total_rows > stats.fallback_rows) ? (stats.total_rows - stats.fallback_rows) : 0ull;
    res.avg_surv     = (ok_rows > 0ull) ? (static_cast<double>(stats.total_survivors) / static_cast<double>(ok_rows)) : 0.0;
    res.fallback_pct = (stats.total_rows > 0ull) ? (100.0 * static_cast<double>(stats.fallback_rows) / static_cast<double>(stats.total_rows)) : 0.0;

    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_ref));
    return res;
}

/* Verify M5's original min_p > 0 direct API (allow_topk_no_minp == false) + CUDA Graph + overflow fallback. */
static void test_m5_regression_and_edge_cases(
    const Qwen4LmHeadAffQ4& st,
    const LoadedFp8LmHead& lm,
    const std::vector<float>& h_x_all,
    cudaStream_t stream)
{
    namespace sns = sparkles::sm121::lm_head_exact_stoch;
    const uint32_t V = lm.V;
    const uint32_t H = lm.H;
    const uint32_t T = 8u;

    /* 1. Direct M5 default API (min_p = 0.05, temp = 0.6, top_k = 0, allow_topk_no_minp = false) */
    TEST_ASSERT(sns::can_use_exact_stoch_screen(0.6f, 0.05f, 0u, false, false, false, false),
                "M5 can_use_exact_stoch_screen broken");
    TEST_ASSERT(!sns::can_use_exact_stoch_screen(0.6f, 0.0f, 20u, false, false, false, false),
                "M5 can_use_exact_stoch_screen should remain strict min_p > 0");
    TEST_ASSERT(sns::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 20u, false, false, false, false),
                "extended top_k=20 gate failed");
    TEST_ASSERT(sns::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 64u, false, false, false, false),
                "extended top_k=64 gate failed");
    TEST_ASSERT(!sns::can_use_exact_stoch_or_topk_screen(0.7f, 0.0f, 65u, false, false, false, false),
                "extended top_k=65 should be rejected");

    float* d_x = nullptr;
    float* d_ref = nullptr;
    sns::StochSampleParams* d_sp = nullptr;
    int32_t* d_tok = nullptr;
    uint32_t* d_fb = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(T) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, static_cast<size_t>(T) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sp, T * sizeof(sns::StochSampleParams)));
    CUDA_CHECK(cudaMalloc(&d_tok, T * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_fb, T * sizeof(uint32_t)));

    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_all.data(), static_cast<size_t>(T) * H * sizeof(float), cudaMemcpyHostToDevice, stream));
    std::vector<sns::StochSampleParams> h_sp(T);
    for (uint32_t b = 0u; b < T; ++b) {
        h_sp[b].temperature = 0.6f;
        h_sp[b].top_p       = 1.0f;
        h_sp[b].min_p       = 0.05f;
        h_sp[b].top_k       = 0u;
        h_sp[b].seed        = 0x123456789abcdef0ull + b;
        h_sp[b].counter     = 17ull + b;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_sp, h_sp.data(), T * sizeof(sns::StochSampleParams), cudaMemcpyHostToDevice, stream));

    sns::Q4Block64Weights q4w{};
    q4w.codes      = st.d_q4_codes;
    q4w.meta       = st.d_q4_meta;
    q4w.row_err_l2 = st.d_q4_row_err_l2;
    q4w.d_max_w_l2 = st.d_q4_max_w_l2;
    q4w.V          = V;
    q4w.H          = H;

    sns::Fp8RowWeightView vw{};
    vw.data         = lm.d_w_fp8;
    vw.row_scales   = lm.d_scales;
    vw.V            = V;
    vw.H            = H;
    vw.global_scale = 1.0f;

    sns::ExactStochWorkspace ws{};
    TEST_ASSERT(ws.bind(st.d_ws_buf, st.ws_bytes, static_cast<int>(st.max_T),
                        static_cast<int>(st.max_candidates), V, H), "ws.bind failed");
    sns::ExactStochOutput out{};
    out.token_id       = d_tok;
    out.fallback_flags = d_fb;

    CUDA_CHECK(sns::launch_lm_head_exact_stoch_sample(q4w, vw, d_x, d_sp, T, ws, out, stream));
    run_ref_fp8_logits(lm, d_x, d_ref, T, stream);

    std::vector<int32_t> h_tok(T);
    std::vector<uint32_t> h_fb(T);
    std::vector<float> h_ref(static_cast<size_t>(T) * V);
    CUDA_CHECK(cudaMemcpyAsync(h_tok.data(), d_tok, T * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_fb.data(), d_fb, T * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_ref.data(), d_ref, static_cast<size_t>(T) * V * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (uint32_t b = 0u; b < T; ++b) {
        if (h_fb[b] == 0u) {
            const int32_t ref_tok = host_m5_ref_sample_minp(
                h_ref.data() + static_cast<size_t>(b) * V, V, b,
                h_sp[b].temperature, h_sp[b].min_p, h_sp[b].seed, h_sp[b].counter);
            TEST_ASSERT(h_tok[b] == ref_tok,
                        "M5 regression mismatch row=%u got=%d ref=%d", b, h_tok[b], ref_tok);
        }
    }

    /* 2. Heterogeneous batch + CUDA Graph capture/replay test (top_k=20, top_k=64, min_p=0.05, top_k=1) */
    float* d_logits = nullptr;
    Qwen4AffQ4RowParams* d_qparams = nullptr;
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(T) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qparams, T * sizeof(Qwen4AffQ4RowParams)));
    std::vector<Qwen4AffQ4RowParams> h_qp(T);
    for (uint32_t b = 0u; b < T; ++b) {
        if ((b & 3u) == 0u)      { h_qp[b].temperature = 0.7f; h_qp[b].top_p = 0.95f; h_qp[b].min_p = 0.0f;  h_qp[b].top_k = 20u; }
        else if ((b & 3u) == 1u) { h_qp[b].temperature = 0.8f; h_qp[b].top_p = 0.95f; h_qp[b].min_p = 0.0f;  h_qp[b].top_k = 64u; }
        else if ((b & 3u) == 2u) { h_qp[b].temperature = 0.6f; h_qp[b].top_p = 1.0f;  h_qp[b].min_p = 0.05f; h_qp[b].top_k = 0u;  }
        else                     { h_qp[b].temperature = 0.5f; h_qp[b].top_p = 1.0f;  h_qp[b].min_p = 0.0f;  h_qp[b].top_k = 1u;  }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_qparams, h_qp.data(), T * sizeof(Qwen4AffQ4RowParams), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    TEST_ASSERT(qwen4_lm_head_affq4_launch(&st, d_x, d_qparams, T, d_logits, stream, d_fb, true),
                "CUDA Graph capture launch failed");
    CUDA_CHECK(cudaStreamEndCapture(stream, &graph));
    CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0u));
    CUDA_CHECK(cudaGraphLaunch(exec, stream));
    std::vector<float> h_gout(static_cast<size_t>(T) * V);
    CUDA_CHECK(cudaMemcpyAsync(h_gout.data(), d_logits, static_cast<size_t>(T) * V * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaGraphExecDestroy(exec));
    CUDA_CHECK(cudaGraphDestroy(graph));

    for (uint32_t b = 0u; b < T; ++b) {
        const float* ref_r = h_ref.data() + static_cast<size_t>(b) * V;
        const float* out_r = h_gout.data() + static_cast<size_t>(b) * V;
        float ref_max = -FLT_MAX, out_max = -FLT_MAX;
        int32_t ref_arg = -1, out_arg = -1;
        for (uint32_t v = 0u; v < V; ++v) {
            if (ref_r[v] > ref_max) { ref_max = ref_r[v]; ref_arg = static_cast<int32_t>(v); }
            if (std::isfinite(out_r[v])) {
                TEST_ASSERT(std::fabs(out_r[v] - ref_r[v]) < 1e-5f,
                            "Graph heterogeneous logit diff row=%u v=%u", b, v);
                if (out_r[v] > out_max) { out_max = out_r[v]; out_arg = static_cast<int32_t>(v); }
            }
        }
        TEST_ASSERT(out_arg == ref_arg, "Graph heterogeneous argmax mismatch row=%u", b);
    }

    /* 3. Forced overflow exact-fallback test (all-zero hidden vector => all V rows survive => exact fallback!) */
    CUDA_CHECK(cudaMemsetAsync(d_x, 0, H * sizeof(float), stream));
    TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(&st, d_x, 1u, 0.7f, 0.95f, 0.0f, 20u, d_logits, stream, d_fb, true),
                "forced overflow fallback launch failed");
    uint32_t h_fb0 = 0u;
    std::vector<float> h_zero_out(V);
    CUDA_CHECK(cudaMemcpyAsync(&h_fb0, d_fb, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(h_zero_out.data(), d_logits, V * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TEST_ASSERT((h_fb0 & sns::kFlagOverflow) != 0u, "expected overflow flag on all-zero vector, got 0x%x", h_fb0);
    for (uint32_t v = 0u; v < V; ++v) {
        TEST_ASSERT(std::isfinite(h_zero_out[v]) && std::fabs(h_zero_out[v]) < 1e-6f,
                    "fallback did not write exact 0.0 at v=%u (got %f)", v, h_zero_out[v]);
    }

    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_qparams));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_ref));
    CUDA_CHECK(cudaFree(d_sp));
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_fb));
    std::printf("[PASS] M5 min_p>0 bit-exact regression + heterogeneous CUDA Graph + forced overflow fallback\n");
}

static void benchmark_affq4_vs_fp8(
    const Qwen4LmHeadAffQ4& st,
    const LoadedFp8LmHead& lm,
    const std::vector<float>& h_x_all,
    cudaStream_t stream)
{
    const uint32_t V = lm.V;
    const uint32_t H = lm.H;
    const uint32_t Ts[4] = {1u, 8u, 16u, 24u};
    constexpr uint32_t kMaxT = 24u;
    constexpr int kWarmup = 5;
    constexpr int kIters  = 25;

    float* d_x = nullptr;
    float* d_logits = nullptr;
    float* d_splitk = nullptr;
    uint32_t* d_flags = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, static_cast<size_t>(kMaxT) * H * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, static_cast<size_t>(kMaxT) * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_splitk, static_cast<size_t>(kMaxT) * 16u * V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_flags, static_cast<size_t>(kMaxT) * V * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_flags, 0, static_cast<size_t>(kMaxT) * V * sizeof(uint32_t), stream));
    CUDA_CHECK(cudaMemcpyAsync(d_x, h_x_all.data(), static_cast<size_t>(kMaxT) * H * sizeof(float),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t ev0 = nullptr, ev1 = nullptr;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    std::printf("\n=== Latency Benchmark: AffQ4-b64 vs Full FP8_ROW lm_head (V=%u, H=%u) ===\n", V, H);
    std::printf("%-4s | %-12s | %-15s | %-15s | %-15s\n",
                "T", "Full FP8 ms", "AffQ4 top_k=20", "AffQ4 top_k=64", "AffQ4 min_p=0.05");
    std::printf("-----+--------------+-----------------+-----------------+-----------------\n");

    for (uint32_t T : Ts) {
        auto time_fp8 = [&]() -> float {
            for (int i = 0; i < kWarmup; ++i) {
                TEST_ASSERT(qwen4::launch_gemv_tuned(
                    Q4GB10_DTYPE_FP8_ROW, d_logits, lm.d_w_fp8, nullptr, lm.d_scales,
                    d_x, d_splitk, d_flags, T, V, H, H, stream), "launch_gemv_tuned failed");
            }
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                TEST_ASSERT(qwen4::launch_gemv_tuned(
                    Q4GB10_DTYPE_FP8_ROW, d_logits, lm.d_w_fp8, nullptr, lm.d_scales,
                    d_x, d_splitk, d_flags, T, V, H, H, stream), "launch_gemv_tuned failed");
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(kIters);
        };

        auto time_affq4 = [&](float temp, float min_p, uint32_t top_k) -> float {
            for (int i = 0; i < kWarmup; ++i) {
                TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(
                    &st, d_x, T, temp, 0.95f, min_p, top_k, d_logits, stream, nullptr, true), "bench affq4 failed");
            }
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) {
                TEST_ASSERT(qwen4_lm_head_affq4_launch_uniform(
                    &st, d_x, T, temp, 0.95f, min_p, top_k, d_logits, stream, nullptr, true), "bench affq4 failed");
            }
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
            return ms / static_cast<float>(kIters);
        };

        const float fp8_ms  = time_fp8();
        const float k20_ms  = time_affq4(0.7f, 0.0f,  20u);
        const float k64_ms  = time_affq4(0.8f, 0.0f,  64u);
        const float minp_ms = time_affq4(0.6f, 0.05f, 0u);
        std::printf("%-4u | %9.3f ms | %6.3f ms (%.2fx) | %6.3f ms (%.2fx) | %6.3f ms (%.2fx)\n",
                    T, fp8_ms,
                    k20_ms,  fp8_ms / k20_ms,
                    k64_ms,  fp8_ms / k64_ms,
                    minp_ms, fp8_ms / minp_ms);
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    CUDA_CHECK(cudaFree(d_x));
    CUDA_CHECK(cudaFree(d_logits));
    CUDA_CHECK(cudaFree(d_splitk));
    CUDA_CHECK(cudaFree(d_flags));
}

/* ============================================================================
 * Part 2 Unit Tests: SuffixMatch T=64 Big-Jump, Linear64 GPU Verify/GDN,
 *                    Startup Cost Probe, and 8-Bin EMA Calibration
 * ============================================================================ */

static void test_dflash2_suffix_bigjump_and_calibration(cudaStream_t stream) {
    /* 1. Strict gating boundary checks */
    TEST_ASSERT(qwen4::dflash2_suffix_bigjump_eligible(16, 48), "ml=16, cons=48 must be eligible");
    TEST_ASSERT(qwen4::dflash2_suffix_bigjump_eligible(32, 64), "ml=32, cons=64 must be eligible");
    TEST_ASSERT(!qwen4::dflash2_suffix_bigjump_eligible(15, 64), "ml=15 must NOT trigger big-jump");
    TEST_ASSERT(!qwen4::dflash2_suffix_bigjump_eligible(16, 47), "cons=47 must NOT trigger big-jump");
    TEST_ASSERT(!qwen4::dflash2_suffix_bigjump_eligible(15, 47), "ml=15, cons=47 must NOT trigger");

    sparkles::SuffixMatch sm{};
    sm.count = 64;
    sm.match_len = 16;
    sm.consensus_count = 48;
    TEST_ASSERT(qwen4::dflash2_suffix_select_draft_count(sm, 128u) == 48u, "cons=48 should cap at 48");

    sm.match_len = 24;
    sm.consensus_count = 64;
    /* Even with budget=128, MUST hard-cap at 63 drafts (T=64), skipping T=128! */
    TEST_ASSERT(qwen4::dflash2_suffix_select_draft_count(sm, 128u) == 63u, "must hard-cap at 63 drafts (T=64)");
    TEST_ASSERT(qwen4::dflash2_suffix_select_draft_count(sm, 128u, 31u, false) == 31u, "disabled bigjump must cap at 31");

    sm.match_len = 15;
    sm.consensus_count = 64;
    TEST_ASSERT(qwen4::dflash2_suffix_select_draft_count(sm, 128u) == 31u, "ml=15 must cap at <= 31");

    sm.match_len = 24;
    sm.consensus_count = 47;
    TEST_ASSERT(qwen4::dflash2_suffix_select_draft_count(sm, 128u) == 31u, "cons=47 must cap at <= 31");

    /* End-to-end SuffixIndex lookup_adaptive_bigjump test */
    sparkles::SuffixIndex idx;
    std::vector<int32_t> pattern(80u);
    for (uint32_t i = 0u; i < 80u; ++i) pattern[i] = 1000 + static_cast<int32_t>(i);
    /* History: [pattern(80)] + [separator(4)] + [first 16 tokens of pattern] -> match_len=16, continuation=64 */
    idx.append(0, pattern.data(), pattern.size());
    int32_t sep[4] = {9001, 9002, 9003, 9004};
    idx.append(80, sep, 4u);
    idx.append(84, pattern.data(), 16u);
    sparkles::SuffixMatch hit64 = qwen4::dflash2_suffix_lookup_adaptive_bigjump(idx, 128u);
    TEST_ASSERT(hit64.match_len == 16 && hit64.consensus_count >= 48 && hit64.count == 63,
                "expected T=64 big-jump hit (got ml=%d cons=%d cnt=%d)",
                hit64.match_len, hit64.consensus_count, hit64.count);
    for (int i = 0; i < 63; ++i) {
        TEST_ASSERT(hit64.tokens[i] == pattern[16 + i], "token mismatch at %d", i);
    }

    /* Short match_len=15 case -> must cap at <= 31! */
    sparkles::SuffixIndex idx15;
    idx15.append(0, pattern.data(), pattern.size());
    idx15.append(80, sep, 4u);
    idx15.append(84, pattern.data(), 15u);
    sparkles::SuffixMatch hit31 = qwen4::dflash2_suffix_lookup_adaptive_bigjump(idx15, 128u);
    TEST_ASSERT(hit31.match_len == 15 && hit31.count == 31,
                "expected ml=15 cap at 31 (got ml=%d cnt=%d)", hit31.match_len, hit31.count);

    /* 2. GPU test of launch_dflash2_eval_accept_linear64 (kd=63: full accept, mismatch at 45, EOS stop) */
    qwen4::DFlash2Linear64VerifyState h_vst64{};
    qwen4::DFlash2Linear64VerifyState* d_vst64 = nullptr;
    uint32_t* d_nacc = nullptr;
    CUDA_CHECK(cudaMalloc(&d_vst64, sizeof(h_vst64)));
    CUDA_CHECK(cudaMalloc(&d_nacc, sizeof(uint32_t)));

    h_vst64.vtoks[0] = 42;
    for (uint32_t i = 0u; i < 63u; ++i) {
        h_vst64.vtoks[i + 1u]  = 2000 + static_cast<int32_t>(i);
        h_vst64.ver_argmax[i]  = 2000 + static_cast<int32_t>(i);
    }
    h_vst64.ver_argmax[63] = 7777;
    h_vst64.spec_stop_tok  = -1;
    CUDA_CHECK(cudaMemcpyAsync(d_vst64, &h_vst64, sizeof(h_vst64), cudaMemcpyHostToDevice, stream));
    qwen4::launch_dflash2_eval_accept_linear64(d_vst64, d_nacc, 63u, stream, 9999, -1);
    CUDA_CHECK(cudaMemcpyAsync(&h_vst64, d_vst64, sizeof(h_vst64), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TEST_ASSERT(h_vst64.n_acc == 63u && h_vst64.bonus_tok == 7777,
                "linear64 full accept failed (n_acc=%u bonus=%d)", h_vst64.n_acc, h_vst64.bonus_tok);

    h_vst64.ver_argmax[45] = 8888; /* mismatch at slot 45 */
    CUDA_CHECK(cudaMemcpyAsync(d_vst64, &h_vst64, sizeof(h_vst64), cudaMemcpyHostToDevice, stream));
    qwen4::launch_dflash2_eval_accept_linear64(d_vst64, d_nacc, 63u, stream, 9999, -1);
    CUDA_CHECK(cudaMemcpyAsync(&h_vst64, d_vst64, sizeof(h_vst64), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TEST_ASSERT(h_vst64.n_acc == 45u && h_vst64.bonus_tok == 8888,
                "linear64 partial accept failed (n_acc=%u bonus=%d)", h_vst64.n_acc, h_vst64.bonus_tok);

    /* 3. GPU parity of launch_dflash2_gdn_scan_verify_linear64 + commit_recovery (T=64, Dl=128) */
    const uint32_t T64 = 64u, Hk = 2u, Hv = 4u, Dl = 128u;
    const uint32_t C = (2u * Hk + Hv) * Dl;
    const size_t state_elems = static_cast<size_t>(Hv) * Dl * Dl;
    std::vector<float> h_state0(state_elems), h_qkv(static_cast<size_t>(T64) * C);
    std::vector<float> h_ga(static_cast<size_t>(T64) * Hv), h_gb(static_cast<size_t>(T64) * Hv);
    uint64_t rng = 0x999111222333ull;
    for (float& v : h_state0) v = rand_norm_host(rng) * 0.05f;
    for (float& v : h_qkv)    v = rand_norm_host(rng) * 0.10f;
    for (float& v : h_ga)     v = 0.85f + 0.1f * std::fabs(rand_norm_host(rng) * 0.2f);
    for (float& v : h_gb)     v = 0.05f + 0.05f * std::fabs(rand_norm_host(rng) * 0.2f);

    /* CPU reference for 50 accepted steps (n_acc = 49 -> n_commit = 50) */
    const uint32_t n_acc_test = 49u;
    std::vector<float> ref_state = h_state0;
    std::vector<float> ref_out(static_cast<size_t>(T64) * Hv * Dl, 0.0f);
    for (uint32_t t = 0u; t < T64; ++t) {
        for (uint32_t h = 0u; h < Hv; ++h) {
            const uint32_t kh = h % Hk;
            const float decay = h_ga[t * Hv + h];
            const float beta  = h_gb[t * Hv + h];
            const float* q = h_qkv.data() + t * C + kh * Dl;
            const float* k = h_qkv.data() + t * C + Hk * Dl + kh * Dl;
            const float* v = h_qkv.data() + t * C + 2u * Hk * Dl + h * Dl;
            for (uint32_t dv = 0u; dv < Dl; ++dv) {
                float* srow = ref_state.data() + (static_cast<size_t>(h) * Dl + dv) * Dl;
                float u = 0.0f;
                for (uint32_t dk = 0u; dk < Dl; ++dk) {
                    const float sd = srow[dk] * decay;
                    u += sd * k[dk];
                    if (t <= n_acc_test) srow[dk] = sd;
                }
                const float delta = (v[dv] - u) * beta;
                float o = 0.0f;
                for (uint32_t dk = 0u; dk < Dl; ++dk) {
                    const float ns = (t <= n_acc_test ? srow[dk] : (srow[dk] * decay)) + k[dk] * delta;
                    if (t <= n_acc_test) srow[dk] = ns;
                    o += ns * q[dk];
                }
                if (t <= n_acc_test) ref_out[(t * Hv + h) * Dl + dv] = o;
            }
        }
    }

    float *d_state = nullptr, *d_qkv = nullptr, *d_ga = nullptr, *d_gb = nullptr, *d_out = nullptr;
    float *d_rdel = nullptr, *d_rk = nullptr, *d_rdec = nullptr;
    void** d_sptr = nullptr;
    uint8_t* d_vt = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, state_elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qkv, h_qkv.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, static_cast<size_t>(T64) * Hv * Dl * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rdel, static_cast<size_t>(T64) * Hv * Dl * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rk, static_cast<size_t>(T64) * Hk * Dl * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rdec, static_cast<size_t>(T64) * Hv * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_sptr, sizeof(void*)));
    CUDA_CHECK(cudaMalloc(&d_vt, sizeof(uint8_t)));

    void* h_sptr = d_state;
    uint8_t h_vt = 1u;
    CUDA_CHECK(cudaMemcpyAsync(d_state, h_state0.data(), state_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_qkv, h_qkv.data(), h_qkv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_sptr, &h_sptr, sizeof(void*), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_vt, &h_vt, sizeof(uint8_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_nacc, &n_acc_test, sizeof(uint32_t), cudaMemcpyHostToDevice, stream));

    TEST_ASSERT(qwen4::launch_dflash2_gdn_scan_verify_linear64(
                    d_out, d_state, d_qkv, d_ga, d_gb, d_rdel, d_rk, d_rdec,
                    T64, Hk, Hv, Dl, /*vhead_tiled=*/true, stream, /*state_bf16=*/false),
                "gdn_scan_verify_linear64 failed");
    TEST_ASSERT(qwen4::launch_dflash2_gdn_commit_recovery(
                    d_sptr, d_vt, d_rdel, d_rk, d_rdec, d_nacc, 1u, Hk, Hv, Dl,
                    stream, /*state_bf16=*/false, qwen4::DFLASH2_SUFFIX_BIGJUMP_MAX_T),
                "gdn_commit_recovery rec_stride=64 failed");

    std::vector<float> got_state(state_elems);
    std::vector<float> got_out(static_cast<size_t>(T64) * Hv * Dl);
    CUDA_CHECK(cudaMemcpyAsync(got_state.data(), d_state, state_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(got_out.data(), d_out, got_out.size() * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    float max_st_err = 0.0f, max_o_err = 0.0f;
    for (size_t i = 0u; i < state_elems; ++i) {
        max_st_err = std::max(max_st_err, std::fabs(got_state[i] - ref_state[i]));
    }
    for (size_t i = 0u; i < (n_acc_test + 1u) * Hv * Dl; ++i) {
        max_o_err = std::max(max_o_err, std::fabs(got_out[i] - ref_out[i]));
    }
    TEST_ASSERT(max_st_err < 1e-4f && max_o_err < 1e-4f,
                "linear64 GDN parity error: state=%.3e out=%.3e", max_st_err, max_o_err);

    /* 4. Startup verify_cost_ms(T) probe helper test */
    qwen4::DFlash2VerifyCostTable tbl{};
    qwen4::dflash2_verify_cost_table_init_defaults(&tbl);
    TEST_ASSERT(tbl.probed_mask == 0u, "unprobed mask must be 0");
    TEST_ASSERT(std::fabs(qwen4::dflash2_verify_cost_ms(&tbl, 1u, true) - 12.20f) < 1e-3f, "default T=1 BF16 mismatch");
    TEST_ASSERT(std::fabs(qwen4::dflash2_verify_cost_ms(&tbl, 32u, true) - 61.00f) < 1e-3f, "default T=32 BF16 mismatch");
    TEST_ASSERT(qwen4::dflash2_verify_cost_ms(&tbl, 64u, true) > 100.0f, "default T=64 BF16 should exceed 100ms");

    struct ProbeCtx { uint32_t calls = 0u; } pctx{};
    auto mock_probe = [](uint32_t T, cudaStream_t st, void* ctx) -> bool {
        auto* c = reinterpret_cast<ProbeCtx*>(ctx);
        ++c->calls;
        (void)T;
        (void)st;
        return true;
    };
    TEST_ASSERT(qwen4::dflash2_probe_verify_cost_table(&tbl, true, mock_probe, &pctx, stream, 50.0f),
                "probe_verify_cost_table failed");
    TEST_ASSERT((tbl.probed_mask & 2u) != 0u && pctx.calls >= 2u, "probe did not execute");
    for (uint32_t T = 2u; T <= 64u; ++T) {
        TEST_ASSERT(qwen4::dflash2_verify_cost_ms(&tbl, T, true) >= qwen4::dflash2_verify_cost_ms(&tbl, T - 1u, true) - 1e-5f,
                    "probed cost curve not monotone at T=%u", T);
    }
    TEST_ASSERT(qwen4::dflash2_set_verify_cost_table(nullptr, &tbl, stream), "set_verify_cost_table failed");
    TEST_ASSERT(qwen4::dflash2_reset_verify_cost_table(stream), "reset_verify_cost_table failed");

    /* 5. 8-bin EMA confidence calibration unit tests */
    if (!std::getenv("SPARKLES_DF2_CAL8")) {
        TEST_ASSERT(!qwen4::dflash2_cal8_enabled(), "SPARKLES_DF2_CAL8 must default to 0 (off)");
    }
    qwen4::DFlash2Cal8State cal{};
    qwen4::dflash2_cal8_init(&cal);
    TEST_ASSERT(qwen4::dflash2_cal8_bin(-0.5f) == 0u && qwen4::dflash2_cal8_bin(0.0f) == 0u &&
                qwen4::dflash2_cal8_bin(0.124f) == 0u && qwen4::dflash2_cal8_bin(0.125f) == 1u &&
                qwen4::dflash2_cal8_bin(0.50f) == 4u && qwen4::dflash2_cal8_bin(0.999f) == 7u &&
                qwen4::dflash2_cal8_bin(1.5f) == 7u && qwen4::dflash2_cal8_bin(NAN) == 0u,
                "cal8 bin mapping failed");
    for (uint32_t b = 0u; b < qwen4::DFLASH2_CAL8_BINS; ++b) {
        TEST_ASSERT(std::fabs(cal.mult[b] - 1.0f) < 1e-6f, "init mult[%u] != 1.0", b);
    }
    /* Overconfident bin 4 (pred=0.55, actual accept=0.35) -> mult[4] adapts downward cleanly */
    for (int i = 0; i < 60; ++i) {
        qwen4::dflash2_cal8_observe(&cal, 0.55f, (i % 100 < 35) ? 1.0f : 0.0f);
    }
    TEST_ASSERT(cal.mult[4] < 0.85f && cal.mult[4] >= cal.min_mult,
                "overconfident bin 4 failed to adapt down (mult=%.3f)", cal.mult[4]);
    TEST_ASSERT(std::fabs(cal.mult[7] - 1.0f) < 1e-6f, "unobserved bin 7 must stay 1.0");
    /* Well-calibrated bin 7 (pred=0.95, actual accept=0.95) -> stays near 1.0 */
    for (int i = 0; i < 60; ++i) {
        qwen4::dflash2_cal8_observe(&cal, 0.95f, (i % 20 == 0) ? 0.0f : 1.0f);
    }
    TEST_ASSERT(std::fabs(cal.mult[7] - 1.0f) < 0.05f,
                "well-calibrated bin 7 drifted (mult=%.3f)", cal.mult[7]);
    /* Round observation with right-censoring protection */
    const uint32_t c_before = cal.count[2];
    const float slot_p[4] = {0.92f, 0.56f, 0.30f, 0.30f}; /* reject at slot 1 => slot 2,3 NOT observed! */
    qwen4::dflash2_cal8_observe_round(&cal, slot_p, 4u, 1u);
    TEST_ASSERT(cal.count[2] == c_before, "right-censored slots after rejection must not be observed!");
    TEST_ASSERT(qwen4::dflash2_set_cal8_multipliers(nullptr, &cal, stream), "set_cal8_multipliers failed");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    CUDA_CHECK(cudaFree(d_vst64));
    CUDA_CHECK(cudaFree(d_nacc));
    CUDA_CHECK(cudaFree(d_state));
    CUDA_CHECK(cudaFree(d_qkv));
    CUDA_CHECK(cudaFree(d_ga));
    CUDA_CHECK(cudaFree(d_gb));
    CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_rdel));
    CUDA_CHECK(cudaFree(d_rk));
    CUDA_CHECK(cudaFree(d_rdec));
    CUDA_CHECK(cudaFree(d_sptr));
    CUDA_CHECK(cudaFree(d_vt));

    std::printf("[PASS] DFlash2 T=64 suffix big-jump gating + linear64 accept/GDN (err=%.2e) + probe + cal8\n",
                std::max(max_st_err, max_o_err));
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    const char* model_path = nullptr;
    bool sanitizer_mode = false;
    bool no_bench = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--model") == 0 && i + 1 < argc) {
            model_path = argv[++i];
        } else if (std::strcmp(argv[i], "--sanitizer") == 0) {
            sanitizer_mode = true;
            no_bench = true;
        } else if (std::strcmp(argv[i], "--no-bench") == 0) {
            no_bench = true;
        }
    }

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    /* Part 2 unit tests (fast on GPU & CPU) */
    test_dflash2_suffix_bigjump_and_calibration(stream);

    /* Part 1 AffQ4-b64 parity & benchmark */
    LoadedFp8LmHead lm{};
    if (model_path && !sanitizer_mode) {
        std::printf("Loading real FP8_ROW lm_head.weight from %s ...\n", model_path);
        TEST_ASSERT(load_fp8_lm_head_from_q4gb10(model_path, lm), "failed loading model lm_head");
    } else {
        const uint32_t V_syn = sanitizer_mode ? 4096u : 248320u;
        const uint32_t H_syn = 2048u;
        std::printf("Building synthetic FP8_ROW lm_head (%u x %u, sanitizer=%d) ...\n",
                    V_syn, H_syn, sanitizer_mode ? 1 : 0);
        build_synthetic_fp8_lm_head(V_syn, H_syn, lm);
    }

    Qwen4LmHeadAffQ4 aff{};
    const uint32_t max_cands = sanitizer_mode ? 1024u : 16384u;
    const auto t0 = std::chrono::steady_clock::now();
    TEST_ASSERT(qwen4_lm_head_affq4_init_fp8(&aff, lm.d_w_fp8, lm.d_scales, lm.V, lm.H,
                                             1.0f, 32u, max_cands, stream),
                "qwen4_lm_head_affq4_init_fp8 failed");
    const double init_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[INFO] AffQ4-b64 init (%s V=%u H=%u): %.2f ms | table=%.2f MiB | total=%.2f MiB\n",
                lm.from_file ? "REAL-FP8" : "SYNTH-FP8", lm.V, lm.H, init_ms,
                static_cast<double>(aff.table_bytes) / (1024.0 * 1024.0),
                static_cast<double>(aff.allocated_bytes) / (1024.0 * 1024.0));
    if (!sanitizer_mode) {
        TEST_ASSERT(init_ms < 200.0, "init time %.2f ms exceeded 200 ms budget", init_ms);
    }

    const uint32_t num_vecs = sanitizer_mode ? 24u : 512u;
    std::vector<float> h_x;
    generate_realistic_hidden_vectors(lm, num_vecs, h_x);

    /* Mode (a): top_k=20, min_p=0.0 */
    const ModeCheckResult r_k20 = verify_affq4_mode(aff, lm, h_x, num_vecs, 0.7f, 0.95f, 0.0f, 20u, stream);
    std::printf("[PASS] Mode (a) top_k=20, min_p=0.0 : %u/%u exact | max_abs=%.2e | avg_surv=%.1f | fb=%.2f%%\n",
                r_k20.exact_pass, r_k20.total_vecs, r_k20.max_abs_err, r_k20.avg_surv, r_k20.fallback_pct);
    TEST_ASSERT(r_k20.exact_pass == r_k20.total_vecs, "Mode (a) parity failure!");

    /* Mode (b): top_k=64, min_p=0.0 */
    const ModeCheckResult r_k64 = verify_affq4_mode(aff, lm, h_x, num_vecs, 0.8f, 0.95f, 0.0f, 64u, stream);
    std::printf("[PASS] Mode (b) top_k=64, min_p=0.0 : %u/%u exact | max_abs=%.2e | avg_surv=%.1f | fb=%.2f%%\n",
                r_k64.exact_pass, r_k64.total_vecs, r_k64.max_abs_err, r_k64.avg_surv, r_k64.fallback_pct);
    TEST_ASSERT(r_k64.exact_pass == r_k64.total_vecs, "Mode (b) parity failure!");

    /* Mode (c): top_k=0, min_p=0.05 (M5 regression check) */
    const ModeCheckResult r_mp = verify_affq4_mode(aff, lm, h_x, num_vecs, 0.6f, 1.0f, 0.05f, 0u, stream);
    std::printf("[PASS] Mode (c) top_k=0,  min_p=0.05: %u/%u exact | max_abs=%.2e | avg_surv=%.1f | fb=%.2f%%\n",
                r_mp.exact_pass, r_mp.total_vecs, r_mp.max_abs_err, r_mp.avg_surv, r_mp.fallback_pct);
    TEST_ASSERT(r_mp.exact_pass == r_mp.total_vecs, "Mode (c) parity failure!");

    /* Direct M5 bit-exact regression + CUDA Graph + overflow fallback */
    test_m5_regression_and_edge_cases(aff, lm, h_x, stream);

    if (!no_bench) {
        benchmark_affq4_vs_fp8(aff, lm, h_x, stream);
    }

    qwen4_lm_head_affq4_free(&aff);
    lm.free_gpu();
    CUDA_CHECK(cudaStreamDestroy(stream));
    std::printf("\nALL SPRINT 29C UNIT, PARITY & REGRESSION CHECKS PASSED!\n");
    return 0;
}
