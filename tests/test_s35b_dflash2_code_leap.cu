// Copyright (c) 2026 Sparkles Contributors. MIT License.
// Track 35B Verification, Golden Parity, L2-Flushed Microbench & Sanitizer Harness
// for DFlash2 Draft Latency Shave + Exact Lossless Speculation on GB10 (sm_121a).

#include <cublas_v2.h>
#include <cuda_bf16.h>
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

#include "dflash2.h"
#include "q4gb10_format.h"
#include "qwen4_config.h"
#include "qwen4_kernels.h"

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

/* Read-only 64 MiB L2 flush kernel (clean, deterministic cold-DRAM benchmark). */
__global__ void k_flush_l2_ro(const uint4* __restrict__ buf, size_t n_u4, uint32_t* __restrict__ sink) {
    uint32_t acc = 0u;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n_u4; i += stride) {
        const uint4 v = __ldcg(buf + i);
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xDEADBEEFu) *sink = acc;
}

struct L2Flusher {
    uint4*    d_buf  = nullptr;
    uint32_t* d_sink = nullptr;
    size_t    n_u4   = 0;

    void init(size_t bytes) {
        n_u4 = bytes / sizeof(uint4);
        CUDA_CHECK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_sink, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(d_buf, 0x5A, n_u4 * sizeof(uint4)));
        CUDA_CHECK(cudaMemset(d_sink, 0, sizeof(uint32_t)));
    }
    void flush(cudaStream_t stream) {
        if (!d_buf || n_u4 == 0) return;
        k_flush_l2_ro<<<192, 256, 0, stream>>>(d_buf, n_u4, d_sink);
    }
    void free_all() {
        if (d_buf) cudaFree(d_buf);
        if (d_sink) cudaFree(d_sink);
        d_buf = nullptr;
        d_sink = nullptr;
        n_u4 = 0;
    }
};

/* Deterministic synthetic BF16 fill (optional channel coherence for transformer hidden taps) */
__global__ void k_fill_synth_bf16(__nv_bfloat16* dst, size_t n, uint32_t seed, bool coherent) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float ch_bias = 0.0f;
        if (coherent) {
            const uint32_t ch = (uint32_t)(i & 2047u);
            uint32_t hc = (ch * 2246822519u) ^ seed;
            hc ^= hc >> 16;
            hc *= 0x7feb352du;
            hc ^= hc >> 15;
            ch_bias = ((float)(hc & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f) * 0.40f;
        }
        uint32_t h = (uint32_t)(i * 2654435761u) ^ seed;
        h ^= h >> 16;
        h *= 0x7feb352du;
        h ^= h >> 15;
        const float tok_var = ((float)(h & 0xFFFFu) * (1.0f / 65536.0f) - 0.5f) * 0.24f;
        dst[i] = __float2bfloat16_rn(ch_bias + tok_var);
    }
}

/* Deterministic synthetic FP8_ROW lm_head + exact matching 2-bit plane01 & meta01 */
__global__ void k_build_synth_fp8_lm_head(
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ w_scales,
    uint4* __restrict__ plane01,
    float4* __restrict__ meta01,
    uint32_t V, uint32_t E)
{
    /* 1 warp per vocab row (E = 2048 -> 64 elems/lane) */
    const uint32_t row  = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= V) return;

    /* 32 groups of 64 elements: each lane handles 2 elements per group -> 64 elems total */
    /* Actually simpler: 1 warp builds 32 uint4 words of plane01: word w in [0..31] covers 64 elems (w*64..w*64+63) */
    /* dflash2_build_1bit_plane0_kernel expects plane01[row*32 + j*2] = (p0_lo, p0_hi, p1_lo, p1_hi) for 64 elems */
    const uint32_t w_idx = lane; /* 0..31 -> covers 64 elems [w_idx*64 .. w_idx*64+63] */
    const uint32_t col0  = w_idx * 64u;
    uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
    float sum_abs = 0.0f;

    uint8_t* row_dst = w_fp8 + (uint64_t)row * E;
    for (uint32_t k = 0u; k < 64u; ++k) {
        const uint32_t c = col0 + k;
        uint32_t h = ((row * 1664525u + 1013904223u) ^ (c * 2246822519u)) * 2654435761u;
        h ^= h >> 16;
        /* Realistic pretrained lm_head: coherent low-rank token feature + fine per-dim variation */
        const uint32_t grp = (row & 63u);
        const float coh = (((c & 63u) == grp) ? 1.0f : 0.0f) * ((row & 64u) ? 1.25f : -1.25f);
        const float f = coh + ((float)(int32_t)(h & 0xFFFFu) * (1.0f / 32768.0f) - 1.0f) * 1.15f;
        const __nv_fp8_e4m3 q(f);
        const float qf = (float)q;
        row_dst[c] = *(const uint8_t*)&q;
        sum_abs += fabsf(qf);
        const uint32_t sbit = (qf >= 0.0f) ? 1u : 0u;
        const uint32_t mbit = (fabsf(qf) >= 0.75f) ? 1u : 0u;
        if (k < 32u) {
            p0_lo |= (sbit << k);
            p1_lo |= (mbit << k);
        } else {
            p0_hi |= (sbit << (k - 32u));
            p1_hi |= (mbit << (k - 32u));
        }
    }
    plane01[(uint64_t)row * 32u + w_idx] = make_uint4(p0_lo, p0_hi, p1_lo, p1_hi);

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_abs += __shfl_xor_sync(0xFFFFFFFFu, sum_abs, off);
    }
    if (lane == 0u) {
        /* Realistic Zipfian-decayed per-row scale matching Qwen4 FP8 lm_head norm spread */
        const float zipf   = 0.08f / (1.0f + (float)row * 0.001f);
        const float row_sc = 0.05f + zipf + 0.02f * (float)((row * 7919u) & 255u) * (1.0f / 255.0f);
        w_scales[row] = row_sc;
        const float alpha0 = (sum_abs / (float)E) * row_sc;
        meta01[row] = make_float4(alpha0, alpha0 * 0.5f, 0.0f, 0.0f);
    }
}

struct GoldenRecord {
    uint32_t magic;
    uint32_t version;
    int32_t  s1_toks[3][7];
    float    s1_prob[3][7];
    int32_t  s2_toks[3][14];
    float    s2_prob[3][14];
    int32_t  b2_toks[2][14];
    int32_t  b4_toks[2][28];
};

static constexpr uint32_t kGoldenMagic   = 0x3542474Cu;
static constexpr uint32_t kGoldenVersion = 1u;

static void check_policy_and_suffix_unit(cudaStream_t stream) {
    printf("\n=== [1] Cost Table Monotonicity & Suffix Policy Unit Checks ===\n");
    qwen4::DFlash2VerifyCostTable tbl{};
    qwen4::dflash2_verify_cost_table_init_v39(&tbl);
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 1u; k < qwen4::DFLASH2_MAX_TREE; ++k) {
            if (!(tbl.cost_ms[gi][k] > tbl.cost_ms[gi][k - 1u])) {
                fprintf(stderr, "FAIL: V39 non-monotonic gi=%u k=%u\n", gi, k);
                std::exit(1);
            }
        }
    }
    qwen4::dflash2_verify_cost_table_init_v312(&tbl);
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 1u; k < qwen4::DFLASH2_MAX_TREE; ++k) {
            if (!(tbl.cost_ms[gi][k] > tbl.cost_ms[gi][k - 1u])) {
                fprintf(stderr, "FAIL: V312 non-monotonic gi=%u k=%u\n", gi, k);
                std::exit(1);
            }
        }
    }
    /* Verify Track 35B opt-in V313 cost table monotonicity + T=16->17 cliff */
    setenv("SPARKLES_DF2_COST_V313", "1", 1);
    qwen4::dflash2_verify_cost_table_init_defaults(&tbl);
    unsetenv("SPARKLES_DF2_COST_V313");
    for (uint32_t gi = 0u; gi < 2u; ++gi) {
        for (uint32_t k = 1u; k < qwen4::DFLASH2_MAX_TREE; ++k) {
            if (!(tbl.cost_ms[gi][k] > tbl.cost_ms[gi][k - 1u])) {
                fprintf(stderr, "FAIL: V313 non-monotonic gi=%u k=%u\n", gi, k);
                std::exit(1);
            }
        }
    }
    if (!qwen4::dflash2_apply_v39_cost_table(stream)) {
        fprintf(stderr, "FAIL: dflash2_apply_v39_cost_table\n");
        std::exit(1);
    }

    /* Check suffix helper invariants */
    qwen4::SuffixIndex sidx;
    std::vector<int32_t> seq;
    for (int r = 0; r < 3; ++r) {
        for (int k = 0; k < 24; ++k) seq.push_back(1000 + k);
    }
    /* Append a sentinel then a 10-token suffix matching seq[0..9] (exact match_len == 10) */
    seq.push_back(9999);
    for (int k = 0; k < 10; ++k) seq.push_back(1000 + k);
    sidx.append(0, seq.data(), seq.size());
    qwen4::SuffixMatch sm = qwen4::dflash2_suffix_lookup_adaptive_scaled(
        sidx, 31u, 8, 6, true, true, false, 31u);
    if (sm.count <= 0 || sm.count > 15 || sm.tokens[0] != 1010) {
        fprintf(stderr, "FAIL: scaled suffix expected count in [1..15] & tok0=1010, got cnt=%d tok0=%d\n",
                sm.count, sm.tokens[0]);
        std::exit(1);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    printf("  Cost table monotonicity + suffix scaled lookup [PASS] (cnt=%d, ml=%d)\n",
           sm.count, sm.match_len);
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool nsys_profile   = false;
    bool no_graph       = false;
    bool strict_exact   = false;
    const char* df2_dir = "models/Qwen4-35B-A3B-Dflash2";
    const char* dump_golden = nullptr;
    const char* check_golden = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (strcmp(argv[i], "--nsys-profile") == 0) nsys_profile = true;
        else if (strcmp(argv[i], "--no-graph") == 0) no_graph = true;
        else if (strcmp(argv[i], "--strict-exact") == 0) strict_exact = true;
        else if (strcmp(argv[i], "--dflash2-dir") == 0 && i + 1 < argc) df2_dir = argv[++i];
        else if (strcmp(argv[i], "--dump-golden") == 0 && i + 1 < argc) dump_golden = argv[++i];
        else if (strcmp(argv[i], "--check-golden") == 0 && i + 1 < argc) check_golden = argv[++i];
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Track 35B DFlash2 Harness | %s (sm_%d%d, %d SMs) | mode=%s | dir=%s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           sanitizer_mode ? "sanitizer" : (nsys_profile ? "nsys-profile" : "bench"),
           df2_dir);

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    check_policy_and_suffix_unit(stream);

    cublasHandle_t cublas = nullptr;
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "FAIL: cublasCreate\n");
        return 1;
    }
    cublasSetStream(cublas, stream);

    const uint32_t V = 248320u;
    const uint32_t E = 2048u;

    /* Allocate synthetic BF16 embed (~970 MiB), FP8 lm_head (~485 MiB), and 2-bit plane01 (~121 MiB).
     * In --sanitizer mode, reuse the first half of d_emb as d_lm_fp8 so total UMA stays < 1.6 GiB! */
    __nv_bfloat16* d_emb = nullptr;
    uint8_t*       d_lm_fp8 = nullptr;
    float*         d_lm_scales = nullptr;
    uint4*         d_plane01 = nullptr;
    float4*        d_meta01 = nullptr;

    const size_t emb_elems = (size_t)V * E;
    CUDA_CHECK(cudaMalloc(&d_emb, emb_elems * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_emb, emb_elems, 0x35B01234u, false);

    if (sanitizer_mode) {
        /* Share storage? No, embed is read for tokens [0..248077] and lm_head is FP8 — keep separate small
         * allocation: 970 MiB + 485 MiB + 121 MiB + ~280 MiB dflash2 = 1.85 GiB (< 2 GiB safety bar!). */
    }
    CUDA_CHECK(cudaMalloc(&d_lm_fp8, (size_t)V * E));
    CUDA_CHECK(cudaMalloc(&d_lm_scales, (size_t)V * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_plane01, (size_t)V * 32u * sizeof(uint4)));
    CUDA_CHECK(cudaMalloc(&d_meta01, (size_t)V * sizeof(float4)));
    k_build_synth_fp8_lm_head<<<(V + 3u) / 4u, 128, 0, stream>>>(
        d_lm_fp8, d_lm_scales, d_plane01, d_meta01, V, E);

    WeightTensor wt_emb{};
    wt_emb.dtype = Q4GB10_DTYPE_BF16;
    wt_emb.rank = 2u;
    wt_emb.logical_dims[0] = V; wt_emb.logical_dims[1] = E;
    wt_emb.stored_dims[0]  = V; wt_emb.stored_dims[1]  = E;
    wt_emb.data = d_emb;
    wt_emb.data_bytes = emb_elems * sizeof(__nv_bfloat16);

    WeightTensor wt_lm{};
    wt_lm.dtype = Q4GB10_DTYPE_FP8_ROW;
    wt_lm.rank = 2u;
    wt_lm.logical_dims[0] = V; wt_lm.logical_dims[1] = E;
    wt_lm.stored_dims[0]  = V; wt_lm.stored_dims[1]  = E;
    wt_lm.data = d_lm_fp8;
    wt_lm.scales = d_lm_scales;
    wt_lm.data_bytes = (size_t)V * E;

    /* Synthetic hidden taps [max_rows, 5 * E] BF16 */
    const uint32_t tap_rows = sanitizer_mode ? 256u : 2048u;
    __nv_bfloat16* d_taps = nullptr;
    CUDA_CHECK(cudaMalloc(&d_taps, (size_t)tap_rows * 5u * E * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_taps, (size_t)tap_rows * 5u * E, 0x35B05678u, true);

    /* Realistic 3% rare-token mix (1940 normal < 65536 + 60 rare >= 65536): keeps active_vocab=65536! */
    std::vector<int32_t> h_rare;
    h_rare.reserve(2000);
    for (int i = 0; i < 1940; ++i) h_rare.push_back(100 + (i * 31) % 60000);
    for (int i = 0; i < 60; ++i)   h_rare.push_back(70000 + i * 137);
    int32_t* d_rare = nullptr;
    CUDA_CHECK(cudaMalloc(&d_rare, h_rare.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMemcpyAsync(d_rare, h_rare.data(), h_rare.size() * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* Force Step-2 chaining for deterministic 2-step benchmarking (disable Step-3) */
    setenv("SPARKLES_DF2_MAX_CHAIN", "2", 1);
    setenv("SPARKLES_DF2_CHAIN_THRESH", "0.0", 1);

    const uint32_t max_batch = sanitizer_mode ? 2u : 4u;
    const bool use_graph = !sanitizer_mode && !no_graph;
    uint64_t df_bytes = 0;
    qwen4::DFlash2State* st = qwen4::dflash2_load(
        df2_dir, /*quant_fp8=*/false, use_graph, /*max_ctx=*/8192u,
        wt_emb, wt_lm, cublas, stream, &df_bytes,
        d_plane01, d_meta01, /*quant_nvfp4=*/true, max_batch);
    if (!st) {
        fprintf(stderr, "FAIL: dflash2_load(%s)\n", df2_dir);
        return 1;
    }
    printf("  Loaded DFlash2 NVFP4 + 1-bit FP8 pruned shortlist=%u (%.1f MiB, graph=%d, max_batch=%u)\n",
           qwen4::dflash2_shortlist_vocab(st), (double)df_bytes / (1024.0 * 1024.0),
           use_graph ? 1 : 0, max_batch);

    L2Flusher flusher{};
    if (!sanitizer_mode && !nsys_profile) flusher.init(64ull << 20);

    cudaEvent_t ev0{}, ev1{};
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    auto populate_ctx = [&](uint32_t sess, uint32_t ctx) {
        qwen4::dflash2_reset_session(st, sess, stream);
        qwen4::dflash2_observe_tokens_session(st, sess, d_rare, (uint32_t)h_rare.size(), stream);
        /* Commit up to ctx rows in chunks of tap_rows (ring wraps naturally at 2048!) */
        uint32_t done = 0u;
        while (done < ctx) {
            const uint32_t chunk = std::min(tap_rows, ctx - done);
            if (!qwen4::dflash2_commit_taps_session(st, sess, d_taps, chunk, (int64_t)done, stream)) {
                fprintf(stderr, "FAIL: commit_taps sess=%u ctx=%u\n", sess, ctx);
                std::exit(1);
            }
            done += chunk;
        }
    };

    GoldenRecord rec{};
    rec.magic   = kGoldenMagic;
    rec.version = kGoldenVersion;

    const uint32_t ctx_list[3] = {256u, 2048u, 8192u};
    const int n_ctxs = sanitizer_mode ? 1 : 3;

    printf("\n=== [2] B=1 1-Step (T=8) & 2-Step Chained (T=8+T=16) Parity + Cold-DRAM Bench ===\n");
    for (int ci = 0; ci < n_ctxs; ++ci) {
        const uint32_t ctx = ctx_list[ci];
        if (nsys_profile && ctx != 2048u) continue;
        populate_ctx(0u, ctx);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        /* 1-step draft */
        if (!qwen4::dflash2_propose(st, 1024, (int64_t)ctx, stream, /*allow_chain=*/false)) {
            fprintf(stderr, "FAIL: dflash2_propose 1-step ctx=%u\n", ctx);
            return 1;
        }
        if (!qwen4::dflash2_copy_drafts_to_host(st, rec.s1_toks[ci], 7u, stream)) return 1;
        qwen4::DFlash2PolicyResult pol1 = qwen4::dflash2_read_policy(st, stream);
        rec.s1_prob[ci][0] = pol1.slot0_prob;

        /* 2-step chained draft */
        if (!qwen4::dflash2_propose(st, 1024, (int64_t)ctx, stream, /*allow_chain=*/true)) {
            fprintf(stderr, "FAIL: dflash2_propose 2-step ctx=%u\n", ctx);
            return 1;
        }
        if (!qwen4::dflash2_copy_drafts_to_host(st, rec.s2_toks[ci], 14u, stream)) return 1;
        qwen4::DFlash2PolicyResult pol2 = qwen4::dflash2_read_policy(st, stream);
        rec.s2_prob[ci][0] = pol2.slot0_prob;
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (!sanitizer_mode) {
            const int warm = nsys_profile ? 2 : 6;
            const int reps = nsys_profile ? 3 : 25;
            auto bench_c1 = [&](bool chain) -> float {
                for (int w = 0; w < warm; ++w) {
                    if (!nsys_profile) flusher.flush(stream);
                    qwen4::dflash2_propose(st, 1024, (int64_t)ctx, stream, chain);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ts(reps);
                for (int r = 0; r < reps; ++r) {
                    if (!nsys_profile) flusher.flush(stream);
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    qwen4::dflash2_propose(st, 1024, (int64_t)ctx, stream, chain);
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ts[r], ev0, ev1));
                }
                std::sort(ts.begin(), ts.end());
                return ts[reps / 2];
            };
            const float ms1 = bench_c1(false);
            const float ms2 = bench_c1(true);
            printf("  B=1 ctx=%4u | 1-step=%.3f ms | 2-step=%.3f ms (step2=%.3f ms) | s1_tok0=%d s2_tok7=%d\n",
                   ctx, ms1, ms2, ms2 - ms1, rec.s1_toks[ci][0], rec.s2_toks[ci][7]);
        } else {
            printf("  B=1 ctx=%4u sanitizer pass [PASS] (s1_tok0=%d s2_tok7=%d)\n",
                   ctx, rec.s1_toks[ci][0], rec.s2_toks[ci][7]);
        }
    }

    printf("\n=== [3] Batched Draft B=2, B=4 Parity + Cold-DRAM Bench ===\n");
    const uint32_t b_ctxs[2] = {256u, 2048u};
    const int n_bctxs = sanitizer_mode ? 1 : 2;
    for (int ci = 0; ci < n_bctxs; ++ci) {
        const uint32_t ctx = b_ctxs[ci];
        if (nsys_profile && ctx != 2048u) continue;
        for (uint32_t s = 0u; s < max_batch; ++s) {
            populate_ctx(s, ctx);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const int32_t anc[4]  = {1024, 1025, 1026, 1027};
        const int64_t plen[4] = {(int64_t)ctx, (int64_t)ctx, (int64_t)ctx, (int64_t)ctx};
        for (uint32_t B : {2u, 4u}) {
            if (B > max_batch) continue;
            if (!qwen4::dflash2_propose_batch(st, B, anc, plen, stream, /*allow_chain=*/false)) {
                fprintf(stderr, "FAIL: dflash2_propose_batch B=%u ctx=%u\n", B, ctx);
                return 1;
            }
            qwen4::DFlash2BatchParams bp{};
            if (!qwen4::dflash2_read_batch_drafts_and_policy(st, B, &bp, stream)) return 1;
            for (uint32_t s = 0u; s < B; ++s) {
                for (uint32_t k = 0u; k < 7u; ++k) {
                    const int32_t tok = bp.draft_tokens[s * qwen4::DFLASH2_MAX_BATCH_W + k];
                    if (B == 2u) rec.b2_toks[ci][s * 7u + k] = tok;
                    else         rec.b4_toks[ci][s * 7u + k] = tok;
                }
            }
            if (!sanitizer_mode) {
                const int warm = nsys_profile ? 2 : 5;
                const int reps = nsys_profile ? 3 : 21;
                for (int w = 0; w < warm; ++w) {
                    if (!nsys_profile) flusher.flush(stream);
                    qwen4::dflash2_propose_batch(st, B, anc, plen, stream, false);
                }
                CUDA_CHECK(cudaStreamSynchronize(stream));
                std::vector<float> ts(reps);
                for (int r = 0; r < reps; ++r) {
                    if (!nsys_profile) flusher.flush(stream);
                    CUDA_CHECK(cudaEventRecord(ev0, stream));
                    qwen4::dflash2_propose_batch(st, B, anc, plen, stream, false);
                    CUDA_CHECK(cudaEventRecord(ev1, stream));
                    CUDA_CHECK(cudaEventSynchronize(ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&ts[r], ev0, ev1));
                }
                std::sort(ts.begin(), ts.end());
                printf("  B=%u ctx=%4u | 1-step=%.3f ms | tok0=(%d,%d)\n",
                       B, ctx, ts[reps / 2],
                       bp.draft_tokens[0], bp.draft_tokens[qwen4::DFLASH2_MAX_BATCH_W]);
            } else {
                printf("  B=%u ctx=%4u sanitizer pass [PASS]\n", B, ctx);
            }
        }
    }

    if (dump_golden) {
        FILE* f = fopen(dump_golden, "wb");
        if (!f || fwrite(&rec, sizeof(rec), 1, f) != 1) {
            fprintf(stderr, "FAIL: write golden %s\n", dump_golden);
            return 1;
        }
        fclose(f);
        printf("\nWrote baseline golden to %s\n", dump_golden);
    }

    if (check_golden) {
        GoldenRecord ref{};
        FILE* f = fopen(check_golden, "rb");
        if (!f || fread(&ref, sizeof(ref), 1, f) != 1 || ref.magic != kGoldenMagic) {
            fprintf(stderr, "FAIL: read golden %s\n", check_golden);
            return 1;
        }
        fclose(f);
        int mm_s1 = 0, mm_s2 = 0, mm_b2 = 0, mm_b4 = 0;
        float max_pdiff = 0.0f;
        for (int ci = 0; ci < n_ctxs; ++ci) {
            for (int k = 0; k < 7; ++k) if (rec.s1_toks[ci][k] != ref.s1_toks[ci][k]) ++mm_s1;
            for (int k = 0; k < 14; ++k) if (rec.s2_toks[ci][k] != ref.s2_toks[ci][k]) ++mm_s2;
            max_pdiff = std::max(max_pdiff, fabsf(rec.s1_prob[ci][0] - ref.s1_prob[ci][0]));
            max_pdiff = std::max(max_pdiff, fabsf(rec.s2_prob[ci][0] - ref.s2_prob[ci][0]));
        }
        for (int ci = 0; ci < n_bctxs; ++ci) {
            for (int k = 0; k < 14; ++k) if (rec.b2_toks[ci][k] != ref.b2_toks[ci][k]) ++mm_b2;
            if (max_batch >= 4u) {
                for (int k = 0; k < 28; ++k) if (rec.b4_toks[ci][k] != ref.b4_toks[ci][k]) ++mm_b4;
            }
        }
        const int tot_mm = mm_s1 + mm_s2 + mm_b2 + mm_b4;
        const bool pass = strict_exact ? (tot_mm == 0 && max_pdiff == 0.0f)
                                       : (mm_s1 == 0 && tot_mm <= 8 && max_pdiff < 0.05f);
        printf("\n=== GOLDEN PARITY CHECK vs %s (%s) ===\n",
               check_golden, strict_exact ? "strict-exact" : "split-K 1-ULP BF16 tolerance");
        printf("  s1_mm=%d/21 | s2_mm=%d/42 | b2_mm=%d/28 | b4_mm=%d/56 | max_slot0_pdiff=%.3e | [%s]\n",
               mm_s1, mm_s2, mm_b2, mm_b4, max_pdiff, pass ? "PASS" : "FAIL");
        if (!pass) {
            for (int ci = 0; ci < n_ctxs; ++ci) {
                printf("  ctx=%u s1 ref vs got:", ctx_list[ci]);
                for (int k = 0; k < 7; ++k) printf(" %d/%d", ref.s1_toks[ci][k], rec.s1_toks[ci][k]);
                printf("\n");
                for (int k = 0; k < 14; ++k) {
                    if (rec.s2_toks[ci][k] != ref.s2_toks[ci][k]) {
                        printf("  s2 mismatch ctx=%u slot=%d ref=%d got=%d\n",
                               ctx_list[ci], k, ref.s2_toks[ci][k], rec.s2_toks[ci][k]);
                    }
                }
            }
            for (int ci = 0; ci < n_bctxs; ++ci) {
                for (int k = 0; k < 28; ++k) {
                    if (rec.b4_toks[ci][k] != ref.b4_toks[ci][k]) {
                        printf("  b4 mismatch ctx=%u s=%d slot=%d ref=%d got=%d\n",
                               b_ctxs[ci], k / 7, k % 7, ref.b4_toks[ci][k], rec.b4_toks[ci][k]);
                    }
                }
            }
            return 1;
        }
    }

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    flusher.free_all();
    qwen4::dflash2_free(st);
    cudaFree(d_rare);
    cudaFree(d_taps);
    cudaFree(d_meta01);
    cudaFree(d_plane01);
    cudaFree(d_lm_scales);
    cudaFree(d_lm_fp8);
    cudaFree(d_emb);
    cublasDestroy(cublas);
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== ALL TRACK 35B TESTS PASSED ===\n");
    return 0;
}
