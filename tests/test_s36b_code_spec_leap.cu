// Copyright (c) 2026 Sparkles Contributors. MIT License.
// Track 36B Verification, Parity, Cold-DRAM L2-Flushed A/B Microbench & Sanitizer Harness
// for DFlash2 MLP/Proj Latency Shave + Q4-DSpark-24 Fast Split-K Attention on GB10 (sm_121a).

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
#include "dspark16.h"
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

__global__ void k_build_synth_fp8_lm_head(
    uint8_t* __restrict__ w_fp8,
    float* __restrict__ w_scales,
    uint4* __restrict__ plane01,
    float4* __restrict__ meta01,
    uint32_t V, uint32_t E)
{
    const uint32_t row  = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t lane = threadIdx.x & 31u;
    if (row >= V) return;

    const uint32_t w_idx = lane;
    const uint32_t col0  = w_idx * 64u;
    uint32_t p0_lo = 0u, p0_hi = 0u, p1_lo = 0u, p1_hi = 0u;
    float sum_abs = 0.0f;

    uint8_t* row_dst = w_fp8 + (uint64_t)row * E;
    for (uint32_t k = 0u; k < 64u; ++k) {
        const uint32_t c = col0 + k;
        uint32_t h = ((row * 1664525u + 1013904223u) ^ (c * 2246822519u)) * 2654435761u;
        h ^= h >> 16;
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
        const float zipf   = 0.08f / (1.0f + (float)row * 0.001f);
        const float row_sc = 0.05f + zipf + 0.02f * (float)((row * 7919u) & 255u) * (1.0f / 255.0f);
        w_scales[row] = row_sc;
        const float alpha0 = (sum_abs / (float)E) * row_sc;
        meta01[row] = make_float4(alpha0, alpha0 * 0.5f, 0.0f, 0.0f);
    }
}

static double median_of(std::vector<float>& v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n & 1u) ? (double)v[n / 2] : 0.5 * ((double)v[n / 2 - 1] + (double)v[n / 2]);
}

static double cosine_bf16(const std::vector<__nv_bfloat16>& a, const std::vector<__nv_bfloat16>& b, float* max_abs_out) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float fa = __bfloat162float(a[i]);
        const float fb = __bfloat162float(b[i]);
        dot += (double)fa * (double)fb;
        na  += (double)fa * (double)fa;
        nb  += (double)fb * (double)fb;
        mx = std::max(mx, fabsf(fa - fb));
    }
    if (max_abs_out) *max_abs_out = mx;
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

static void set_df2_env(int mlp_opt, int gu, int dn, int om, int qkv, int conv, int p1) {
    auto seti = [](const char* k, int v) {
        if (v < 0) unsetenv(k);
        else {
            char buf[16];
            snprintf(buf, sizeof(buf), "%d", v);
            setenv(k, buf, 1);
        }
    };
    seti("SPARKLES_DF2_MLP_OPT",   mlp_opt);
    seti("SPARKLES_DF2_GU_MODE",   gu);
    seti("SPARKLES_DF2_DOWN_MODE", dn);
    seti("SPARKLES_DF2_O_MODE",    om);
    seti("SPARKLES_DF2_QKV_MODE",  qkv);
    seti("SPARKLES_DF2_CONV_MODE", conv);
    seti("SPARKLES_DF2_PASS1_V2",  p1);
}

struct Df2BenchResult {
    int32_t s1_toks[7]{};
    float   s1_prob[7]{};
    int32_t s2_toks[14]{};
    double  s1_ms = 0.0;
    double  s2_ms = 0.0;
};

static Df2BenchResult run_df2_config(
    const char* label,
    const char* df2_dir,
    const WeightTensor& wt_emb,
    const WeightTensor& wt_lm,
    const uint4* d_plane01,
    const float4* d_meta01,
    const __nv_bfloat16* d_taps,
    cublasHandle_t cublas,
    L2Flusher& flusher,
    cudaStream_t stream,
    bool sanitizer_mode,
    bool no_graph)
{
    Df2BenchResult res{};
    uint64_t gpu_bytes = 0ull;
    qwen4::DFlash2State* st = qwen4::dflash2_load(
        df2_dir, true, !no_graph, 4096u, wt_emb, wt_lm, cublas, stream,
        &gpu_bytes, d_plane01, d_meta01, true, sanitizer_mode ? 2u : 1u);
    if (!st) {
        fprintf(stderr, "FAIL: dflash2_load (%s)\n", label);
        std::exit(1);
    }

    const uint32_t ctx_len = sanitizer_mode ? 128u : 2048u;
    const uint32_t num_taps = qwen4::dflash2_config(st).num_taps();
    const uint32_t tap_cols = num_taps * 2048u;
    const uint32_t commit_step = sanitizer_mode ? 8u : 256u;
    for (uint32_t off = 0u; off < ctx_len; off += commit_step) {
        const uint32_t nr = std::min(commit_step, ctx_len - off);
        if (!qwen4::dflash2_commit_taps(st, d_taps + (size_t)(off & 255u) * tap_cols, nr, (int64_t)off, stream)) {
            fprintf(stderr, "FAIL: dflash2_commit_taps\n");
            std::exit(1);
        }
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* Step-1 parity capture */
    if (!qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, false)) {
        fprintf(stderr, "FAIL: dflash2_propose s1\n");
        std::exit(1);
    }
    qwen4::dflash2_copy_drafts_to_host(st, res.s1_toks, 7u, stream);
    qwen4::DFlash2PolicyResult pol = qwen4::dflash2_read_policy(st, stream);
    res.s1_prob[0] = pol.slot0_prob;

    /* Step-2 chain parity capture (force chain_thresh=0 via env before load if needed; still test allow_chain=true) */
    if (!qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, true)) {
        fprintf(stderr, "FAIL: dflash2_propose s2\n");
        std::exit(1);
    }
    qwen4::dflash2_copy_drafts_to_host(st, res.s2_toks, 14u, stream);

    if (sanitizer_mode) {
        /* Also exercise B=2 batch draft in sanitizer mode */
        const int32_t b_anc[2] = {1024, 2048};
        const int64_t b_pre[2] = {(int64_t)ctx_len, 64};
        for (uint32_t off = 0u; off < 64u; off += 8u) {
            if (!qwen4::dflash2_commit_taps_session(st, 1u, d_taps + (size_t)off * tap_cols, 8u, (int64_t)off, stream)) {
                fprintf(stderr, "FAIL: dflash2_commit_taps_session(1)\n");
                std::exit(1);
            }
        }
        if (!qwen4::dflash2_propose_batch(st, 2u, b_anc, b_pre, stream, false)) {
            fprintf(stderr, "FAIL: dflash2_propose_batch\n");
            std::exit(1);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        printf("  [SAN] DFlash2 %-24s PASS (gpu=%.1f MiB, tok0=%d, p0=%.4f)\n",
               label, (double)gpu_bytes / (1024.0 * 1024.0), res.s1_toks[0], res.s1_prob[0]);
        qwen4::dflash2_free(st);
        return res;
    }

    const int warmup = 5;
    const int iters  = 35;
    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));

    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, false);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> s1_times(iters), s2_times(iters);
    for (int i = 0; i < iters; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, false);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&s1_times[i], ev0, ev1));
    }

    /* Force Step-2 chaining for 2-step latency measurement */
    for (int i = 0; i < warmup; ++i) {
        flusher.flush(stream);
        qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, true);
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    for (int i = 0; i < iters; ++i) {
        flusher.flush(stream);
        CUDA_CHECK(cudaEventRecord(ev0, stream));
        qwen4::dflash2_propose(st, 1024, (int64_t)ctx_len, stream, true);
        CUDA_CHECK(cudaEventRecord(ev1, stream));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        CUDA_CHECK(cudaEventElapsedTime(&s2_times[i], ev0, ev1));
    }

    res.s1_ms = median_of(s1_times);
    res.s2_ms = median_of(s2_times);

    CUDA_CHECK(cudaEventDestroy(ev0));
    CUDA_CHECK(cudaEventDestroy(ev1));
    qwen4::dflash2_free(st);
    return res;
}

struct Ds24BenchResult {
    std::vector<__nv_bfloat16> pred_h_2048;
    std::vector<__nv_bfloat16> pred_h_2100;
    int32_t toks_0[23]{};
    int32_t toks_64[23]{};
    int32_t toks_2048[23]{};
    int32_t toks_2100[23]{};
    int32_t b2_toks[2 * 23]{};
    double  ms_64   = 0.0;
    double  ms_512  = 0.0;
    double  ms_2048 = 0.0;
    double  ms_2100 = 0.0;
    double  ms_b2   = 0.0;
    double  ms_b4   = 0.0;
    uint64_t gpu_bytes = 0ull;
};

static Ds24BenchResult run_ds24_config(
    const char* label,
    const char* ds24_dir,
    qwen4::DSpark16QuantMode qmode,
    int attn_fast,
    int all_nvfp4,
    int lm_pruned,
    int fp8_opt,
    const WeightTensor& wt_emb,
    const __nv_bfloat16* d_taps,
    const int32_t* d_toks_ring_src,
    L2Flusher& flusher,
    cudaStream_t stream,
    bool sanitizer_mode,
    bool no_graph)
{
    char b_af[8], b_nv[8], b_lp[8], b_fo[8];
    snprintf(b_af, sizeof(b_af), "%d", attn_fast);
    snprintf(b_nv, sizeof(b_nv), "%d", all_nvfp4);
    snprintf(b_lp, sizeof(b_lp), "%d", lm_pruned);
    snprintf(b_fo, sizeof(b_fo), "%d", fp8_opt);
    setenv("SPARKLES_DSPARK16_ATTN_FAST",  b_af, 1);
    setenv("SPARKLES_DSPARK16_ALL_NVFP4",  b_nv, 1);
    setenv("SPARKLES_DSPARK16_LM_PRUNED",  b_lp, 1);
    setenv("SPARKLES_DSPARK16_FP8_OPT",    b_fo, 1);

    Ds24BenchResult res{};
    qwen4::DSpark16Model* st = qwen4::dspark16_load(
        ds24_dir, qmode, !no_graph, 4096u, wt_emb, stream, &res.gpu_bytes, false);
    if (!st) {
        fprintf(stderr, "FAIL: dspark16_load (%s)\n", label);
        std::exit(1);
    }

    const qwen4::DSpark16Config& cfg = qwen4::dspark16_config(st);
    const uint32_t gamma    = cfg.num_draft();
    const uint32_t tap_cols = cfg.num_taps() * cfg.hidden_size;

    /* Test ctx=0 */
    if (!qwen4::dspark16_draft_block(st, 1024, 0, stream)) {
        fprintf(stderr, "FAIL: dspark16_draft_block(0)\n");
        std::exit(1);
    }
    qwen4::dspark16_copy_drafts_to_host(st, res.toks_0, nullptr, gamma, stream);

    /* Commit up to 64 */
    if (!qwen4::dspark16_commit_taps(st, d_taps, nullptr, d_toks_ring_src, 64u, 0, stream)) {
        fprintf(stderr, "FAIL: dspark16_commit_taps(64)\n");
        std::exit(1);
    }
    if (!qwen4::dspark16_draft_block(st, 1024, 64, stream)) {
        fprintf(stderr, "FAIL: dspark16_draft_block(64)\n");
        std::exit(1);
    }
    qwen4::dspark16_copy_drafts_to_host(st, res.toks_64, nullptr, gamma, stream);

    auto measure_at_ctx = [&](int64_t ctx_len) -> double {
        if (sanitizer_mode) return 0.0;
        const int warmup = 4, iters = 30;
        cudaEvent_t ev0, ev1;
        CUDA_CHECK(cudaEventCreate(&ev0));
        CUDA_CHECK(cudaEventCreate(&ev1));
        for (int i = 0; i < warmup; ++i) {
            flusher.flush(stream);
            qwen4::dspark16_draft_block(st, 1024, ctx_len, stream);
        }
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<float> times(iters);
        for (int i = 0; i < iters; ++i) {
            flusher.flush(stream);
            CUDA_CHECK(cudaEventRecord(ev0, stream));
            qwen4::dspark16_draft_block(st, 1024, ctx_len, stream);
            CUDA_CHECK(cudaEventRecord(ev1, stream));
            CUDA_CHECK(cudaEventSynchronize(ev1));
            CUDA_CHECK(cudaEventElapsedTime(&times[i], ev0, ev1));
        }
        CUDA_CHECK(cudaEventDestroy(ev0));
        CUDA_CHECK(cudaEventDestroy(ev1));
        return median_of(times);
    };

    res.ms_64 = measure_at_ctx(64);

    /* Commit up to 512 */
    const uint32_t max_ctx_test = sanitizer_mode ? 256u : 2100u;
    for (uint32_t off = 64u; off < std::min(512u, max_ctx_test); off += 64u) {
        const uint32_t nr = std::min(64u, std::min(512u, max_ctx_test) - off);
        qwen4::dspark16_commit_taps(st, d_taps + (size_t)(off & 127u) * tap_cols, nullptr, d_toks_ring_src, nr, (int64_t)off, stream);
    }
    if (!sanitizer_mode) {
        res.ms_512 = measure_at_ctx(512);
    }

    /* Commit up to 2048 (or 256 in sanitizer mode) */
    const uint32_t ctx_hi = sanitizer_mode ? 256u : 2048u;
    for (uint32_t off = std::min(512u, max_ctx_test); off < ctx_hi; off += 64u) {
        const uint32_t nr = std::min(64u, ctx_hi - off);
        qwen4::dspark16_commit_taps(st, d_taps + (size_t)(off & 127u) * tap_cols, nullptr, d_toks_ring_src, nr, (int64_t)off, stream);
    }
    qwen4::dspark16_draft_block(st, 1024, (int64_t)ctx_hi, stream);
    res.pred_h_2048.resize((size_t)gamma * cfg.hidden_size);
    qwen4::dspark16_copy_pred_h_to_host(st, res.pred_h_2048.data(), stream);
    qwen4::dspark16_copy_drafts_to_host(st, res.toks_2048, nullptr, gamma, stream);
    res.ms_2048 = measure_at_ctx((int64_t)ctx_hi);

    /* Commit up to 2100 (tests sliding_window=2048 + sink_pins=32!) */
    if (!sanitizer_mode) {
        qwen4::dspark16_commit_taps(st, d_taps, nullptr, d_toks_ring_src, 52u, 2048, stream);
        qwen4::dspark16_draft_block(st, 1024, 2100, stream);
        res.pred_h_2100.resize((size_t)gamma * cfg.hidden_size);
        qwen4::dspark16_copy_pred_h_to_host(st, res.pred_h_2100.data(), stream);
        qwen4::dspark16_copy_drafts_to_host(st, res.toks_2100, nullptr, gamma, stream);
        res.ms_2100 = measure_at_ctx(2100);
    }

    /* Batched B=2 (and B=4 in bench mode) */
    const uint32_t max_b = sanitizer_mode ? 2u : 4u;
    if (!qwen4::dspark16_enable_batch(st, max_b, stream)) {
        fprintf(stderr, "FAIL: dspark16_enable_batch\n");
        std::exit(1);
    }
    for (uint32_t s = 1u; s < max_b; ++s) {
        qwen4::dspark16_commit_taps_session(st, s, d_taps, nullptr, d_toks_ring_src, 64u, 0, stream);
    }
    const uint32_t sids2[2] = {0u, 1u};
    const int32_t  anc2[2]  = {1024, 2048};
    const int64_t  pre2[2]  = {sanitizer_mode ? 256LL : 2048LL, 64LL};
    if (!qwen4::dspark16_draft_batch(st, 2u, sids2, anc2, pre2, cfg.block_size, stream)) {
        fprintf(stderr, "FAIL: dspark16_draft_batch(B=2)\n");
        std::exit(1);
    }
    qwen4::DSpark16BatchParams bp{};
    qwen4::dspark16_read_batch_params(st, &bp, stream);
    memcpy(res.b2_toks, bp.draft_tokens, sizeof(res.b2_toks));

    if (!sanitizer_mode) {
        auto measure_batch = [&](uint32_t B) -> double {
            const uint32_t sids[4] = {0u, 1u, 2u, 3u};
            const int32_t  anc[4]  = {1024, 2048, 3072, 4096};
            const int64_t  pre[4]  = {2048LL, 64LL, 64LL, 64LL};
            cudaEvent_t ev0, ev1;
            CUDA_CHECK(cudaEventCreate(&ev0));
            CUDA_CHECK(cudaEventCreate(&ev1));
            for (int i = 0; i < 4; ++i) {
                flusher.flush(stream);
                qwen4::dspark16_draft_batch(st, B, sids, anc, pre, cfg.block_size, stream);
            }
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::vector<float> times(25);
            for (int i = 0; i < 25; ++i) {
                flusher.flush(stream);
                CUDA_CHECK(cudaEventRecord(ev0, stream));
                qwen4::dspark16_draft_batch(st, B, sids, anc, pre, cfg.block_size, stream);
                CUDA_CHECK(cudaEventRecord(ev1, stream));
                CUDA_CHECK(cudaEventSynchronize(ev1));
                CUDA_CHECK(cudaEventElapsedTime(&times[i], ev0, ev1));
            }
            CUDA_CHECK(cudaEventDestroy(ev0));
            CUDA_CHECK(cudaEventDestroy(ev1));
            return median_of(times);
        };
        res.ms_b2 = measure_batch(2u);
        res.ms_b4 = measure_batch(4u);
    } else {
        printf("  [SAN] DSpark24 %-24s PASS (gpu=%.1f MiB, tok0=%d, b2_s0=%d)\n",
               label, (double)res.gpu_bytes / (1024.0 * 1024.0), res.toks_2048[0], res.b2_toks[0]);
    }

    qwen4::dspark16_free(st);
    return res;
}

} /* namespace */

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool no_graph       = false;
    bool skip_df2       = false;
    bool skip_ds24      = false;
    const char* df2_dir  = "models/Qwen4-35B-A3B-Dflash2";
    const char* ds24_dir = nullptr;

    bool profile_only = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (strcmp(argv[i], "--profile-only") == 0) profile_only = true;
        else if (strcmp(argv[i], "--no-graph") == 0) no_graph = true;
        else if (strcmp(argv[i], "--skip-df2") == 0) skip_df2 = true;
        else if (strcmp(argv[i], "--skip-ds24") == 0) skip_ds24 = true;
        else if (strcmp(argv[i], "--dflash2-dir") == 0 && i + 1 < argc) df2_dir = argv[++i];
        else if (strcmp(argv[i], "--dspark24-dir") == 0 && i + 1 < argc) ds24_dir = argv[++i];
    }

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("Track 36B Code Spec Leap Harness | %s (sm_%d%d, %d SMs) | mode=%s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           sanitizer_mode ? "sanitizer" : "bench");

    cudaStream_t stream = nullptr;
    CUDA_CHECK(cudaStreamCreate(&stream));

    L2Flusher flusher;
    if (!sanitizer_mode) {
        flusher.init(64ull << 20); /* 64 MiB cold-DRAM L2 flush */
    }

    const uint32_t V = 248320u;
    const uint32_t E = 2048u;

    /* Synthetic BF16 embed (~970 MiB) shared across both DFlash2 and DSpark24 */
    __nv_bfloat16* d_emb = nullptr;
    const size_t emb_elems = (size_t)V * E;
    CUDA_CHECK(cudaMalloc(&d_emb, emb_elems * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_emb, emb_elems, 0x36B01234u, false);

    WeightTensor wt_emb{};
    wt_emb.dtype = Q4GB10_DTYPE_BF16;
    wt_emb.rank = 2u;
    wt_emb.logical_dims[0] = V; wt_emb.logical_dims[1] = E;
    wt_emb.stored_dims[0]  = V; wt_emb.stored_dims[1]  = E;
    wt_emb.data = d_emb;
    wt_emb.data_bytes = emb_elems * sizeof(__nv_bfloat16);

    /* Coherent synthetic target taps [256, 5*2048] BF16 (~5 MiB) */
    __nv_bfloat16* d_taps = nullptr;
    const size_t tap_elems = (size_t)256u * 5u * E;
    CUDA_CHECK(cudaMalloc(&d_taps, tap_elems * sizeof(__nv_bfloat16)));
    k_fill_synth_bf16<<<256, 256, 0, stream>>>(d_taps, tap_elems, 0x36B0BEEFu, true);

    /* ========================================================================
     * [Part 1] DFlash2 MLP/Proj/Pass1 Parity + Cold-DRAM L2-Flushed A/B Bench
     * ======================================================================== */
    if (!skip_df2 && df2_dir && *df2_dir) {
        printf("\n=== [1] DFlash2 Draft MLP/Proj/Pass1 Parity & A/B Bench (dir=%s) ===\n", df2_dir);
        cublasHandle_t cublas = nullptr;
        if (!sanitizer_mode) {
            if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) {
                fprintf(stderr, "FAIL: cublasCreate\n");
                return 1;
            }
            cublasSetStream(cublas, stream);
        }

        uint8_t* d_lm_fp8 = nullptr;
        float*   d_lm_scales = nullptr;
        uint4*   d_plane01 = nullptr;
        float4*  d_meta01 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_lm_fp8, (size_t)V * E));
        CUDA_CHECK(cudaMalloc(&d_lm_scales, (size_t)V * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_plane01, (size_t)V * 32u * sizeof(uint4)));
        CUDA_CHECK(cudaMalloc(&d_meta01, (size_t)V * sizeof(float4)));
        k_build_synth_fp8_lm_head<<<(V + 3u) / 4u, 128, 0, stream>>>(
            d_lm_fp8, d_lm_scales, d_plane01, d_meta01, V, E);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        WeightTensor wt_lm{};
        wt_lm.dtype = Q4GB10_DTYPE_FP8_ROW;
        wt_lm.rank = 2u;
        wt_lm.logical_dims[0] = V; wt_lm.logical_dims[1] = E;
        wt_lm.stored_dims[0]  = V; wt_lm.stored_dims[1]  = E;
        wt_lm.data = d_lm_fp8;
        wt_lm.data_bytes = (size_t)V * E;
        wt_lm.scales = d_lm_scales;

        /* Force Step-2 chaining for deterministic 2-step timing */
        setenv("SPARKLES_DF2_CHAIN_THRESH", "0.0", 1);

        if (sanitizer_mode) {
            set_df2_env(1, 1, 1, 1, 1, 1, 1);
            run_df2_config("OPT_ALL_SAN", df2_dir, wt_emb, wt_lm, d_plane01, d_meta01, d_taps, cublas, flusher, stream, true, no_graph);
        } else if (profile_only) {
            set_df2_env(0, 0, 0, 0, 0, 0, 0);
            Df2BenchResult base = run_df2_config("BASE_V313", df2_dir, wt_emb, wt_lm, d_plane01, d_meta01, d_taps, cublas, flusher, stream, false, true);
            printf("  PROFILE DF2 BASE | s1=%.3f ms | s2=%.3f ms\n", base.s1_ms, base.s2_ms);
        } else {
            set_df2_env(0, 0, 0, 0, 0, 0, 0);
            Df2BenchResult base = run_df2_config("BASE_V313", df2_dir, wt_emb, wt_lm, d_plane01, d_meta01, d_taps, cublas, flusher, stream, false, no_graph);
            printf("  %-22s | s1=%.3f ms | s2=%.3f ms | tok0=%d p0=%.4f\n",
                   "BASE_V313", base.s1_ms, base.s2_ms, base.s1_toks[0], base.s1_prob[0]);

            struct SweepCfg {
                const char* name;
                int mlp, gu, dn, om, qkv, conv, p1;
            };
            const SweepCfg cfgs[] = {
                {"GU1_N1K4_seq",       0, 1, 0, 0, 0, 0, 0},
                {"GU2_N2K2_seq",       0, 2, 0, 0, 0, 0, 0},
                {"GU3_N2K1_seq",       0, 3, 0, 0, 0, 0, 0},
                {"GU4_N4K1_seq",       0, 4, 0, 0, 0, 0, 0},
                {"GU5_N1K2_seq",       0, 5, 0, 0, 0, 0, 0},
                {"DOWN1_splitk3",      0, 0, 1, 0, 0, 0, 0},
                {"DOWN2_kw2",          0, 0, 2, 0, 0, 0, 0},
                {"O1_splitk2",         0, 0, 0, 1, 0, 0, 0},
                {"O2_n16_kw4",         0, 0, 0, 2, 0, 0, 0},
                {"O3_n16_kw2",         0, 0, 0, 3, 0, 0, 0},
                {"QKV1_splitk2",       0, 0, 0, 0, 1, 0, 0},
                {"QKV2_kw2",           0, 0, 0, 0, 2, 0, 0},
                {"CONV1_n16_sk3",      0, 0, 0, 0, 0, 1, 0},
                {"PASS1_v2_96",        0, 0, 0, 0, 0, 0, 1},
                {"COMBO_DEFAULT",      1, -1, -1, -1, -1, -1, -1},
            };

            for (const auto& c : cfgs) {
                set_df2_env(c.mlp, c.gu, c.dn, c.om, c.qkv, c.conv, c.p1);
                Df2BenchResult r = run_df2_config(c.name, df2_dir, wt_emb, wt_lm, d_plane01, d_meta01, d_taps, cublas, flusher, stream, false, no_graph);
                int match_s1 = 0, match_s2 = 0;
                for (int k = 0; k < 7; ++k)  if (r.s1_toks[k] == base.s1_toks[k]) ++match_s1;
                for (int k = 0; k < 14; ++k) if (r.s2_toks[k] == base.s2_toks[k]) ++match_s2;
                const float dp0 = fabsf(r.s1_prob[0] - base.s1_prob[0]);
                printf("  %-22s | s1=%.3f ms (%+.3f ms, %+.1f%%) | s2=%.3f ms (%+.3f ms) | match=%d/7,%d/14 | dp0=%.5f\n",
                       c.name, r.s1_ms, r.s1_ms - base.s1_ms, (base.s1_ms - r.s1_ms) * 100.0 / base.s1_ms,
                       r.s2_ms, r.s2_ms - base.s2_ms, match_s1, match_s2, dp0);
                if (match_s1 != 7 || dp0 > 5e-3f) {
                    fprintf(stderr, "FAIL: DFlash2 parity mismatch on %s (match=%d/7, dp0=%.5f)\n",
                            c.name, match_s1, dp0);
                    return 1;
                }
            }
        }

        cudaFree(d_lm_fp8);
        cudaFree(d_lm_scales);
        cudaFree(d_plane01);
        cudaFree(d_meta01);
        if (cublas) cublasDestroy(cublas);
    }

    /* ========================================================================
     * [Part 2] Q4-DSpark-24 Fast Split-K Attention Parity & Cold-DRAM Bench
     * ======================================================================== */
    if (!skip_ds24 && ds24_dir && *ds24_dir) {
        printf("\n=== [2] Q4-DSpark-24 Parity & Cold-DRAM A/B Bench (dir=%s) ===\n", ds24_dir);
        int32_t* d_toks_src = nullptr;
        std::vector<int32_t> h_toks(256);
        for (int i = 0; i < 256; ++i) h_toks[i] = 100 + (i * 37) % 10000;
        CUDA_CHECK(cudaMalloc(&d_toks_src, 256 * sizeof(int32_t)));
        CUDA_CHECK(cudaMemcpyAsync(d_toks_src, h_toks.data(), 256 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        if (sanitizer_mode) {
            run_ds24_config("DS24_FAST_SAN", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 1, 1,
                            wt_emb, d_taps, d_toks_src, flusher, stream, true, no_graph);
        } else if (profile_only) {
            Ds24BenchResult fast = run_ds24_config(
                "DS24_FAST_ALL", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 1, 1,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, true);
            printf("  PROFILE DS24 FAST | ctx64=%.3f ctx2048=%.3f B2=%.3f\n", fast.ms_64, fast.ms_2048, fast.ms_b2);
        } else {
            Ds24BenchResult base = run_ds24_config(
                "DS24_LEGACY", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 0, 0, 0, 0,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, no_graph);
            Ds24BenchResult fast_attn = run_ds24_config(
                "DS24_FAST_ATTN", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 0, 0,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, no_graph);
            Ds24BenchResult fast_fp8 = run_ds24_config(
                "DS24_FAST_FP8", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 0, 1,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, no_graph);
            Ds24BenchResult fast_lm1b = run_ds24_config(
                "DS24_FAST_LM1B", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 1, 0,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, no_graph);
            Ds24BenchResult fast_all = run_ds24_config(
                "DS24_FAST_ALL", ds24_dir, qwen4::DSPARK16_QUANT_NVFP4_FP8, 1, 0, 1, 1,
                wt_emb, d_taps, d_toks_src, flusher, stream, false, no_graph);

            auto check_ds = [&](const char* nm, const Ds24BenchResult& r, bool strict) {
                float mx2048 = 0.0f, mx2100 = 0.0f;
                const double cos2048 = cosine_bf16(base.pred_h_2048, r.pred_h_2048, &mx2048);
                const double cos2100 = cosine_bf16(base.pred_h_2100, r.pred_h_2100, &mx2100);
                int m0 = 0, m64 = 0, m2048 = 0, m2100 = 0, mb2 = 0;
                for (int k = 0; k < 23; ++k) {
                    if (r.toks_0[k]    == base.toks_0[k])    ++m0;
                    if (r.toks_64[k]   == base.toks_64[k])   ++m64;
                    if (r.toks_2048[k] == base.toks_2048[k]) ++m2048;
                    if (r.toks_2100[k] == base.toks_2100[k]) ++m2100;
                }
                for (int k = 0; k < 46; ++k) {
                    if (r.b2_toks[k] == base.b2_toks[k]) ++mb2;
                }
                printf("  %-18s | ctx64=%.3f | ctx512=%.3f | ctx2048=%.3f (%+.3f, %+.1f%%) | ctx2100=%.3f | B2=%.3f | B4=%.3f | cos=%.6f/%.6f mx=%.4f | tok=%d,%d,%d,%d/23 b2=%d/46 | %.3f GiB\n",
                       nm, r.ms_64, r.ms_512, r.ms_2048, r.ms_2048 - base.ms_2048,
                       (base.ms_2048 - r.ms_2048) * 100.0 / base.ms_2048,
                       r.ms_2100, r.ms_b2, r.ms_b4, cos2048, cos2100, mx2048,
                       m0, m64, m2048, m2100, mb2, (double)r.gpu_bytes / (1024.0 * 1024.0 * 1024.0));
                if (strict && (cos2048 < 0.9999 || cos2100 < 0.9999 || m2048 < 20 || m2100 < 20 || mb2 < 40)) {
                    fprintf(stderr, "FAIL: DSpark24 parity mismatch (%s)\n", nm);
                    std::exit(1);
                }
            };
            printf("  %-18s | ctx64=%.3f | ctx512=%.3f | ctx2048=%.3f (baseline)        | ctx2100=%.3f | B2=%.3f | B4=%.3f | %.3f GiB\n",
                   "DS24_LEGACY", base.ms_64, base.ms_512, base.ms_2048, base.ms_2100, base.ms_b2, base.ms_b4,
                   (double)base.gpu_bytes / (1024.0 * 1024.0 * 1024.0));
            check_ds("DS24_FAST_ATTN", fast_attn, true);
            check_ds("DS24_FAST_FP8",  fast_fp8,  true);
            check_ds("DS24_FAST_LM1B", fast_lm1b, false);
            check_ds("DS24_FAST_ALL",  fast_all,  false);
            if (cosine_bf16(base.pred_h_2048, fast_lm1b.pred_h_2048, nullptr) < 0.9999 ||
                cosine_bf16(base.pred_h_2100, fast_lm1b.pred_h_2100, nullptr) < 0.9999) {
                fprintf(stderr, "FAIL: DSpark24 LM1B pred_h cosine mismatch\n");
                std::exit(1);
            }
        }

        cudaFree(d_toks_src);
    }

    flusher.free_all();
    cudaFree(d_taps);
    cudaFree(d_emb);
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\nALL TRACK 36B CHECKS PASSED.\n");
    return 0;
}
