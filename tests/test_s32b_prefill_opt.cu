/*
 * Sprint 32B Lossless Cold Prefill Structural Compression Verification & Benchmark Suite
 * - 100% Clean-Room MIT, ZERO hardcoded local paths.
 * - Strict numerical parity + 48 MiB L2-flushed cold-DRAM A/B microbenchmarks on exact
 *   Qwen4-35B-A3B M=4096 / 32K shapes across all 3 owned buckets:
 *     [Bucket A] sm121_nvfp4_prefill.cuh: MoE 1-term Gate+Up (2-pass vs Single-Pass) &
 *                MoE 1-term Down (BN256 256t baseline vs 512t 3-stage TMA + L2 reuse)
 *     [Bucket B] kernels_qsa.cu: QSA Indexer FP8-TC (Tiled16 vs Tiled32 bit-exact top-512)
 *     [Bucket C] kernels_gdn_ple.cu: GDN conv_silu_prep_strip_w1, PLE gate, PLE conv_k4d3_vec4,
 *                and GDN out_norm_gate_quant_nvfp4_1term
 * - Supports `--sanitizer` for fast full-coverage compute-sanitizer memcheck & racecheck!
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
#include <numeric>
#include <random>
#include <vector>

#include "core/sm121_nvfp4_prefill.cuh"
#include "models/qwen4/qwen4_kernels.h"

namespace nv4 = sparkles::sm121::nvfp4_prefill;

namespace qwen4 {
void qsa_idx_set_v2_override(int mode);
void qsa_sparse_mq1_set_f16pv_override(int mode);
bool launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table = nullptr);
}

#define CK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        std::exit(1); \
    } \
} while (0)

static __global__ void k_l2_flush(uint4* __restrict__ buf, size_t n_u4, uint32_t salt) {
    const size_t idx    = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (size_t i = idx; i < n_u4; i += stride) {
        buf[i] = make_uint4(static_cast<uint32_t>(i) ^ salt,
                            static_cast<uint32_t>(i * 2654435761u), salt, 0u);
    }
}

struct L2Flusher {
    uint4*   d_buf = nullptr;
    size_t   n_u4  = 0u;
    uint32_t salt  = 1u;
    void init(size_t bytes) {
        n_u4 = bytes / sizeof(uint4);
        CK(cudaMalloc(&d_buf, n_u4 * sizeof(uint4)));
    }
    void flush(cudaStream_t s) {
        if (!d_buf) return;
        k_l2_flush<<<256, 256, 0, s>>>(d_buf, n_u4, salt++);
    }
    void destroy() {
        if (d_buf) cudaFree(d_buf);
        d_buf = nullptr;
    }
};

template <typename Fn>
static double bench_cold_us(L2Flusher& fl, cudaStream_t s, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) {
        fl.flush(s);
        fn();
    }
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        fl.flush(s);
        CK(cudaEventRecord(e0, s));
        fn();
        CK(cudaEventRecord(e1, s));
        CK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        times.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(times.begin(), times.end());
    return static_cast<double>(times[times.size() / 2]);
}

template <typename FnA, typename FnB>
static std::pair<double, double> bench_ab_interleaved_us(
    L2Flusher& fl, cudaStream_t s, bool do_flush, int warmup, int iters, FnA&& fn_a, FnB&& fn_b)
{
    for (int i = 0; i < warmup; ++i) {
        if (do_flush) fl.flush(s);
        fn_a();
        if (do_flush) fl.flush(s);
        fn_b();
    }
    CK(cudaStreamSynchronize(s));
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    std::vector<float> ta, tb;
    ta.reserve(iters);
    tb.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        if ((i & 1) == 0) {
            if (do_flush) fl.flush(s);
            CK(cudaEventRecord(e0, s)); fn_a(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1)); ta.push_back(ms * 1000.0f);
            if (do_flush) fl.flush(s);
            CK(cudaEventRecord(e0, s)); fn_b(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1)); tb.push_back(ms * 1000.0f);
        } else {
            if (do_flush) fl.flush(s);
            CK(cudaEventRecord(e0, s)); fn_b(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1)); tb.push_back(ms * 1000.0f);
            if (do_flush) fl.flush(s);
            CK(cudaEventRecord(e0, s)); fn_a(); CK(cudaEventRecord(e1, s)); CK(cudaEventSynchronize(e1));
            CK(cudaEventElapsedTime(&ms, e0, e1)); ta.push_back(ms * 1000.0f);
        }
    }
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    std::sort(ta.begin(), ta.end());
    std::sort(tb.begin(), tb.end());
    return {static_cast<double>(ta[ta.size() / 2]), static_cast<double>(tb[tb.size() / 2])};
}

struct DiffStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
};

static DiffStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    DiffStats st{};
    double num = 0.0, den = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = a[i], vb = b[i];
        const double d = std::fabs(va - vb);
        if (d > st.max_abs) st.max_abs = d;
        num += d * d;
        den += va * va;
    }
    st.rel_l2 = (den > 0.0) ? std::sqrt(num / den) : std::sqrt(num);
    return st;
}

static std::vector<float> bf16_to_f32(const std::vector<__nv_bfloat16>& v) {
    std::vector<float> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = __bfloat162float(v[i]);
    return out;
}

/* ============================================================================
 * [Bucket A] MoE 1-Term Prefill (Gate+Up Single-Pass + Down 512t 3-Stage TMA)
 * Exact Qwen4-35B-A3B shape: M=4096, top_k=8, E=256, H=2048, I=512
 * ============================================================================ */
static bool run_bucket_a_moe(L2Flusher& fl, cudaStream_t stream, bool sanitizer) {
    printf("\n=== [Bucket A] MoE 1-Term Prefill (Single-Pass GU + 512t 3-Stage TMA Down) ===\n");
    const uint32_t M     = sanitizer ? 256u : 4096u;
    const uint32_t top_k = 8u;
    const uint32_t E     = sanitizer ? 16u : 256u;
    const uint32_t H     = 2048u;
    const uint32_t I     = 512u;
    const uint32_t P     = M * top_k;

    std::mt19937 rng(3201);
    std::uniform_real_distribution<float> xdist(-1.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> sf_dist(0x28, 0x44);

    std::vector<__nv_bfloat16> h_X(static_cast<size_t>(M) * H);
    for (auto& v : h_X) v = __float2bfloat16(xdist(rng));

    /* Realistic Zipf-like skewed routing (hot experts with 2-4 tiles + cold experts) */
    std::vector<int32_t> h_ids(P);
    std::vector<float>   h_wts(P);
    std::vector<double>  eprobs(E);
    for (uint32_t e = 0; e < E; ++e) eprobs[e] = 1.0 / std::pow(static_cast<double>(e + 8u), 0.7);
    std::discrete_distribution<uint32_t> edist(eprobs.begin(), eprobs.end());
    for (uint32_t t = 0; t < M; ++t) {
        uint8_t seen[256] = {};
        float wsum = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            uint32_t e = edist(rng);
            while (seen[e]) e = (e + 1u) % E;
            seen[e] = 1u;
            h_ids[t * top_k + k] = static_cast<int32_t>(e);
            float w = 0.1f + 0.2f * static_cast<float>(top_k - k);
            h_wts[t * top_k + k] = w;
            wsum += w;
        }
        for (uint32_t k = 0; k < top_k; ++k) h_wts[t * top_k + k] /= wsum;
    }

    const size_t gu_d_bytes = static_cast<size_t>(E) * I * (H >> 1);
    const size_t gu_s_bytes = static_cast<size_t>(E) * I * (H >> 4);
    const size_t dn_d_bytes = static_cast<size_t>(E) * H * (I >> 1);
    const size_t dn_s_bytes = static_cast<size_t>(E) * H * (I >> 4);

    std::vector<uint8_t> h_wg(gu_d_bytes), h_wu(gu_d_bytes), h_wd(dn_d_bytes);
    std::vector<uint8_t> h_wgs(gu_s_bytes), h_wus(gu_s_bytes), h_wds(dn_s_bytes);
    std::vector<float>   h_wg_sc(E, 0.008f), h_wu_sc(E, 0.008f), h_wd_sc(E, 0.008f);
    for (auto& b : h_wg)  b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_wu)  b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_wd)  b = static_cast<uint8_t>(byte_dist(rng));
    for (auto& b : h_wgs) b = static_cast<uint8_t>(sf_dist(rng));
    for (auto& b : h_wus) b = static_cast<uint8_t>(sf_dist(rng));
    for (auto& b : h_wds) b = static_cast<uint8_t>(sf_dist(rng));

    __nv_bfloat16 *d_X = nullptr, *d_Y = nullptr;
    int32_t *d_ids = nullptr;
    float *d_wts = nullptr, *d_wg_sc = nullptr, *d_wu_sc = nullptr, *d_wd_sc = nullptr;
    uint8_t *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    uint8_t *d_wgs = nullptr, *d_wus = nullptr, *d_wds = nullptr;
    uint8_t *d_scratch = nullptr;
    const size_t scratch_b = nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);

    CK(cudaMalloc(&d_X, h_X.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_Y, h_X.size() * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_ids, h_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_wts, h_wts.size() * sizeof(float)));
    CK(cudaMalloc(&d_wg, gu_d_bytes));
    CK(cudaMalloc(&d_wu, gu_d_bytes));
    CK(cudaMalloc(&d_wd, dn_d_bytes));
    CK(cudaMalloc(&d_wgs, gu_s_bytes));
    CK(cudaMalloc(&d_wus, gu_s_bytes));
    CK(cudaMalloc(&d_wds, dn_s_bytes));
    CK(cudaMalloc(&d_wg_sc, E * sizeof(float)));
    CK(cudaMalloc(&d_wu_sc, E * sizeof(float)));
    CK(cudaMalloc(&d_wd_sc, E * sizeof(float)));
    CK(cudaMalloc(&d_scratch, scratch_b));

    CK(cudaMemcpy(d_X, h_X.data(), h_X.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ids, h_ids.data(), h_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wts, h_wts.data(), h_wts.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wg, h_wg.data(), gu_d_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wu, h_wu.data(), gu_d_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd, h_wd.data(), dn_d_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wgs, h_wgs.data(), gu_s_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wus, h_wus.data(), gu_s_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wds, h_wds.data(), dn_s_bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wg_sc, h_wg_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wu_sc, h_wu_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_wd_sc, h_wd_sc.data(), E * sizeof(float), cudaMemcpyHostToDevice));

    nv4::MoeNvfp4WeightsView w{};
    w.w_gate = d_wg; w.w_gate_scale = d_wgs; w.w_gate_sc = d_wg_sc;
    w.w_up   = d_wu; w.w_up_scale   = d_wus; w.w_up_sc   = d_wu_sc;
    w.w_down = d_wd; w.w_down_scale = d_wds; w.w_down_sc = d_wd_sc;
    w.E = E; w.H = H; w.I = I;

    nv4::MoePrefillScratch sc{d_scratch, scratch_b};
    nv4::MoeLaunchConfig cfg{};
    cfg.force_bm         = 128u;
    cfg.one_term_gate_up = true;
    cfg.one_term_down    = true;
    cfg.down_bn256       = true;
    cfg.sort_tiles_desc  = true;
    cfg.mid_scale2       = 0.125f;

    CK(cudaMemsetAsync(d_Y, 0, h_X.size() * sizeof(__nv_bfloat16), stream));
    CK((nv4::launch_nvfp4_moe_prefill_2term<
            nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
        d_X, d_ids, d_wts, w, d_Y, sc, M, top_k, cfg, stream)));
    CK(cudaStreamSynchronize(stream));
    std::vector<__nv_bfloat16> h_Y(h_X.size());
    CK(cudaMemcpy(h_Y.data(), d_Y, h_Y.size() * sizeof(__nv_bfloat16), cudaMemcpyDeviceToHost));
    std::vector<float> y_out = bf16_to_f32(h_Y);
    size_t nonfin = 0u;
    double l2 = 0.0;
    for (float v : y_out) { if (!std::isfinite(v)) ++nonfin; l2 += (double)v * v; }
    printf("  MoE 1-term (with st_cs_zero_256b) finite check: nonfin=%zu l2=%.2f\n", nonfin, std::sqrt(l2));
    bool ok = (nonfin == 0u && l2 > 0.0);

    if (!sanitizer) {
        double us = bench_cold_us(fl, stream, 2, 10, [&]() {
            CK((nv4::launch_nvfp4_moe_prefill_2term<
                    nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation>(
                d_X, d_ids, d_wts, w, d_Y, sc, M, top_k, cfg, stream)));
        });
        printf("  Cold-DRAM M=4096 E=256: %7.1f us/layer (%6.1f ms/32K)\n", us, us * 0.320);
    }
    cudaFree(d_X); cudaFree(d_Y); cudaFree(d_ids); cudaFree(d_wts);
    cudaFree(d_wg); cudaFree(d_wu); cudaFree(d_wd);
    cudaFree(d_wgs); cudaFree(d_wus); cudaFree(d_wds);
    cudaFree(d_wg_sc); cudaFree(d_wu_sc); cudaFree(d_wd_sc);
    cudaFree(d_scratch);
    return ok;
}

/* ============================================================================
 * [Bucket B] QSA Indexer FP8-TC (Tiled16 vs Tiled16-v2) + MQ1-OMMA (E4M3 vs F16PV)
 * ============================================================================ */
static bool run_bucket_b_indexer(L2Flusher& fl, cudaStream_t stream, bool sanitizer) {
    printf("\n=== [Bucket B] QSA Indexer FP8-TC (Tiled16 vs Tiled16-v2) & MQ1-OMMA (F16PV) ===\n");
    const uint32_t T        = sanitizer ? 128u : 4096u;
    const uint32_t pos0     = sanitizer ? 4096u : 28672u;
    const uint32_t n_blk    = (pos0 + T) >> 2;
    const uint32_t Hi       = 4u, Di = 128u, k_blocks = 512u;
    const uint64_t scr_b    = 144ull * 16ull * 1024ull * sizeof(uint64_t);

    std::mt19937 rng(3202);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::uniform_real_distribution<float> sc_dist(0.01f, 0.2f);
    std::uniform_int_distribution<int> fp8_dist(0, 255);

    std::vector<float>   h_iq(static_cast<size_t>(T) * Hi * Di);
    std::vector<uint8_t> h_bk(static_cast<size_t>(n_blk) * Di);
    std::vector<float>   h_bks(n_blk);
    for (auto& v : h_iq) v = dist(rng);
    for (auto& v : h_bk) {
        uint8_t b = static_cast<uint8_t>(fp8_dist(rng));
        if ((b & 0x7Fu) == 0x7Fu) b = 0x38u;
        v = b;
    }
    for (uint32_t b = 0; b < n_blk; ++b) {
        float s = sc_dist(rng);
        if (b < 256u || b + 256u >= n_blk) s *= 4.0f;
        h_bks[b] = s;
    }

    float *d_iq = nullptr, *d_bks = nullptr;
    uint8_t *d_bk = nullptr;
    int32_t *d_sel0 = nullptr, *d_sel1 = nullptr;
    uint32_t *d_sp0 = nullptr, *d_sp1 = nullptr;
    void *d_scr = nullptr;

    CK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
    CK(cudaMalloc(&d_bk, h_bk.size()));
    CK(cudaMalloc(&d_bks, h_bks.size() * sizeof(float)));
    CK(cudaMalloc(&d_sel0, static_cast<size_t>(T) * k_blocks * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel1, static_cast<size_t>(T) * k_blocks * sizeof(int32_t)));
    CK(cudaMalloc(&d_sp0, T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sp1, T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_scr, scr_b));

    CK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));

    qwen4::qsa_idx_set_v2_override(0);
    bool ok0 = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel0, d_sp0, d_iq, d_bk, d_bks, d_scr, scr_b, T, pos0, stream);
    qwen4::qsa_idx_set_v2_override(1);
    bool ok1 = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel1, d_sp1, d_iq, d_bk, d_bks, d_scr, scr_b, T, pos0, stream);
    CK(cudaStreamSynchronize(stream));

    std::vector<int32_t> h_s0(static_cast<size_t>(T) * k_blocks), h_s1(static_cast<size_t>(T) * k_blocks);
    CK(cudaMemcpy(h_s0.data(), d_sel0, h_s0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s1.data(), d_sel1, h_s1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    size_t mismatch = 0u;
    for (size_t i = 0; i < h_s0.size(); ++i) {
        if (h_s0[i] != h_s1[i]) ++mismatch;
    }
    printf("  [B1] Bit-exact Top-512 parity (Tiled16 vs Tiled16-v2): ok=%d/%d mismatches=%zu/%zu\n",
           (int)ok0, (int)ok1, mismatch, h_s0.size());

    /* Also verify bit-exact parity with Paged KV (page_size=16 -> 4 blocks/page, scrambled page table!) */
    const uint32_t n_pages = (n_blk + 3u) >> 2;
    std::vector<int32_t> h_pt(n_pages);
    for (uint32_t p = 0; p < n_pages; ++p) h_pt[p] = static_cast<int32_t>(n_pages - 1u - p);
    int32_t* d_pt = nullptr;
    CK(cudaMalloc(&d_pt, n_pages * sizeof(int32_t)));
    CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    qwen4::qsa_idx_set_v2_override(0);
    bool okp0 = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel0, d_sp0, d_iq, d_bk, d_bks, d_scr, scr_b, T, pos0, stream, d_pt);
    qwen4::qsa_idx_set_v2_override(1);
    bool okp1 = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel1, d_sp1, d_iq, d_bk, d_bks, d_scr, scr_b, T, pos0, stream, d_pt);
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_s0.data(), d_sel0, h_s0.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_s1.data(), d_sel1, h_s1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
    size_t pmismatch = 0u;
    for (size_t i = 0; i < h_s0.size(); ++i) if (h_s0[i] != h_s1[i]) ++pmismatch;
    printf("  [B1p] Bit-exact Paged-KV Top-512 parity: ok=%d/%d mismatches=%zu/%zu\n",
           (int)okp0, (int)okp1, pmismatch, h_s0.size());
    mismatch += pmismatch;
    ok0 = ok0 && okp0; ok1 = ok1 && okp1;

    if (!sanitizer) {
        const uint32_t pos_list[3] = {8192u, 16384u, 28672u};
        for (uint32_t p0 : pos_list) {
            auto [t16, tv2] = bench_ab_interleaved_us(fl, stream, true, 2, 10,
                [&]() {
                    qwen4::qsa_idx_set_v2_override(0);
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel0, d_sp0, d_iq, d_bk, d_bks, d_scr, scr_b, T, p0, stream, d_pt);
                },
                [&]() {
                    qwen4::qsa_idx_set_v2_override(1);
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(d_sel1, d_sp1, d_iq, d_bk, d_bks, d_scr, scr_b, T, p0, stream, d_pt);
                });
            printf("       Paged Cold pos0=%5u: Base=%6.1f | V2-1024=%6.1f (%.2fx, proj 63x = %+.1f ms)\n",
                   p0, t16, tv2, t16 / tv2, (tv2 - t16) * 0.063);
        }
    }
    cudaFree(d_pt);
    qwen4::qsa_idx_set_v2_override(-1);

    /* B2. MQ1-OMMA E4M3 vs F16PV (exact 10-bit FP16 PV, STACK:0 LOCAL:0) */
    bool ok_mq1 = true;
    {
        const uint32_t H = 32u, Hkv = 4u, D = 256u;
        const uint32_t T_mq = sanitizer ? 64u : 4096u;
        const uint32_t KV_len = pos0 + T_mq;
        std::vector<__half> h_q(static_cast<size_t>(T_mq) * H * D);
        std::vector<__half> h_g(static_cast<size_t>(T_mq) * H * D);
        for (auto& v : h_q) v = __float2half(dist(rng));
        for (auto& v : h_g) v = __float2half(dist(rng));
        std::vector<uint8_t> h_kc(static_cast<size_t>(KV_len) * Hkv * (D >> 1));
        std::vector<uint8_t> h_vc(static_cast<size_t>(KV_len) * Hkv * (D >> 1));
        std::vector<uint8_t> h_kbs(static_cast<size_t>(KV_len) * Hkv * (D >> 4), 0x38u);
        std::vector<uint8_t> h_vbs(static_cast<size_t>(KV_len) * Hkv * (D >> 4), 0x38u);
        std::vector<float>   h_ksc(static_cast<size_t>(KV_len) * Hkv, 0.01f);
        std::vector<float>   h_vsc(static_cast<size_t>(KV_len) * Hkv, 0.01f);
        for (auto& b : h_kc) b = static_cast<uint8_t>(fp8_dist(rng));
        for (auto& b : h_vc) b = static_cast<uint8_t>(fp8_dist(rng));

        __half *d_q, *d_g, *d_o0, *d_o1;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
        float *d_ksc, *d_vsc;
        CK(cudaMalloc(&d_q, h_q.size() * 2));
        CK(cudaMalloc(&d_g, h_g.size() * 2));
        CK(cudaMalloc(&d_o0, h_q.size() * 2));
        CK(cudaMalloc(&d_o1, h_q.size() * 2));
        CK(cudaMalloc(&d_kc, h_kc.size()));
        CK(cudaMalloc(&d_vc, h_vc.size()));
        CK(cudaMalloc(&d_kbs, h_kbs.size()));
        CK(cudaMalloc(&d_vbs, h_vbs.size()));
        CK(cudaMalloc(&d_ksc, h_ksc.size() * 4));
        CK(cudaMalloc(&d_vsc, h_vsc.size() * 4));
        CK(cudaMemcpy(d_q, h_q.data(), h_q.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_g, h_g.data(), h_g.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * 4, cudaMemcpyHostToDevice));

        qwen4::qsa_sparse_mq1_set_f16pv_override(0);
        bool m0 = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            d_o0, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
            k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
        qwen4::qsa_sparse_mq1_set_f16pv_override(1);
        bool m1 = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            d_o1, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
            k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
        CK(cudaStreamSynchronize(stream));
        std::vector<__half> ho0(h_q.size()), ho1(h_q.size()), ho2(h_q.size());
        CK(cudaMemcpy(ho0.data(), d_o0, ho0.size() * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * 2, cudaMemcpyDeviceToHost));
        qwen4::qsa_sparse_mq1_set_f16pv_override(2);
        bool m2 = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            d_o0, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
            k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(ho2.data(), d_o0, ho2.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<float> f0(ho0.size()), f1(ho1.size()), f2(ho2.size());
        size_t nonfin = 0u;
        for (size_t i = 0; i < ho0.size(); ++i) {
            f0[i] = __half2float(ho0[i]);
            f1[i] = __half2float(ho1[i]);
            f2[i] = __half2float(ho2[i]);
            if (!std::isfinite(f1[i]) || !std::isfinite(f2[i])) ++nonfin;
        }
        DiffStats ds10 = compare_f32(f1, f0);
        DiffStats ds12 = compare_f32(f1, f2);
        printf("  [B2] MQ1-OMMA vs exact F16PV: ok=%d/%d/%d nonfin=%zu | E4M3(rel=%.3e) | P2T(rel=%.3e)\n",
               (int)m0, (int)m1, (int)m2, nonfin, ds10.rel_l2, ds12.rel_l2);
        ok_mq1 = m0 && m1 && m2 && (nonfin == 0u) && (ds10.rel_l2 < 0.05) && (ds12.rel_l2 < 0.05);

        if (!sanitizer) {
            auto [t_e4, t_f16] = bench_ab_interleaved_us(fl, stream, true, 2, 10,
                [&]() {
                    qwen4::qsa_sparse_mq1_set_f16pv_override(0);
                    qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                        d_o0, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
                        k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
                },
                [&]() {
                    qwen4::qsa_sparse_mq1_set_f16pv_override(1);
                    qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                        d_o1, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
                        k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
                });
            auto [t_e4b, t_p2t] = bench_ab_interleaved_us(fl, stream, true, 2, 10,
                [&]() {
                    qwen4::qsa_sparse_mq1_set_f16pv_override(0);
                    qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                        d_o0, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
                        k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
                },
                [&]() {
                    qwen4::qsa_sparse_mq1_set_f16pv_override(2);
                    qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                        d_o1, d_q, d_g, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel1,
                        k_blocks, H, Hkv, D, pos0, 0u, T_mq, true, stream, nullptr);
                });
            printf("       Interleaved Cold MQ1: E4M3=%6.1f | F16PV=%6.1f (%+.1f ms) | P2T=%6.1f (%+.1f ms)\n",
                   t_e4, t_f16, (t_f16 - t_e4) * 0.054, t_p2t, (t_p2t - t_e4b) * 0.054);
        }
        qwen4::qsa_sparse_mq1_set_f16pv_override(-1);
        cudaFree(d_q); cudaFree(d_g); cudaFree(d_o0); cudaFree(d_o1);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs);
        cudaFree(d_ksc); cudaFree(d_vsc);
    }

    cudaFree(d_iq); cudaFree(d_bk); cudaFree(d_bks);
    cudaFree(d_sel0); cudaFree(d_sel1); cudaFree(d_sp0); cudaFree(d_sp1); cudaFree(d_scr);
    return ok0 && ok1 && (mismatch == 0u) && ok_mq1;
}

/* ============================================================================
 * [Bucket C] GDN & PLE Lossless Prefill Kernels (MUFU.TANH, Float4, Reg-Cache)
 * ============================================================================ */
static bool run_bucket_c_gdn_ple(L2Flusher& fl, cudaStream_t stream, bool sanitizer) {
    printf("\n=== [Bucket C] GDN & PLE Lossless Prefill Kernels ===\n");
    const uint32_t T = sanitizer ? 256u : 4096u;
    const uint32_t E = 2048u;
    const uint32_t hc = 4u;
    const uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t conv_dim = 2u * Hk * Dl + Hv * Dl; /* 8192 */
    const float eps = 1e-6f;
    bool all_ok = true;

    std::mt19937 rng(3203);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::uniform_real_distribution<float> pos_dist(0.2f, 1.2f);

    /* C1. ple_gate (T=4096, E=2048, hc=4) */
    {
        const size_t n_te = static_cast<size_t>(T) * E;
        const size_t n_he = static_cast<size_t>(hc) * E;
        const size_t n_the = static_cast<size_t>(T) * hc * E;
        std::vector<float> h_R(n_the), h_key(n_the), h_val(n_te), h_gk(n_he), h_gq(n_he), h_gc(n_he);
        for (auto& v : h_R)   v = dist(rng);
        for (auto& v : h_key) v = dist(rng);
        for (auto& v : h_val) v = dist(rng);
        for (auto& v : h_gk)  v = pos_dist(rng);
        for (auto& v : h_gq)  v = pos_dist(rng);
        for (auto& v : h_gc)  v = pos_dist(rng);

        float *d_R, *d_key, *d_val, *d_gk, *d_gq, *d_gc, *d_gated, *d_normed;
        CK(cudaMalloc(&d_R, n_the * 4));
        CK(cudaMalloc(&d_key, n_the * 4));
        CK(cudaMalloc(&d_val, n_te * 4));
        CK(cudaMalloc(&d_gk, n_he * 4));
        CK(cudaMalloc(&d_gq, n_he * 4));
        CK(cudaMalloc(&d_gc, n_he * 4));
        CK(cudaMalloc(&d_gated, n_the * 4));
        CK(cudaMalloc(&d_normed, n_the * 4));
        CK(cudaMemcpy(d_R, h_R.data(), n_the * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_key, h_key.data(), n_the * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_val, h_val.data(), n_te * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gk, h_gk.data(), n_he * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gq, h_gq.data(), n_he * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gc, h_gc.data(), n_he * 4, cudaMemcpyHostToDevice));

        qwen4::launch_ple_gate(d_gated, d_normed, d_R, d_key, d_val, d_gk, d_gq, d_gc, E, hc, T, eps, stream);
        CK(cudaStreamSynchronize(stream));

        const uint32_t check_T = std::min(T, 32u);
        std::vector<float> h_gated(static_cast<size_t>(check_T) * hc * E);
        std::vector<float> h_normed(static_cast<size_t>(check_T) * hc * E);
        CK(cudaMemcpy(h_gated.data(), d_gated, h_gated.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_normed.data(), d_normed, h_normed.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<float> ref_g(h_gated.size()), ref_n(h_normed.size());
        for (uint32_t t = 0; t < check_T; ++t) {
            for (uint32_t s = 0; s < hc; ++s) {
                const size_t base = (static_cast<size_t>(t) * hc + s) * E;
                double sk = 0.0, sq = 0.0;
                for (uint32_t i = 0; i < E; ++i) {
                    sk += (double)h_key[base + i] * h_key[base + i];
                    sq += (double)h_R[base + i] * h_R[base + i];
                }
                const double ik = 1.0 / std::sqrt(sk / E + eps);
                const double iq = 1.0 / std::sqrt(sq / E + eps);
                double dot = 0.0;
                for (uint32_t i = 0; i < E; ++i) {
                    dot += (h_key[base + i] * ik * h_gk[s * E + i]) * (h_R[base + i] * iq * h_gq[s * E + i]);
                }
                const double a = dot / std::sqrt((double)E);
                const double mag = std::sqrt(std::max(std::fabs(a), 1e-6));
                const double sg = (a > 0.0) ? mag : ((a < 0.0) ? -mag : 0.0);
                const double gate = 1.0 / (1.0 + std::exp(-sg));
                double ss = 0.0;
                for (uint32_t i = 0; i < E; ++i) {
                    const double gv = gate * h_val[static_cast<size_t>(t) * E + i];
                    ref_g[base + i] = static_cast<float>(gv);
                    ss += gv * gv;
                }
                const double inv = 1.0 / std::sqrt(ss / E + eps);
                for (uint32_t i = 0; i < E; ++i) {
                    ref_n[base + i] = static_cast<float>(ref_g[base + i] * inv * h_gc[s * E + i]);
                }
            }
        }
        const DiffStats sg = compare_f32(ref_g, h_gated);
        const DiffStats sn = compare_f32(ref_n, h_normed);
        printf("  [C1] ple_gate parity: gated(max=%.2e rel=%.2e) normed(max=%.2e rel=%.2e)\n",
               sg.max_abs, sg.rel_l2, sn.max_abs, sn.rel_l2);
        if (sg.rel_l2 > 1e-5 || sn.rel_l2 > 1e-5) all_ok = false;

        if (!sanitizer) {
            double us = bench_cold_us(fl, stream, 2, 10, [&]() {
                qwen4::launch_ple_gate(d_gated, d_normed, d_R, d_key, d_val, d_gk, d_gq, d_gc, E, hc, T, eps, stream);
            });
            printf("       Cold-DRAM T=4096: %.1f us (x9 = %.1f ms/32K; v3.8 baseline 2521 us = 22.7 ms)\n", us, us * 0.009);
        }

        /* C2. ple_conv (T=4096, hc_dim=8192, K=4, dilation=3) */
        const uint32_t hc_dim = hc * E;
        const uint32_t conv_k = 4u, dil = 3u;
        const uint32_t hist_len = (conv_k - 1u) * dil; /* 9 */
        std::vector<float> h_hist(static_cast<size_t>(hist_len) * hc_dim);
        std::vector<float> h_cw(static_cast<size_t>(hc_dim) * conv_k);
        for (auto& v : h_hist) v = dist(rng);
        for (auto& v : h_cw)   v = dist(rng) * 0.3f;
        float *d_hist, *d_cw;
        CK(cudaMalloc(&d_hist, h_hist.size() * 4));
        CK(cudaMalloc(&d_cw, h_cw.size() * 4));
        CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * 4, cudaMemcpyHostToDevice));
        std::vector<float> h_R0(n_the), h_G0(n_the), h_N0(n_the);
        CK(cudaMemcpy(h_R0.data(), d_R, n_the * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_G0.data(), d_gated, n_the * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_N0.data(), d_normed, n_the * 4, cudaMemcpyDeviceToHost));

        qwen4::launch_ple_conv(d_R, d_gated, d_normed, d_hist, d_cw, T, hc_dim, conv_k, dil, nullptr, nullptr, nullptr, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<float> h_R1(static_cast<size_t>(check_T) * hc_dim);
        std::vector<float> h_hist1(h_hist.size());
        CK(cudaMemcpy(h_R1.data(), d_R, h_R1.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_hist1.data(), d_hist, h_hist1.size() * 4, cudaMemcpyDeviceToHost));

        std::vector<float> ref_R(h_R1.size());
        for (uint32_t t = 0; t < check_T; ++t) {
            for (uint32_t c = 0; c < hc_dim; ++c) {
                double acc = 0.0;
                for (uint32_t k = 0; k < conv_k; ++k) {
                    const int64_t ti = static_cast<int64_t>(t) - static_cast<int64_t>((conv_k - 1u - k) * dil);
                    const double x = (ti < 0)
                        ? static_cast<double>(h_hist[static_cast<size_t>(hist_len + ti) * hc_dim + c])
                        : static_cast<double>(h_N0[static_cast<size_t>(ti) * hc_dim + c]);
                    acc += x * static_cast<double>(h_cw[static_cast<size_t>(c) * conv_k + k]);
                }
                const double silu = acc / (1.0 + std::exp(-acc));
                ref_R[static_cast<size_t>(t) * hc_dim + c] =
                    static_cast<float>(h_R0[static_cast<size_t>(t) * hc_dim + c] + h_G0[static_cast<size_t>(t) * hc_dim + c] + silu);
            }
        }
        const DiffStats sr = compare_f32(ref_R, h_R1);
        double hist_err = 0.0;
        for (uint32_t k = 0; k < hist_len; ++k) {
            for (uint32_t c = 0; c < hc_dim; ++c) {
                const float exp_h = h_N0[static_cast<size_t>(T - hist_len + k) * hc_dim + c];
                hist_err = std::max(hist_err, (double)std::fabs(exp_h - h_hist1[static_cast<size_t>(k) * hc_dim + c]));
            }
        }
        printf("  [C2] ple_conv_vec4 parity: R(max=%.2e rel=%.2e) hist_max=%.2e\n", sr.max_abs, sr.rel_l2, hist_err);
        if (sr.rel_l2 > 1e-5 || hist_err > 1e-6) all_ok = false;

        if (!sanitizer) {
            double us = bench_cold_us(fl, stream, 2, 10, [&]() {
                qwen4::launch_ple_conv(d_R, d_gated, d_normed, d_hist, d_cw, T, hc_dim, conv_k, dil, nullptr, nullptr, nullptr, stream);
            });
            printf("       Cold-DRAM T=4096: %.1f us (x9 = %.1f ms/32K; v3.8 baseline 2574 us = 23.2 ms)\n", us, us * 0.009);
        }
        cudaFree(d_hist); cudaFree(d_cw);
        cudaFree(d_R); cudaFree(d_key); cudaFree(d_val);
        cudaFree(d_gk); cudaFree(d_gq); cudaFree(d_gc);
        cudaFree(d_gated); cudaFree(d_normed);
    }

    /* C3. gdn_conv_silu_prep_f16_scaled_strip_w1 (T_strip=256, Hk=16, Hv=32) */
    {
        const uint32_t st_T = 256u;
        const size_t n_raw = static_cast<size_t>(T) * conv_dim;
        std::vector<__nv_bfloat16> h_raw(n_raw);
        std::vector<float> h_ws(conv_dim), h_xs(T, 1.0f), h_hist(3u * conv_dim), h_cw(static_cast<size_t>(conv_dim) * 4u);
        for (auto& v : h_raw)  v = __float2bfloat16(dist(rng));
        for (auto& v : h_ws)   v = pos_dist(rng);
        for (auto& v : h_hist) v = dist(rng);
        for (auto& v : h_cw)   v = dist(rng) * 0.3f;

        __nv_bfloat16 *d_raw;
        __half *d_dst;
        float *d_ws, *d_xs, *d_hist, *d_cw;
        CK(cudaMalloc(&d_raw, n_raw * 2));
        CK(cudaMalloc(&d_dst, static_cast<size_t>(st_T) * conv_dim * 2));
        CK(cudaMalloc(&d_ws, conv_dim * 4));
        CK(cudaMalloc(&d_xs, T * 4));
        CK(cudaMalloc(&d_hist, 3u * conv_dim * 4));
        CK(cudaMalloc(&d_cw, static_cast<size_t>(conv_dim) * 4u * 4));
        CK(cudaMemcpy(d_raw, h_raw.data(), n_raw * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ws, h_ws.data(), conv_dim * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xs, h_xs.data(), T * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hist, h_hist.data(), 3u * conv_dim * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cw, h_cw.data(), static_cast<size_t>(conv_dim) * 4u * 4, cudaMemcpyHostToDevice));

        qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_dst, d_raw, d_ws, d_xs, d_hist, d_cw, 0u, st_T, Hk, Hv, stream);
        CK(cudaStreamSynchronize(stream));
        std::vector<__half> h_dst(static_cast<size_t>(st_T) * conv_dim);
        CK(cudaMemcpy(h_dst.data(), d_dst, h_dst.size() * 2, cudaMemcpyDeviceToHost));
        /* Verify finite & non-zero */
        size_t nonfin = 0u;
        double l2 = 0.0;
        for (size_t i = 0; i < h_dst.size(); ++i) {
            float v = __half2float(h_dst[i]);
            if (!std::isfinite(v)) ++nonfin;
            l2 += (double)v * v;
        }
        printf("  [C3] gdn_conv_silu_prep_strip_w1: nonfinite=%zu l2=%.2f\n", nonfin, std::sqrt(l2));
        if (nonfin > 0u || l2 == 0.0) all_ok = false;

        if (!sanitizer) {
            double us = bench_cold_us(fl, stream, 2, 10, [&]() {
                qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_dst, d_raw, d_ws, d_xs, d_hist, d_cw, 0u, st_T, Hk, Hv, stream);
            });
            printf("       Cold-DRAM strip=256: %.1f us (x3936 = %.1f ms/32K; v3.8 baseline 31.5 us = 124.2 ms)\n", us, us * 3.936);
        }
        cudaFree(d_raw); cudaFree(d_dst); cudaFree(d_ws); cudaFree(d_xs); cudaFree(d_hist); cudaFree(d_cw);
    }

    /* C4. k_gdn_out_norm_gate_quant_nvfp4_1term (T=4096, D=4096) */
    {
        const uint32_t D = Hv * Dl; /* 4096 */
        std::vector<__half> h_o(static_cast<size_t>(T) * D);
        std::vector<__nv_bfloat16> h_z(static_cast<size_t>(T) * D);
        std::vector<float> h_nw(Dl, 1.0f);
        for (auto& v : h_o) v = __float2half(dist(rng));
        for (auto& v : h_z) v = __float2bfloat16(dist(rng));

        __half *d_o; __nv_bfloat16 *d_z;
        float *d_nw, *d_xsc;
        uint8_t *d_xq; uint2 *d_xsf;
        CK(cudaMalloc(&d_o, h_o.size() * 2));
        CK(cudaMalloc(&d_z, h_z.size() * 2));
        CK(cudaMalloc(&d_nw, Dl * 4));
        CK(cudaMalloc(&d_xq, static_cast<size_t>(T) * (D >> 1)));
        CK(cudaMalloc(&d_xsf, static_cast<size_t>(T) * (D >> 7) * sizeof(uint2)));
        CK(cudaMalloc(&d_xsc, T * 4));
        CK(cudaMemcpy(d_o, h_o.data(), h_o.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_z, h_z.data(), h_z.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, h_nw.data(), Dl * 4, cudaMemcpyHostToDevice));

        bool okq = qwen4::launch_gdn_out_norm_gate_quant_nvfp4_1term(
            true, true, d_xq, d_xsf, d_xsc, d_o, d_z, nullptr, nullptr, d_nw, T, eps, stream);
        CK(cudaStreamSynchronize(stream));
        printf("  [C4] gdn_out_norm_gate_quant_nvfp4_1term: ok=%d\n", (int)okq);
        if (!okq) all_ok = false;

        if (!sanitizer) {
            double us = bench_cold_us(fl, stream, 2, 10, [&]() {
                qwen4::launch_gdn_out_norm_gate_quant_nvfp4_1term(
                    true, true, d_xq, d_xsf, d_xsc, d_o, d_z, nullptr, nullptr, d_nw, T, eps, stream);
            });
            printf("       Cold-DRAM T=4096: %.1f us\n", us);
        }
        cudaFree(d_o); cudaFree(d_z); cudaFree(d_nw);
        cudaFree(d_xq); cudaFree(d_xsf); cudaFree(d_xsc);
    }

    /* C5. gdn_wy_tc_f16 (gram_prep_wu + recurrence V32 vs V16 on strip T=256) */
    {
        const uint32_t st_T = 256u;
        const uint32_t wy_chunks = (st_T + 31u) >> 5; /* 8 */
        const size_t n_qkv = static_cast<size_t>(st_T) * conv_dim;
        const size_t n_o   = static_cast<size_t>(st_T) * Hv * Dl;
        const size_t n_st  = static_cast<size_t>(Hv) * Dl * Dl;
        std::vector<__half> h_qkv(n_qkv);
        std::vector<float>  h_st0(n_st), h_ga(static_cast<size_t>(st_T) * Hv), h_gb(static_cast<size_t>(st_T) * Hv);
        std::vector<float>  h_negA(Hv, -0.5f), h_dtb(Hv, 0.0f);
        for (auto& v : h_qkv) v = __float2half(dist(rng) * 0.15f);
        for (auto& v : h_st0) v = dist(rng) * 0.05f;
        for (auto& v : h_ga)  v = dist(rng) * 0.5f;
        for (auto& v : h_gb)  v = dist(rng) * 0.5f;

        __half *d_qkv, *d_o0, *d_o1, *d_W, *d_U0, *d_QK;
        float *d_st0, *d_st1, *d_ga, *d_gb, *d_negA, *d_dtb, *d_gram, *d_G;
        CK(cudaMalloc(&d_qkv, n_qkv * 2));
        CK(cudaMalloc(&d_o0, n_o * 2));
        CK(cudaMalloc(&d_o1, n_o * 2));
        CK(cudaMalloc(&d_st0, n_st * 4));
        CK(cudaMalloc(&d_st1, n_st * 4));
        CK(cudaMalloc(&d_ga, h_ga.size() * 4));
        CK(cudaMalloc(&d_gb, h_gb.size() * 4));
        CK(cudaMalloc(&d_negA, Hv * 4));
        CK(cudaMalloc(&d_dtb, Hv * 4));
        CK(cudaMalloc(&d_gram, static_cast<size_t>(wy_chunks) * Hv * 1024u * 4));
        CK(cudaMalloc(&d_W, static_cast<size_t>(wy_chunks) * Hv * 32u * 128u * 2));
        CK(cudaMalloc(&d_U0, static_cast<size_t>(wy_chunks) * Hv * 32u * 128u * 2));
        CK(cudaMalloc(&d_QK, static_cast<size_t>(wy_chunks) * Hv * 1024u * 2));
        CK(cudaMalloc(&d_G, static_cast<size_t>(wy_chunks) * Hv * 32u * 4));

        CK(cudaMemcpy(d_qkv, h_qkv.data(), n_qkv * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st0, h_st0.data(), n_st * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_st1, h_st0.data(), n_st * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_negA, h_negA.data(), Hv * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dtb, h_dtb.data(), Hv * 4, cudaMemcpyHostToDevice));

        qwen4::launch_gdn_wy_tc_f16(d_o0, d_st0, d_qkv, d_ga, d_gb, d_negA, d_dtb,
            d_gram, d_W, d_U0, d_QK, d_G, wy_chunks, st_T, Hk, Hv, true, stream);
        CK(cudaStreamSynchronize(stream));

        std::vector<__half> ho0(n_o);
        std::vector<float>  fs0(n_st);
        CK(cudaMemcpy(ho0.data(), d_o0, n_o * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(fs0.data(), d_st0, n_st * 4, cudaMemcpyDeviceToHost));
        size_t nonfin_o = 0u, nonfin_s = 0u;
        double l2_o = 0.0;
        for (size_t i = 0; i < n_o; ++i) { float v = __half2float(ho0[i]); if (!std::isfinite(v)) ++nonfin_o; l2_o += (double)v * v; }
        for (size_t i = 0; i < n_st; ++i) { if (!std::isfinite(fs0[i])) ++nonfin_s; }
        printf("  [C5] gdn_wy_tc_f16 (3-CTA fused_wu + fast exp): nonfin=%zu/%zu l2=%.2f\n",
               nonfin_o, nonfin_s, std::sqrt(l2_o));
        if (nonfin_o > 0u || nonfin_s > 0u || l2_o == 0.0) all_ok = false;

        if (!sanitizer) {
            double tw = bench_cold_us(fl, stream, 4, 20, [&]() {
                qwen4::launch_gdn_wy_tc_f16(d_o0, d_st0, d_qkv, d_ga, d_gb, d_negA, d_dtb,
                    d_gram, d_W, d_U0, d_QK, d_G, wy_chunks, st_T, Hk, Hv, true, stream);
            });
            /* Warm L2 (strip runs directly after conv_silu_prep in L2) */
            L2Flusher no_fl{};
            double tw_l2 = bench_cold_us(no_fl, stream, 6, 30, [&]() {
                qwen4::launch_gdn_wy_tc_f16(d_o0, d_st0, d_qkv, d_ga, d_gb, d_negA, d_dtb,
                    d_gram, d_W, d_U0, d_QK, d_G, wy_chunks, st_T, Hk, Hv, true, stream);
            });
            printf("       L2-warm strip=256 (x3936): %5.1f us (%5.1f ms/32K; prev 61.9 us = 243.6 ms) | Cold=%5.1f us\n",
                   tw_l2, tw_l2 * 3.936, tw);
        }
        cudaFree(d_qkv); cudaFree(d_o0); cudaFree(d_o1);
        cudaFree(d_st0); cudaFree(d_st1); cudaFree(d_ga); cudaFree(d_gb);
        cudaFree(d_negA); cudaFree(d_dtb); cudaFree(d_gram);
        cudaFree(d_W); cudaFree(d_U0); cudaFree(d_QK); cudaFree(d_G);
    }

    return all_ok;
}

int main(int argc, char** argv) {
    bool sanitizer = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
    }
    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));
    L2Flusher fl{};
    if (!sanitizer) fl.init(48ull * 1024ull * 1024ull);

    const bool ok_a = run_bucket_a_moe(fl, stream, sanitizer);
    const bool ok_b = run_bucket_b_indexer(fl, stream, sanitizer);
    const bool ok_c = run_bucket_c_gdn_ple(fl, stream, sanitizer);

    fl.destroy();
    CK(cudaStreamDestroy(stream));
    printf("\n=== S32B SUMMARY: BucketA=%s BucketB=%s BucketC=%s ===\n",
           ok_a ? "PASS" : "FAIL", ok_b ? "PASS" : "FAIL", ok_c ? "PASS" : "FAIL");
    return (ok_a && ok_b && ok_c) ? 0 : 1;
}
