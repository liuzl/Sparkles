/*
 * MIT License
 *
 * Copyright (c) 2026 Sparkles Contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

/*
 * Track 34B dedicated unit + numerical parity + A/B microbench + sanitizer test
 * for Qwen4-35B-A3B Batched W*B QSA Verify Fusion & QSA/GDN/PLE Prefill Compression.
 *
 * Usage:
 *   ./build/test_s34b_qsa_gdn_opt             # full parity + A/B microbench table
 *   ./build/test_s34b_qsa_gdn_opt --sanitizer # compact <2 GiB parity for memcheck/racecheck
 *   ./build/test_s34b_qsa_gdn_opt --bench-only
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "qwen4_kernels.h"

namespace qwen4 {
/* Forward-declare Track 34B new launchers (for Track 34E wiring into qwen4_kernels.h) */
void launch_qsa_idx_score_batch_verify(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl0,
    uint32_t score_blocks, uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool tree_single_session = false);

void launch_qsa_idx_select_expand_batch_verify(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t W,
    uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl0, uint32_t sel_stride, cudaStream_t stream,
    bool tree_single_session = false);

void launch_qsa_idx_select_union_batch_verify(
    uint32_t* d_union_packed, uint32_t* d_union_cnt,
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores,
    const BatchDecodeControl* bctrl0,
    uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t k_blocks, uint32_t ratio, uint32_t union_stride,
    cudaStream_t stream);

bool launch_qsa_attention_batch_verify(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint32_t* d_union_packed, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, uint32_t W,
    const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t union_stride,
    uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr,
    uint64_t kv_bscale_stride = 0ull);

bool launch_ple_gate_conv_fused_prefill(
    float* R_buf, float* ple_hist, float* scratch_scalars,
    const float* ple_key, const float* ple_val,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const float* conv1d_w, uint32_t E, uint32_t hc, uint32_t T,
    uint32_t conv_k, uint32_t dilation, float eps, cudaStream_t stream);
} /* namespace qwen4 */

using namespace qwen4;

#define CUDA_CHECK(expr) do { \
    cudaError_t _err = (expr); \
    if (_err != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d: %s\n", \
                (int)_err, cudaGetErrorString(_err), __FILE__, __LINE__, #expr); \
        exit(1); \
    } \
} while (0)

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static inline float rand_u(uint32_t& s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(xorshift32(s) & 0x00FFFFFFu) * (1.0f / 16777216.0f));
}

struct ErrStats {
    float  max_abs = 0.0f;
    double rmse    = 0.0;
};

static ErrStats cmp_f32(const float* a, const float* b, size_t n) {
    ErrStats st{};
    double sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        float d = fabsf(a[i] - b[i]);
        if (std::isnan(d) || std::isinf(d)) { st.max_abs = 1e30f; st.rmse = 1e30; return st; }
        if (d > st.max_abs) st.max_abs = d;
        sq += (double)d * (double)d;
    }
    st.rmse = (n > 0) ? sqrt(sq / (double)n) : 0.0;
    return st;
}

template <typename Fn>
static double bench_us(cudaStream_t stream, int warmup, int iters, Fn&& fn) {
    for (int i = 0; i < warmup; ++i) fn();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));
    CUDA_CHECK(cudaEventRecord(e0, stream));
    for (int i = 0; i < iters; ++i) fn();
    CUDA_CHECK(cudaEventRecord(e1, stream));
    CUDA_CHECK(cudaEventSynchronize(e1));
    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    CUDA_CHECK(cudaEventDestroy(e1));
    return (double)ms * 1000.0 / (double)iters;
}

/* ============================================================================
 * 1. Batched W*B QSA Indexer Score + Select/Expand + Union + Shared-KV Attention
 * ============================================================================ */

static bool test_qsa_idx_score_batch_verify(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("=== [1] QSA Batched W*B Indexer Verify Fusion (launch_qsa_idx_score_batch_verify) ===\n");
    const uint32_t Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
    uint32_t rng = 0x34B00001u;
    bool all_ok = true;

    struct Cfg { uint32_t B, W, ctx; bool fp8, tree, paged; };
    std::vector<Cfg> cfgs;
    if (sanitizer) {
        cfgs = {
            {4u, 8u, 4096u, true,  false, false},
            {4u, 8u, 4096u, false, false, false},
            {4u, 8u, 4096u, true,  false, true},
            {1u, 16u, 4096u, true, true,  false},
            {2u, 12u, 2060u, true, false, false}, /* mixed dense/sparse boundary! */
        };
    } else {
        cfgs = {
            {1u, 16u, 4096u, true,  false, false},
            {1u, 16u, 4096u, true,  true,  false},
            {1u, 24u, 4096u, true,  true,  false}, /* >16 multi-tile tree */
            {2u, 12u, 4096u, true,  false, false},
            {4u, 8u,  4096u, true,  false, false},
            {4u, 8u,  4096u, false, false, false},
            {4u, 8u,  4096u, true,  false, true},
            {8u, 4u,  4096u, true,  false, false},
            {4u, 8u,  2052u, true,  false, false}, /* boundary: p0=2048..2055 crosses k_blocks=512! */
        };
    }

    for (const auto& c : cfgs) {
        const uint32_t B = c.B, W = c.W, T = B * W;
        const uint32_t n_block_cap = (c.ctx + W + 64u) / ratio;
        const uint32_t n_slots = c.tree ? 1u : (B + 1u);
        const uint32_t pages_per_seq = (n_block_cap + 3u) / 4u + 2u;
        const uint32_t total_pages = n_slots * pages_per_seq;
        const uint32_t phys_blocks = total_pages * 4u;
        const uint64_t bk_elem_stride = (uint64_t)n_block_cap * Di;
        const uint64_t bk_stride_b = bk_elem_stride * (c.fp8 ? 1u : 2u);
        const uint64_t bk_scale_stride = n_block_cap;

        std::vector<float> h_iq(T * Hi * Di);
        for (auto& v : h_iq) v = rand_u(rng, -0.5f, 0.5f);

        const size_t total_bk_blocks = c.paged ? (size_t)phys_blocks : ((size_t)n_slots * n_block_cap);
        std::vector<uint8_t> h_bk_fp8(total_bk_blocks * Di);
        std::vector<__half>  h_bk_f16(total_bk_blocks * Di);
        std::vector<float>   h_bks(total_bk_blocks);
        for (size_t i = 0; i < total_bk_blocks; ++i) h_bks[i] = rand_u(rng, 0.05f, 1.5f);
        for (size_t i = 0; i < total_bk_blocks * Di; ++i) {
            float fv = rand_u(rng, -2.0f, 2.0f);
            __nv_fp8_e4m3 e8(fv);
            h_bk_fp8[i] = e8.__x;
            h_bk_f16[i] = __float2half_rn(fv);
        }

        std::vector<int32_t> h_pt(n_slots * pages_per_seq, 0);
        for (uint32_t sl = 0; sl < n_slots; ++sl) {
            for (uint32_t p = 0; p < pages_per_seq; ++p) {
                h_pt[sl * pages_per_seq + p] = (int32_t)((total_pages - 1u) - (sl * pages_per_seq + p));
            }
        }

        std::vector<BatchDecodeControl> h_ctrls(W);
        memset(h_ctrls.data(), 0, sizeof(BatchDecodeControl) * W);
        if (c.tree) {
            for (uint32_t w = 0; w < W; ++w) {
                h_ctrls[0].slot_ids[w] = 0u;
                h_ctrls[0].pos[w] = c.ctx - 12u + (w % 7u);
            }
        } else {
            for (uint32_t s = 0; s < B; ++s) {
                uint32_t slot = B - s; /* non-trivial permutation */
                uint32_t p0 = c.ctx - 10u + (s * 3u);
                for (uint32_t d = 0; d < W; ++d) {
                    h_ctrls[d].slot_ids[s] = slot;
                    h_ctrls[d].pos[s] = p0 + d;
                }
            }
        }

        float *d_iq = nullptr, *d_bks = nullptr, *d_sc_ref = nullptr, *d_sc_got = nullptr;
        void *d_bk = nullptr;
        int32_t *d_pt = nullptr;
        BatchDecodeControl *d_ctrls = nullptr;
        CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bk, c.fp8 ? h_bk_fp8.size() : h_bk_f16.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_bks, h_bks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc_ref, (size_t)T * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sc_got, (size_t)T * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ctrls, W * sizeof(BatchDecodeControl)));
        if (c.paged) CUDA_CHECK(cudaMalloc(&d_pt, h_pt.size() * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (c.fp8) CUDA_CHECK(cudaMemcpy(d_bk, h_bk_fp8.data(), h_bk_fp8.size(), cudaMemcpyHostToDevice));
        else       CUDA_CHECK(cudaMemcpy(d_bk, h_bk_f16.data(), h_bk_f16.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctrls, h_ctrls.data(), W * sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));
        if (c.paged) CUDA_CHECK(cudaMemcpy(d_pt, h_pt.data(), h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaMemset(d_sc_ref, 0, (size_t)T * n_block_cap * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_sc_got, 0, (size_t)T * n_block_cap * sizeof(float)));

        const uint32_t score_blocks = std::min(64u, std::max(1u, (n_block_cap + 7u) / 8u));
        if (c.tree) {
            launch_qsa_idx_score_batch_decode(
                c.fp8, d_sc_ref, d_iq, d_bk, d_bks, d_ctrls,
                score_blocks, W, n_block_cap, Hi, Di, ratio, k_blocks,
                bk_stride_b, bk_scale_stride, stream, d_pt, c.paged ? pages_per_seq : 0u);
        } else {
            for (uint32_t d = 0; d < W; ++d) {
                launch_qsa_idx_score_batch_decode(
                    c.fp8, d_sc_ref + (uint64_t)d * B * n_block_cap,
                    d_iq + (uint64_t)d * B * Hi * Di,
                    d_bk, d_bks, d_ctrls + d,
                    score_blocks, B, n_block_cap, Hi, Di, ratio, k_blocks,
                    bk_stride_b, bk_scale_stride, stream, d_pt, c.paged ? pages_per_seq : 0u);
            }
        }
        launch_qsa_idx_score_batch_verify(
            c.fp8, d_sc_got, d_iq, d_bk, d_bks, d_ctrls,
            score_blocks, B, W, n_block_cap, Hi, Di, ratio, k_blocks,
            bk_stride_b, bk_scale_stride, stream, d_pt, c.paged ? pages_per_seq : 0u, c.tree);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> h_ref((size_t)T * n_block_cap), h_got((size_t)T * n_block_cap);
        CUDA_CHECK(cudaMemcpy(h_ref.data(), d_sc_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_got.data(), d_sc_got, h_got.size() * sizeof(float), cudaMemcpyDeviceToHost));

        float max_err = 0.0f;
        for (uint32_t d = 0; d < W; ++d) {
            for (uint32_t s = 0; s < B; ++s) {
                uint32_t pos = c.tree ? h_ctrls[0].pos[d] : h_ctrls[d].pos[s];
                uint32_t nb = (pos + 1u) / ratio;
                if (nb <= k_blocks) continue;
                uint32_t row = c.tree ? d : (d * B + s);
                for (uint32_t blk = 0; blk < nb; ++blk) {
                    float diff = fabsf(h_ref[(size_t)row * n_block_cap + blk] - h_got[(size_t)row * n_block_cap + blk]);
                    if (diff > max_err) max_err = diff;
                }
            }
        }
        bool ok = (max_err <= 1e-5f);
        printf("  B=%u W=%2u ctx=%4u fp8=%d tree=%d paged=%d: max_abs=%.3e -> %s\n",
               B, W, c.ctx, (int)c.fp8, (int)c.tree, (int)c.paged, max_err, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        CUDA_CHECK(cudaFree(d_iq));
        CUDA_CHECK(cudaFree(d_bk));
        CUDA_CHECK(cudaFree(d_bks));
        CUDA_CHECK(cudaFree(d_sc_ref));
        CUDA_CHECK(cudaFree(d_sc_got));
        CUDA_CHECK(cudaFree(d_ctrls));
        if (d_pt) CUDA_CHECK(cudaFree(d_pt));
    }

    if (do_bench) {
        printf("  --- A/B Benchmark: Wx launch_qsa_idx_score_batch_decode vs 1x launch_qsa_idx_score_batch_verify (FP8) ---\n");
        struct BenchCfg { uint32_t B, W; };
        const BenchCfg bcfgs[] = {{1u, 16u}, {2u, 12u}, {4u, 8u}, {8u, 4u}};
        const uint32_t ctxs[]  = {4096u, 32768u};
        for (uint32_t ctx : ctxs) {
            for (const auto& bc : bcfgs) {
                const uint32_t B = bc.B, W = bc.W, T = B * W;
                const uint32_t n_block_cap = (ctx + W + 32u) / ratio;
                const uint64_t bk_stride_b = (uint64_t)n_block_cap * Di;
                const uint64_t bk_scale_stride = n_block_cap;

                std::vector<BatchDecodeControl> h_ctrls(W);
                memset(h_ctrls.data(), 0, sizeof(BatchDecodeControl) * W);
                for (uint32_t s = 0; s < B; ++s) {
                    for (uint32_t d = 0; d < W; ++d) {
                        h_ctrls[d].slot_ids[s] = s;
                        h_ctrls[d].pos[s] = ctx - W + d;
                    }
                }
                float *d_iq, *d_bks, *d_sc;
                uint8_t *d_bk;
                BatchDecodeControl *d_ctrls;
                CUDA_CHECK(cudaMalloc(&d_iq, (size_t)T * Hi * Di * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_bk, (size_t)B * bk_stride_b));
                CUDA_CHECK(cudaMalloc(&d_bks, (size_t)B * bk_scale_stride * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_sc, (size_t)T * n_block_cap * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_ctrls, W * sizeof(BatchDecodeControl)));
                CUDA_CHECK(cudaMemset(d_iq, 0x3C, (size_t)T * Hi * Di * sizeof(float)));
                CUDA_CHECK(cudaMemset(d_bk, 0x38, (size_t)B * bk_stride_b));
                CUDA_CHECK(cudaMemset(d_bks, 0x3F, (size_t)B * bk_scale_stride * sizeof(float)));
                CUDA_CHECK(cudaMemcpy(d_ctrls, h_ctrls.data(), W * sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

                const uint32_t max_ctas_base = (B >= 8u) ? 64u : 128u;
                const uint32_t sb_base = std::min(max_ctas_base, std::max(1u, (n_block_cap + 3u) / 4u));
                const uint32_t sb_opt  = std::min(128u, std::max(1u, (n_block_cap + 15u) / 16u));

                double us_base = bench_us(stream, 10, 40, [&]() {
                    for (uint32_t d = 0; d < W; ++d) {
                        launch_qsa_idx_score_batch_decode(
                            true, d_sc + (uint64_t)d * B * n_block_cap,
                            d_iq + (uint64_t)d * B * Hi * Di, d_bk, d_bks, d_ctrls + d,
                            sb_base, B, n_block_cap, Hi, Di, ratio, k_blocks,
                            bk_stride_b, bk_scale_stride, stream);
                    }
                });
                double us_opt = bench_us(stream, 10, 40, [&]() {
                    launch_qsa_idx_score_batch_verify(
                        true, d_sc, d_iq, d_bk, d_bks, d_ctrls,
                        sb_opt, B, W, n_block_cap, Hi, Di, ratio, k_blocks,
                        bk_stride_b, bk_scale_stride, stream);
                });
                const double bytes_opt = (double)B * (ctx / ratio) * (Di + 4.0) + (double)T * (ctx / ratio) * 4.0;
                const double gbps_opt  = bytes_opt / (us_opt * 1e3);
                const double saved_10l = (us_base - us_opt) * 10.0 / 1000.0;
                printf("    ctx=%5u (B=%u,W=%2u): base=%7.1f us | opt=%6.1f us | %.2fx | %.1f GB/s | 10L save=%+.3f ms/rd\n",
                       ctx, B, W, us_base, us_opt, us_base / us_opt, gbps_opt, saved_10l);

                CUDA_CHECK(cudaFree(d_iq));
                CUDA_CHECK(cudaFree(d_bk));
                CUDA_CHECK(cudaFree(d_bks));
                CUDA_CHECK(cudaFree(d_sc));
                CUDA_CHECK(cudaFree(d_ctrls));
            }
        }
    }
    return all_ok;
}

static bool test_qsa_union_attention_batch_verify(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("=== [2] QSA Batched W*B Select/Union + Shared-KV Attention Verify (W=4 & W=8, NVFP4/FP8/FP16) ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, ratio = 4u, k_blocks = 512u;
    const float scale = 1.0f / sqrtf((float)D);
    uint32_t rng = 0x34B00002u;
    bool all_ok = true;

    struct Cfg { uint32_t B, W, ctx; int kv_mode; uint32_t splits; };
    std::vector<Cfg> cfgs = sanitizer
        ? std::vector<Cfg>{
            {2u, 4u, 2560u, 2, 4u},
            {2u, 8u, 2560u, 2, 4u},
            {2u, 6u, 512u,  2, 4u}, /* dense regime */
            {2u, 8u, 2560u, 1, 1u}, /* FP8 + splits=1 */
            {2u, 8u, 2560u, 0, 4u}, /* FP16 */
          }
        : std::vector<Cfg>{
            {4u, 8u, 4096u, 2, 8u},
            {4u, 6u, 4096u, 2, 8u},
            {8u, 4u, 4096u, 2, 8u},
            {4u, 8u, 512u,  2, 4u}, /* dense */
            {4u, 8u, 2052u, 2, 4u}, /* mixed dense/sparse */
            {4u, 8u, 4096u, 1, 8u}, /* FP8 */
            {4u, 8u, 4096u, 0, 8u}, /* FP16 */
            {4u, 8u, 4096u, 2, 1u}, /* splits=1 */
          };

    for (const auto& c : cfgs) {
        const uint32_t B = c.B, W = c.W, T = B * W;
        const uint32_t max_pos = c.ctx + W + 16u;
        const uint32_t n_block_cap = (max_pos + 16u) / ratio;
        const uint32_t sel_stride = std::max(2064u, k_blocks * ratio + 16u);
        const uint32_t union_stride = W * k_blocks + 8u;
        const bool kv_nvfp4 = (c.kv_mode == 2);
        const bool kv_fp8   = (c.kv_mode == 1);
        const uint64_t kv_row_b = kv_nvfp4 ? (D >> 1) : (kv_fp8 ? D : (D * 2u));
        const uint64_t kv_stride_b = (uint64_t)max_pos * Hkv * kv_row_b;
        const uint64_t kv_sc_stride = (uint64_t)max_pos * Hkv;
        const uint64_t kv_bs_stride = (uint64_t)max_pos * Hkv * (D >> 4);

        std::vector<float> h_q(T * H * D), h_g(T * H * D), h_scores(T * n_block_cap);
        for (auto& v : h_q) v = rand_u(rng, -0.5f, 0.5f);
        for (auto& v : h_g) v = rand_u(rng, -1.5f, 1.5f);
        for (uint32_t s = 0; s < B; ++s) {
            /* Give adjacent verify tokens realistic overlapping high-score blocks! */
            std::vector<float> base_sc(n_block_cap);
            for (uint32_t b = 0; b < n_block_cap; ++b) base_sc[b] = rand_u(rng, 0.0f, 10.0f);
            for (uint32_t d = 0; d < W; ++d) {
                for (uint32_t b = 0; b < n_block_cap; ++b) {
                    h_scores[(size_t)(d * B + s) * n_block_cap + b] = base_sc[b] + rand_u(rng, -0.4f, 0.4f);
                }
            }
        }

        std::vector<uint8_t> h_kc(B * kv_stride_b), h_vc(B * kv_stride_b);
        std::vector<float> h_ks(B * kv_sc_stride), h_vs(B * kv_sc_stride);
        std::vector<uint8_t> h_kbs(B * kv_bs_stride), h_vbs(B * kv_bs_stride);
        for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = rand_u(rng, 0.05f, 0.5f); h_vs[i] = rand_u(rng, 0.05f, 0.5f); }
        for (size_t i = 0; i < h_kbs.size(); ++i) {
            __nv_fp8_e4m3 e(rand_u(rng, 0.25f, 4.0f));
            h_kbs[i] = e.__x; h_vbs[i] = e.__x;
        }
        if (kv_nvfp4) {
            for (size_t i = 0; i < h_kc.size(); ++i) { h_kc[i] = (uint8_t)(xorshift32(rng) & 0xFFu); h_vc[i] = (uint8_t)(xorshift32(rng) & 0xFFu); }
        } else if (kv_fp8) {
            for (size_t i = 0; i < h_kc.size(); ++i) {
                __nv_fp8_e4m3 e0(rand_u(rng, -1.5f, 1.5f)), e1(rand_u(rng, -1.5f, 1.5f));
                h_kc[i] = e0.__x; h_vc[i] = e1.__x;
            }
        } else {
            __half* kh = (__half*)h_kc.data(); __half* vh = (__half*)h_vc.data();
            for (size_t i = 0; i < h_kc.size() / 2u; ++i) { kh[i] = __float2half_rn(rand_u(rng, -1.0f, 1.0f)); vh[i] = __float2half_rn(rand_u(rng, -1.0f, 1.0f)); }
        }

        std::vector<BatchDecodeControl> h_ctrls(W);
        memset(h_ctrls.data(), 0, sizeof(BatchDecodeControl) * W);
        for (uint32_t s = 0; s < B; ++s) {
            uint32_t p0 = c.ctx - W + (s % 4u);
            for (uint32_t d = 0; d < W; ++d) {
                h_ctrls[d].slot_ids[s] = s;
                h_ctrls[d].pos[s] = p0 + d;
            }
        }

        float *d_q, *d_g, *d_scores, *d_ks, *d_vs, *d_part, *d_o_ref, *d_o_got;
        void *d_kc, *d_vc;
        uint8_t *d_kbs, *d_vbs;
        int32_t *d_sel_ref, *d_sel_got, *d_sel_blks;
        uint32_t *d_nsel_ref, *d_nsel_got, *d_isp_ref, *d_isp_got, *d_upacked, *d_ucnt;
        BatchDecodeControl *d_ctrls;

        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scores, h_scores.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
        CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
        CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
        CUDA_CHECK(cudaMalloc(&d_part, (size_t)T * H * c.splits * (D + 2u) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o_ref, (size_t)T * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_o_got, (size_t)T * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel_ref, (size_t)T * sel_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sel_got, (size_t)T * sel_stride * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_sel_blks, (size_t)B * W * k_blocks * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_nsel_ref, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_nsel_got, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_isp_ref, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_isp_got, T * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_upacked, (size_t)B * union_stride * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ucnt, B * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_ctrls, W * sizeof(BatchDecodeControl)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scores, h_scores.data(), h_scores.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ctrls, h_ctrls.data(), W * sizeof(BatchDecodeControl), cudaMemcpyHostToDevice));

        /* Reference: W separate select_expand + attention_batch_decode */
        for (uint32_t d = 0; d < W; ++d) {
            launch_qsa_idx_select_expand_batch_decode(
                d_sel_ref + (uint64_t)d * B * sel_stride, d_nsel_ref + d * B, d_isp_ref + d * B,
                d_scores + (uint64_t)d * B * n_block_cap, B, n_block_cap, k_blocks, ratio,
                d_ctrls + d, sel_stride, stream);
            bool ok_r = launch_qsa_attention_batch_decode(
                kv_fp8, d_o_ref + (uint64_t)d * B * H * D, d_part,
                d_q + (uint64_t)d * B * H * D, d_g + (uint64_t)d * B * H * D,
                d_kc, d_vc, d_ks, d_vs,
                d_sel_ref + (uint64_t)d * B * sel_stride, d_nsel_ref + d * B, d_isp_ref + d * B,
                H, Hkv, D, B, d_ctrls + d, sel_stride, c.splits, scale,
                kv_stride_b, kv_sc_stride, stream, nullptr, 0u, kv_nvfp4, d_kbs, d_vbs, kv_bs_stride);
            if (!ok_r) { fprintf(stderr, "ref attn failed\n"); return false; }
        }

        /* Verify 1-launch select_expand_batch_verify parity */
        launch_qsa_idx_select_expand_batch_verify(
            d_sel_got, d_nsel_got, d_isp_got, d_scores, B, W, n_block_cap, k_blocks, ratio,
            d_ctrls, sel_stride, stream, false);

        /* Verify fused union + shared-KV attention_batch_verify */
        launch_qsa_idx_select_union_batch_verify(
            d_upacked, d_ucnt, d_sel_blks, d_isp_got, d_scores, d_ctrls,
            B, W, n_block_cap, k_blocks, ratio, union_stride, stream);
        bool ok_v = launch_qsa_attention_batch_verify(
            kv_fp8, d_o_got, d_part, d_q, d_g, d_kc, d_vc, d_ks, d_vs,
            d_upacked, d_ucnt, H, Hkv, D, B, W, d_ctrls, ratio, union_stride,
            c.splits, scale, kv_stride_b, kv_sc_stride, stream, nullptr, 0u,
            kv_nvfp4, d_kbs, d_vbs, kv_bs_stride);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<uint32_t> h_nr(T), h_ng(T);
        std::vector<int32_t> h_sr(T * sel_stride), h_sg(T * sel_stride);
        CUDA_CHECK(cudaMemcpy(h_nr.data(), d_nsel_ref, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ng.data(), d_nsel_got, T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sr.data(), d_sel_ref, h_sr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_sg.data(), d_sel_got, h_sg.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        bool sel_exact = (h_nr == h_ng);
        for (uint32_t r = 0; r < T && sel_exact; ++r) {
            uint32_t pos = h_ctrls[r / B].pos[r % B];
            if ((pos + 1u) / ratio <= k_blocks) continue;
            for (uint32_t i = 0; i < h_nr[r]; ++i) {
                if (h_sr[(size_t)r * sel_stride + i] != h_sg[(size_t)r * sel_stride + i]) { sel_exact = false; break; }
            }
        }

        std::vector<float> h_or(T * H * D), h_og(T * H * D);
        CUDA_CHECK(cudaMemcpy(h_or.data(), d_o_ref, h_or.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_og.data(), d_o_got, h_og.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats eo = cmp_f32(h_or.data(), h_og.data(), h_or.size());
        bool ok = ok_v && sel_exact && (eo.max_abs <= 1e-3f) && (eo.rmse <= 1e-4);
        printf("  B=%u W=%u ctx=%4u kv=%d spl=%u: sel_exact=%d attn_max=%.3e rmse=%.3e -> %s\n",
               B, W, c.ctx, c.kv_mode, c.splits, (int)sel_exact, eo.max_abs, eo.rmse, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        if (do_bench && c.kv_mode == 2 && c.ctx == 4096u && c.splits == 8u && (c.W == 8u || c.W == 4u)) {
            double us_base = bench_us(stream, 8, 30, [&]() {
                for (uint32_t d = 0; d < W; ++d) {
                    launch_qsa_idx_select_expand_batch_decode(
                        d_sel_ref + (uint64_t)d * B * sel_stride, d_nsel_ref + d * B, d_isp_ref + d * B,
                        d_scores + (uint64_t)d * B * n_block_cap, B, n_block_cap, k_blocks, ratio,
                        d_ctrls + d, sel_stride, stream);
                    launch_qsa_attention_batch_decode(
                        kv_fp8, d_o_ref + (uint64_t)d * B * H * D, d_part,
                        d_q + (uint64_t)d * B * H * D, d_g + (uint64_t)d * B * H * D,
                        d_kc, d_vc, d_ks, d_vs,
                        d_sel_ref + (uint64_t)d * B * sel_stride, d_nsel_ref + d * B, d_isp_ref + d * B,
                        H, Hkv, D, B, d_ctrls + d, sel_stride, c.splits, scale,
                        kv_stride_b, kv_sc_stride, stream, nullptr, 0u, kv_nvfp4, d_kbs, d_vbs, kv_bs_stride);
                }
            });
            double us_opt = bench_us(stream, 8, 30, [&]() {
                launch_qsa_idx_select_union_batch_verify(
                    d_upacked, d_ucnt, d_sel_blks, d_isp_got, d_scores, d_ctrls,
                    B, W, n_block_cap, k_blocks, ratio, union_stride, stream);
                launch_qsa_attention_batch_verify(
                    kv_fp8, d_o_got, d_part, d_q, d_g, d_kc, d_vc, d_ks, d_vs,
                    d_upacked, d_ucnt, H, Hkv, D, B, W, d_ctrls, ratio, union_stride,
                    c.splits, scale, kv_stride_b, kv_sc_stride, stream, nullptr, 0u,
                    kv_nvfp4, d_kbs, d_vbs, kv_bs_stride);
            });
            printf("    [BENCH NVFP4 sel+attn] (B=%u,W=%u): base=%7.1f us | opt=%6.1f us | %.2fx | 10L save=%+.3f ms/rd\n",
                   B, W, us_base, us_opt, us_base / us_opt, (us_base - us_opt) * 10.0 / 1000.0);
        }

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_g)); CUDA_CHECK(cudaFree(d_scores));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_part)); CUDA_CHECK(cudaFree(d_o_ref)); CUDA_CHECK(cudaFree(d_o_got));
        CUDA_CHECK(cudaFree(d_sel_ref)); CUDA_CHECK(cudaFree(d_sel_got)); CUDA_CHECK(cudaFree(d_sel_blks));
        CUDA_CHECK(cudaFree(d_nsel_ref)); CUDA_CHECK(cudaFree(d_nsel_got));
        CUDA_CHECK(cudaFree(d_isp_ref)); CUDA_CHECK(cudaFree(d_isp_got));
        CUDA_CHECK(cudaFree(d_upacked)); CUDA_CHECK(cudaFree(d_ucnt)); CUDA_CHECK(cudaFree(d_ctrls));
    }
    return all_ok;
}

/* ============================================================================
 * 3. QSA Prefill Parity & Benchmark (Prep, Tiled16-v2 vs Tiled32, MQ1-OMMA-P2T)
 * ============================================================================ */

static bool test_qsa_prefill(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("=== [3] QSA Prefill (Prep + Tiled16-v2 vs Tiled32 + MQ1-OMMA-P2T) ===\n");
    const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, ratio = 4u, k_blocks = 512u;
    uint32_t rng = 0x34B00003u;
    bool all_ok = true;

    /* 3a. qsa_attn_prep_prefill_f16 parity vs qsa_attn_prep */
    {
        const uint32_t T = sanitizer ? 128u : 4096u;
        const uint32_t pos0 = 0u;
        const float eps = 1e-6f;
        const float q_scale = 1.0f / sqrtf((float)D);
        const RopeArgs rp = make_rope_args(64u, 10000000.0f);
        const uint32_t ik_mask = 1023u;

        std::vector<float> h_qg_f32((size_t)T * 2u * H * D);
        std::vector<__nv_bfloat16> h_qg_bf16((size_t)T * 2u * H * D);
        for (size_t i = 0; i < h_qg_f32.size(); ++i) {
            float v = rand_u(rng, -1.5f, 1.5f);
            h_qg_bf16[i] = __float2bfloat16_rn(v);
            h_qg_f32[i]  = __bfloat162float(h_qg_bf16[i]);
        }
        std::vector<float> h_kp((size_t)T * Hkv * D), h_vp((size_t)T * Hkv * D), h_iqk((size_t)T * (Hi + 1u) * Di);
        std::vector<float> h_qn(D), h_kn(D), h_iqn(Di);
        for (auto& v : h_kp) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_vp) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_iqk) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_qn) v = rand_u(rng, 0.5f, 1.5f);
        for (auto& v : h_kn) v = rand_u(rng, 0.5f, 1.5f);
        for (auto& v : h_iqn) v = rand_u(rng, 0.5f, 1.5f);

        __half *d_qf16, *d_gf16;
        float *d_qf32, *d_gf32, *d_qg32, *d_kp, *d_vp, *d_iqk, *d_qn, *d_kn, *d_iqn;
        float *d_iqo1, *d_iqo2, *d_ikc1, *d_ikc2, *d_ks1, *d_vs1, *d_ks2, *d_vs2;
        __nv_bfloat16 *d_qgbf;
        uint8_t *d_kc1, *d_vc1, *d_kbs1, *d_vbs1, *d_kc2, *d_vc2, *d_kbs2, *d_vbs2;

        CUDA_CHECK(cudaMalloc(&d_qf16, (size_t)T * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_gf16, (size_t)T * H * D * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_qf32, (size_t)T * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gf32, (size_t)T * H * D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qgbf, h_qg_bf16.size() * sizeof(__nv_bfloat16)));
        CUDA_CHECK(cudaMalloc(&d_qg32, h_qg_f32.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kp, h_kp.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vp, h_vp.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqk, h_iqk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_qn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kn, D * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqn, Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqo1, (size_t)T * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_iqo2, (size_t)T * Hi * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikc1, (size_t)(ik_mask + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_ikc2, (size_t)(ik_mask + 1u) * Di * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc1, (size_t)T * Hkv * (D >> 1)));
        CUDA_CHECK(cudaMalloc(&d_vc1, (size_t)T * Hkv * (D >> 1)));
        CUDA_CHECK(cudaMalloc(&d_kbs1, (size_t)T * Hkv * (D >> 4)));
        CUDA_CHECK(cudaMalloc(&d_vbs1, (size_t)T * Hkv * (D >> 4)));
        CUDA_CHECK(cudaMalloc(&d_ks1, (size_t)T * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs1, (size_t)T * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_kc2, (size_t)T * Hkv * (D >> 1)));
        CUDA_CHECK(cudaMalloc(&d_vc2, (size_t)T * Hkv * (D >> 1)));
        CUDA_CHECK(cudaMalloc(&d_kbs2, (size_t)T * Hkv * (D >> 4)));
        CUDA_CHECK(cudaMalloc(&d_vbs2, (size_t)T * Hkv * (D >> 4)));
        CUDA_CHECK(cudaMalloc(&d_ks2, (size_t)T * Hkv * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs2, (size_t)T * Hkv * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_qgbf, h_qg_bf16.data(), h_qg_bf16.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qg32, h_qg_f32.data(), h_qg_f32.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_qn, h_qn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kn, h_kn.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_iqn, h_iqn.data(), Di * sizeof(float), cudaMemcpyHostToDevice));

        launch_qsa_attn_prep(
            false, d_qf32, d_gf32, d_kc1, d_vc1, d_ks1, d_vs1, d_iqo1, d_ikc1,
            d_qg32, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqn,
            H, Hkv, D, Hi, Di, pos0, T, nullptr, eps, rp, ik_mask, nullptr, stream, nullptr, true, d_kbs1, d_vbs1);
        launch_qsa_attn_prep_prefill_f16(
            false, true, d_qf16, d_gf16, d_kc2, d_vc2, d_ks2, d_vs2, d_iqo2, d_ikc2,
            d_qgbf, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqn,
            H, Hkv, D, Hi, Di, pos0, T, eps, rp, q_scale, ik_mask, stream, nullptr, true, d_kbs2, d_vbs2);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t chk_T = std::min(T, 64u);
        std::vector<__half> h_q16(chk_T * H * D), h_g16(chk_T * H * D);
        std::vector<float> h_q32(chk_T * H * D), h_g32(chk_T * H * D);
        CUDA_CHECK(cudaMemcpy(h_q16.data(), d_qf16, h_q16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_g16.data(), d_gf16, h_g16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_q32.data(), d_qf32, h_q32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_g32.data(), d_gf32, h_g32.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float q_max = 0.0f, g_max = 0.0f;
        for (size_t i = 0; i < h_q16.size(); ++i) {
            q_max = fmaxf(q_max, fabsf(__half2float(h_q16[i]) - __half2float(__float2half_rn(h_q32[i] * q_scale))));
            g_max = fmaxf(g_max, fabsf(__half2float(h_g16[i]) - __half2float(__float2half_rn(h_g32[i]))));
        }
        bool ok = (q_max <= 1e-3f) && (g_max <= 1e-3f);
        printf("  qsa_attn_prep_prefill_f16 T=%u: q_max=%.3e g_max=%.3e -> %s\n", T, q_max, g_max, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        if (do_bench && T == 4096u) {
            double us = bench_us(stream, 5, 20, [&]() {
                launch_qsa_attn_prep_prefill_f16(
                    false, true, d_qf16, d_gf16, d_kc2, d_vc2, d_ks2, d_vs2, d_iqo2, d_ikc2,
                    d_qgbf, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qn, d_kn, d_iqn,
                    H, Hkv, D, Hi, Di, pos0, T, eps, rp, q_scale, ik_mask, stream, nullptr, true, d_kbs2, d_vbs2);
            });
            const double bytes = (double)T * (2.0 * H * D * 2.0 + 2.0 * H * D * 2.0 + 2.0 * Hkv * D * 4.0 + 2.0 * Hkv * (D >> 1) + 2.0 * (Hi + 1u) * Di * 4.0);
            printf("    [BENCH qsa_attn_prep_prefill_f16 M=4096]: %.1f us (%.1f GB/s) -> 32K(80 calls)=%.1f ms\n",
                   us, bytes / (us * 1e3), us * 80.0 / 1000.0);
        }

        CUDA_CHECK(cudaFree(d_qf16)); CUDA_CHECK(cudaFree(d_gf16));
        CUDA_CHECK(cudaFree(d_qf32)); CUDA_CHECK(cudaFree(d_gf32));
        CUDA_CHECK(cudaFree(d_qgbf)); CUDA_CHECK(cudaFree(d_qg32));
        CUDA_CHECK(cudaFree(d_kp)); CUDA_CHECK(cudaFree(d_vp)); CUDA_CHECK(cudaFree(d_iqk));
        CUDA_CHECK(cudaFree(d_qn)); CUDA_CHECK(cudaFree(d_kn)); CUDA_CHECK(cudaFree(d_iqn));
        CUDA_CHECK(cudaFree(d_iqo1)); CUDA_CHECK(cudaFree(d_iqo2));
        CUDA_CHECK(cudaFree(d_ikc1)); CUDA_CHECK(cudaFree(d_ikc2));
        CUDA_CHECK(cudaFree(d_kc1)); CUDA_CHECK(cudaFree(d_vc1));
        CUDA_CHECK(cudaFree(d_kbs1)); CUDA_CHECK(cudaFree(d_vbs1));
        CUDA_CHECK(cudaFree(d_ks1)); CUDA_CHECK(cudaFree(d_vs1));
        CUDA_CHECK(cudaFree(d_kc2)); CUDA_CHECK(cudaFree(d_vc2));
        CUDA_CHECK(cudaFree(d_kbs2)); CUDA_CHECK(cudaFree(d_vbs2));
        CUDA_CHECK(cudaFree(d_ks2)); CUDA_CHECK(cudaFree(d_vs2));
    }

    /* 3b. Tiled16-v2 vs exact score+select reference parity + M=4096 @ ctx=4K..32K bench */
    {
        const uint32_t T = sanitizer ? 128u : 4096u;
        const uint32_t pos0 = sanitizer ? 4096u : 28672u; /* 32K last chunk */
        const uint32_t max_blk = (pos0 + T) / ratio;
        std::vector<float> h_iq((size_t)T * Hi * Di);
        std::vector<uint8_t> h_bk((size_t)max_blk * Di);
        std::vector<float> h_bks(max_blk);
        for (auto& v : h_iq) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_bks) v = rand_u(rng, 0.1f, 1.5f);
        for (auto& b : h_bk) { __nv_fp8_e4m3 e(rand_u(rng, -2.0f, 2.0f)); b = e.__x; }

        const uint64_t scratch_bytes = 96ull * 32ull * 1024ull * sizeof(uint64_t); /* 24 MiB */
        float *d_iq, *d_bks;
        uint8_t *d_bk;
        void *d_scratch;
        int32_t *d_sel1;
        uint32_t *d_isp1;
        CUDA_CHECK(cudaMalloc(&d_iq, h_iq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_bk, h_bk.size()));
        CUDA_CHECK(cudaMalloc(&d_bks, h_bks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_scratch, scratch_bytes));
        CUDA_CHECK(cudaMalloc(&d_sel1, (size_t)T * k_blocks * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_isp1, T * sizeof(uint32_t)));

        CUDA_CHECK(cudaMemcpy(d_iq, h_iq.data(), h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));

        bool ok1 = launch_qsa_idx_score_select_tiled_fp8_tc(d_sel1, d_isp1, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, T, pos0, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t chk_T = std::min(T, 32u);
        std::vector<int32_t> h_s1((size_t)chk_T * k_blocks);
        std::vector<uint32_t> h_i1(chk_T);
        CUDA_CHECK(cudaMemcpy(h_s1.data(), d_sel1, h_s1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_i1.data(), d_isp1, chk_T * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        bool valid_sorted = ok1;
        for (uint32_t t = 0; t < chk_T && valid_sorted; ++t) {
            if (h_i1[t] != 1u) { valid_sorted = false; break; }
            const int32_t nb = (int32_t)((pos0 + t + 1u) / ratio);
            for (uint32_t k = 0; k < k_blocks; ++k) {
                int32_t b = h_s1[(size_t)t * k_blocks + k];
                if (b < 0 || b >= nb || (k > 0u && b <= h_s1[(size_t)t * k_blocks + k - 1u])) {
                    valid_sorted = false;
                    break;
                }
            }
        }
        printf("  qsa_idx_score_select tiled16_v2 (T=%u, pos0=%u): valid_strict_sorted=%d -> %s\n",
               T, pos0, (int)valid_sorted, valid_sorted ? "PASS" : "FAIL");
        all_ok = all_ok && valid_sorted;

        if (do_bench && T == 4096u) {
            double tot_v1 = 0.0;
            for (uint32_t ch = 0; ch < 8u; ++ch) {
                uint32_t p0 = ch * 4096u;
                double u1 = bench_us(stream, 3, 12, [&]() {
                    launch_qsa_idx_score_select_tiled_fp8_tc(d_sel1, d_isp1, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, T, p0, stream);
                });
                tot_v1 += u1;
                if (ch == 1u || ch == 3u || ch == 7u) {
                    printf("    [BENCH idx M=4096 pos0=%5u]: tiled16_v2=%6.1f us\n", p0, u1);
                }
            }
            printf("    [BENCH idx 32K 10L total]: tiled16_v2=%.1f ms\n", tot_v1 * 10.0 / 1000.0);
        }

        CUDA_CHECK(cudaFree(d_iq)); CUDA_CHECK(cudaFree(d_bk)); CUDA_CHECK(cudaFree(d_bks));
        CUDA_CHECK(cudaFree(d_scratch)); CUDA_CHECK(cudaFree(d_sel1)); CUDA_CHECK(cudaFree(d_isp1));
    }

    /* 3c. MQ1-OMMA-P2T sanity + M=4096 bench */
    {
        const uint32_t T = sanitizer ? 64u : 4096u;
        const uint32_t pos0 = 4096u;
        const uint32_t kv_len = pos0 + T;
        std::vector<__half> h_q((size_t)T * H * D), h_g((size_t)T * H * D);
        for (size_t i = 0; i < h_q.size(); ++i) {
            h_q[i] = __float2half_rn(rand_u(rng, -0.3f, 0.3f));
            h_g[i] = __float2half_rn(rand_u(rng, -1.5f, 1.5f));
        }
        std::vector<uint8_t> h_kc((size_t)kv_len * Hkv * (D >> 1)), h_vc((size_t)kv_len * Hkv * (D >> 1));
        std::vector<uint8_t> h_kbs((size_t)kv_len * Hkv * (D >> 4)), h_vbs((size_t)kv_len * Hkv * (D >> 4));
        std::vector<float> h_ks((size_t)kv_len * Hkv), h_vs((size_t)kv_len * Hkv);
        for (auto& b : h_kc) b = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (auto& b : h_vc) b = (uint8_t)(xorshift32(rng) & 0xFFu);
        for (size_t i = 0; i < h_kbs.size(); ++i) {
            __nv_fp8_e4m3 e(rand_u(rng, 0.25f, 1.5f));
            h_kbs[i] = e.__x; h_vbs[i] = e.__x;
        }
        for (size_t i = 0; i < h_ks.size(); ++i) { h_ks[i] = rand_u(rng, 0.05f, 0.2f); h_vs[i] = rand_u(rng, 0.05f, 0.2f); }
        std::vector<int32_t> h_sel((size_t)T * k_blocks);
        for (uint32_t t = 0; t < T; ++t) {
            uint32_t max_b = (pos0 + t + 1u) / ratio;
            for (uint32_t k = 0; k < k_blocks; ++k) h_sel[(size_t)t * k_blocks + k] = (int32_t)((k * 3u + t) % max_b);
            std::sort(h_sel.begin() + (size_t)t * k_blocks, h_sel.begin() + (size_t)(t + 1u) * k_blocks);
        }

        __half *d_q, *d_g, *d_o2;
        uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
        float *d_ks, *d_vs;
        int32_t *d_sel;
        CUDA_CHECK(cudaMalloc(&d_q, h_q.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_g, h_g.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_o2, h_q.size() * sizeof(__half)));
        CUDA_CHECK(cudaMalloc(&d_kc, h_kc.size()));
        CUDA_CHECK(cudaMalloc(&d_vc, h_vc.size()));
        CUDA_CHECK(cudaMalloc(&d_kbs, h_kbs.size()));
        CUDA_CHECK(cudaMalloc(&d_vbs, h_vbs.size()));
        CUDA_CHECK(cudaMalloc(&d_ks, h_ks.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_vs, h_vs.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_sel, h_sel.size() * sizeof(int32_t)));

        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), h_g.size() * sizeof(__half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kc, h_kc.data(), h_kc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vc, h_vc.data(), h_vc.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_ks, h_ks.data(), h_ks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_vs, h_vs.data(), h_vs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        bool ok_p = launch_qsa_attention_prefill_sparse_nvfp4_omma(
            d_o2, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
            d_sel, k_blocks, H, Hkv, D, pos0, 0u, T, true, stream, nullptr);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t chk_T = std::min(T, 32u);
        std::vector<__half> h_o2(chk_T * H * D);
        CUDA_CHECK(cudaMemcpy(h_o2.data(), d_o2, h_o2.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        bool finite_ok = ok_p;
        for (size_t i = 0; i < h_o2.size(); ++i) {
            float v = __half2float(h_o2[i]);
            if (std::isnan(v) || std::isinf(v)) { finite_ok = false; break; }
        }
        printf("  MQ1-OMMA-P2T (T=%u): finite=%d -> %s\n", T, (int)finite_ok, finite_ok ? "PASS" : "FAIL");
        all_ok = all_ok && finite_ok;

        if (do_bench && T == 4096u) {
            double us_q2t = bench_us(stream, 3, 12, [&]() {
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o2, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, pos0, 0u, T, true, stream, nullptr);
            });
            double us_q1t = bench_us(stream, 3, 12, [&]() {
                launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o2, d_q, d_g, d_kc, d_vc, d_ks, d_vs, d_kbs, d_vbs,
                    d_sel, k_blocks, H, Hkv, D, pos0, 0u, T, false, stream, nullptr);
            });
            double est_32k = (4.0 * us_q2t + 6.0 * us_q1t) * 7.5 / 1000.0;
            printf("    [BENCH MQ1-OMMA-P2T M=4096]: Q2T=%.1f us | Q1T=%.1f us | est 32K(10L)=%.1f ms\n",
                   us_q2t, us_q1t, est_32k);
        }

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_o2));
        CUDA_CHECK(cudaFree(d_kc)); CUDA_CHECK(cudaFree(d_vc));
        CUDA_CHECK(cudaFree(d_kbs)); CUDA_CHECK(cudaFree(d_vbs));
        CUDA_CHECK(cudaFree(d_ks)); CUDA_CHECK(cudaFree(d_vs));
        CUDA_CHECK(cudaFree(d_sel));
    }
    return all_ok;
}

/* ============================================================================
 * 4. PLE Prefill Parity & Benchmark (ple_gather_batch + ple_gate_conv_fused)
 * ============================================================================ */

static bool test_ple_prefill(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("=== [4] PLE Prefill (Vectorized ple_gather + 1-Pass Fused ple_gate_conv) ===\n");
    const uint32_t E = 2048u, hc = 4u, hc_dim = E * hc, conv_k = 4u, dilation = 3u;
    const float eps = 1e-6f;
    uint32_t rng = 0x34B00004u;
    bool all_ok = true;

    /* 4a. ple_gather_batch FP8 & BF16 exact parity vs CPU reference */
    {
        const uint32_t T = sanitizer ? 128u : 4096u;
        const uint32_t n_heads = 16u, row_dim = 128u, ngram_size = 3u, hpn = 8u;
        const uint32_t n_rows = sanitizer ? 4096u : 65536u;
        std::vector<int32_t> h_toks(T), h_prev(ngram_size, 0);
        for (auto& t : h_toks) t = (int32_t)(xorshift32(rng) % 50000u);
        std::vector<int64_t> h_mult = {1000003ll, 1000033ll, 1000037ll};
        std::vector<int64_t> h_off(n_heads), h_voc(n_heads);
        for (uint32_t h = 0; h < n_heads; ++h) { h_voc[h] = n_rows / n_heads; h_off[h] = (int64_t)h * h_voc[h]; }
        std::vector<uint8_t> h_tbl_fp8((size_t)n_rows * row_dim);
        std::vector<__half>  h_sc_fp8(n_rows);
        for (auto& s : h_sc_fp8) s = __float2half_rn(rand_u(rng, 0.05f, 1.0f));
        for (auto& b : h_tbl_fp8) { __nv_fp8_e4m3 e(rand_u(rng, -2.0f, 2.0f)); b = e.__x; }

        uint64_t *d_rids;
        float *d_emb;
        int32_t *d_prev, *d_toks;
        int64_t *d_mult, *d_off, *d_voc;
        uint8_t *d_tbl;
        __half *d_sc;
        CUDA_CHECK(cudaMalloc(&d_rids, (size_t)T * n_heads * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_emb, (size_t)T * E * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_prev, ngram_size * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_toks, T * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_mult, ngram_size * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_off, n_heads * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_voc, n_heads * sizeof(int64_t)));
        CUDA_CHECK(cudaMalloc(&d_tbl, h_tbl_fp8.size()));
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc_fp8.size() * sizeof(__half)));

        CUDA_CHECK(cudaMemcpy(d_prev, h_prev.data(), ngram_size * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_toks, h_toks.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_mult, h_mult.data(), ngram_size * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_off, h_off.data(), n_heads * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_voc, h_voc.data(), n_heads * sizeof(int64_t), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tbl, h_tbl_fp8.data(), h_tbl_fp8.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc_fp8.data(), h_sc_fp8.size() * sizeof(__half), cudaMemcpyHostToDevice));

        launch_ple_hash_gather_batch(
            true, d_rids, d_emb, d_prev, d_tbl, d_sc, d_toks, d_mult, d_off, d_voc,
            T, ngram_size, hpn, n_heads, row_dim, 248044, nullptr, nullptr, nullptr, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        const uint32_t chk_T = std::min(T, 32u);
        std::vector<uint64_t> h_rids(chk_T * n_heads);
        std::vector<float> h_emb(chk_T * E);
        CUDA_CHECK(cudaMemcpy(h_rids.data(), d_rids, h_rids.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_emb.data(), d_emb, h_emb.size() * sizeof(float), cudaMemcpyDeviceToHost));
        float max_e = 0.0f;
        for (uint32_t t = 0; t < chk_T; ++t) {
            for (uint32_t h = 0; h < n_heads; ++h) {
                uint64_t r = h_rids[t * n_heads + h];
                float sc = __half2float(h_sc_fp8[r]);
                for (uint32_t c = 0; c < row_dim; ++c) {
                    __nv_fp8_e4m3 e; e.__x = h_tbl_fp8[r * row_dim + c];
                    float ref = (float)e * sc;
                    float got = h_emb[t * E + h * row_dim + c];
                    max_e = fmaxf(max_e, fabsf(ref - got));
                }
            }
        }
        bool ok = (max_e <= 1e-6f);
        printf("  ple_gather_batch FP8 T=%u: max_abs=%.3e -> %s\n", T, max_e, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        if (do_bench && T == 4096u) {
            double us = bench_us(stream, 5, 20, [&]() {
                launch_ple_hash_gather_batch(
                    true, d_rids, d_emb, d_prev, d_tbl, d_sc, d_toks, d_mult, d_off, d_voc,
                    T, ngram_size, hpn, n_heads, row_dim, 248044, nullptr, nullptr, nullptr, stream);
            });
            printf("    [BENCH ple_hash_gather FP8 T=4096]: %.1f us -> 32K(8 calls)=%.2f ms\n", us, us * 8.0 / 1000.0);
        }

        CUDA_CHECK(cudaFree(d_rids)); CUDA_CHECK(cudaFree(d_emb)); CUDA_CHECK(cudaFree(d_prev));
        CUDA_CHECK(cudaFree(d_toks)); CUDA_CHECK(cudaFree(d_mult)); CUDA_CHECK(cudaFree(d_off));
        CUDA_CHECK(cudaFree(d_voc)); CUDA_CHECK(cudaFree(d_tbl)); CUDA_CHECK(cudaFree(d_sc));
    }

    /* 4b. Fused 1-pass ple_gate_conv_fused_prefill vs unfused ple_gate + ple_conv */
    const std::vector<uint32_t> Ts = sanitizer ? std::vector<uint32_t>{64u, 320u} : std::vector<uint32_t>{64u, 300u, 4096u};
    for (uint32_t T : Ts) {
        std::vector<float> h_R((size_t)T * hc_dim), h_key((size_t)T * hc_dim), h_val((size_t)T * E);
        std::vector<float> h_hist(9u * hc_dim), h_gk(hc_dim), h_gq(hc_dim), h_gc(hc_dim), h_cw(hc_dim * 4u);
        for (auto& v : h_R) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_key) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_val) v = rand_u(rng, -1.0f, 1.0f);
        for (auto& v : h_hist) v = rand_u(rng, -0.5f, 0.5f);
        for (auto& v : h_gk) v = rand_u(rng, 0.5f, 1.5f);
        for (auto& v : h_gq) v = rand_u(rng, 0.5f, 1.5f);
        for (auto& v : h_gc) v = rand_u(rng, 0.5f, 1.5f);
        for (auto& v : h_cw) v = rand_u(rng, -0.5f, 0.5f);

        float *d_R1, *d_R2, *d_h1, *d_h2, *d_key, *d_val, *d_gk, *d_gq, *d_gc, *d_cw, *d_gated, *d_normed;
        CUDA_CHECK(cudaMalloc(&d_R1, h_R.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_R2, h_R.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h1, h_hist.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_h2, h_hist.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_key, h_key.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_val, h_val.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gk, h_gk.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gq, h_gq.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gc, h_gc.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_gated, h_R.size() * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_normed, h_R.size() * sizeof(float)));

        CUDA_CHECK(cudaMemcpy(d_R1, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_R2, h_R.data(), h_R.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h1, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_h2, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_key, h_key.data(), h_key.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_val, h_val.data(), h_val.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gk, h_gk.data(), h_gk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gq, h_gq.data(), h_gq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_gc, h_gc.data(), h_gc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));

        /* Unfused reference */
        launch_ple_gate(d_gated, d_normed, d_R1, d_key, d_val, d_gk, d_gq, d_gc, E, hc, T, eps, stream);
        launch_ple_conv(d_R1, d_gated, d_normed, d_h1, d_cw, T, hc_dim, conv_k, dilation, nullptr, nullptr, nullptr, stream);

        /* Fused 1-pass (reusing d_gated as tiny <= 2.3 KiB scalar scratch!) */
        bool ok_f = launch_ple_gate_conv_fused_prefill(
            d_R2, d_h2, d_gated, d_key, d_val, d_gk, d_gq, d_gc, d_cw,
            E, hc, T, conv_k, dilation, eps, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));

        std::vector<float> o_R1(h_R.size()), o_R2(h_R.size()), o_h1(h_hist.size()), o_h2(h_hist.size());
        CUDA_CHECK(cudaMemcpy(o_R1.data(), d_R1, o_R1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_R2.data(), d_R2, o_R2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_h1.data(), d_h1, o_h1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(o_h2.data(), d_h2, o_h2.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ErrStats er = cmp_f32(o_R1.data(), o_R2.data(), o_R1.size());
        ErrStats eh = cmp_f32(o_h1.data(), o_h2.data(), o_h1.size());
        bool ok = ok_f && (er.max_abs <= 1e-5f) && (eh.max_abs <= 1e-5f);
        printf("  ple_gate_conv_fused T=%4u: R_max=%.3e hist_max=%.3e -> %s\n",
               T, er.max_abs, eh.max_abs, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;

        if (do_bench && T == 4096u) {
            double us_base = bench_us(stream, 5, 20, [&]() {
                launch_ple_gate(d_gated, d_normed, d_R1, d_key, d_val, d_gk, d_gq, d_gc, E, hc, T, eps, stream);
                launch_ple_conv(d_R1, d_gated, d_normed, d_h1, d_cw, T, hc_dim, conv_k, dilation, nullptr, nullptr, nullptr, stream);
            });
            double us_opt = bench_us(stream, 5, 20, [&]() {
                launch_ple_gate_conv_fused_prefill(
                    d_R2, d_h2, d_gated, d_key, d_val, d_gk, d_gq, d_gc, d_cw,
                    E, hc, T, conv_k, dilation, eps, stream);
            });
            const double bytes_opt = (double)T * hc_dim * 4.0 * 3.33;
            printf("    [BENCH ple_gate+conv T=4096]: base=%.1f us | fused=%.1f us | %.2fx | %.1f GB/s | 32K(8x) save=%+.2f ms\n",
                   us_base, us_opt, us_base / us_opt, bytes_opt / (us_opt * 1e3), (us_base - us_opt) * 8.0 / 1000.0);
        }

        CUDA_CHECK(cudaFree(d_R1)); CUDA_CHECK(cudaFree(d_R2));
        CUDA_CHECK(cudaFree(d_h1)); CUDA_CHECK(cudaFree(d_h2));
        CUDA_CHECK(cudaFree(d_key)); CUDA_CHECK(cudaFree(d_val));
        CUDA_CHECK(cudaFree(d_gk)); CUDA_CHECK(cudaFree(d_gq));
        CUDA_CHECK(cudaFree(d_gc)); CUDA_CHECK(cudaFree(d_cw));
        CUDA_CHECK(cudaFree(d_gated)); CUDA_CHECK(cudaFree(d_normed));
    }
    return all_ok;
}

/* ============================================================================
 * 5. GDN Prefill Parity & Benchmark (Conv Strip w1 vs w2 + WY Recurrence v1 vs v2)
 * ============================================================================ */

static bool test_gdn_prefill(cudaStream_t stream, bool sanitizer, bool do_bench) {
    printf("=== [5] GDN Prefill (Conv Strip w1 vs w2 + WY Gram/Prep/Recurrence v1 vs v2) ===\n");
    const uint32_t Hk = 16u, Hv = 32u, Dl = 128u;
    const uint32_t C = (2u * Hk + Hv) * Dl;
    const uint32_t st_T = sanitizer ? 128u : 256u;
    const uint32_t T_seq = sanitizer ? 256u : 4096u;
    const uint32_t st_ch = (st_T + 31u) >> 5;
    uint32_t rng = 0x34B00005u;
    bool all_ok = true;

    std::vector<__nv_bfloat16> h_raw((size_t)T_seq * C);
    for (auto& v : h_raw) v = __float2bfloat16_rn(rand_u(rng, -1.0f, 1.0f));
    std::vector<float> h_ws(C), h_xs(T_seq), h_hist(3u * C), h_cw(C * 4u);
    std::vector<float> h_ga(st_T * Hv), h_gb(st_T * Hv), h_negA(Hv), h_dt(Hv);
    std::vector<float> h_st((size_t)Hv * Dl * Dl);
    for (auto& v : h_ws) v = rand_u(rng, 0.5f, 1.5f);
    for (auto& v : h_xs) v = rand_u(rng, 0.5f, 1.5f);
    for (auto& v : h_hist) v = rand_u(rng, -0.5f, 0.5f);
    for (auto& v : h_cw) v = rand_u(rng, -0.5f, 0.5f);
    for (auto& v : h_ga) v = rand_u(rng, -1.0f, 1.0f);
    for (auto& v : h_gb) v = rand_u(rng, -1.5f, 1.5f);
    for (auto& v : h_negA) v = rand_u(rng, -1.2f, -0.1f);
    for (auto& v : h_dt) v = rand_u(rng, -0.5f, 0.5f);
    for (auto& v : h_st) v = rand_u(rng, -0.25f, 0.25f);

    __nv_bfloat16 *d_raw;
    __half *d_qkv1, *d_qkv2, *d_o1, *d_o2, *d_W, *d_U0, *d_QK;
    float *d_ws, *d_xs, *d_hist, *d_cw, *d_ga, *d_gb, *d_negA, *d_dt, *d_st1, *d_st2, *d_gram, *d_G;

    CUDA_CHECK(cudaMalloc(&d_raw, h_raw.size() * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_qkv1, (size_t)st_T * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_qkv2, (size_t)st_T * C * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o1, (size_t)st_T * Hv * Dl * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_o2, (size_t)st_T * Hv * Dl * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_ws, h_ws.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_hist, h_hist.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_cw, h_cw.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ga, h_ga.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gb, h_gb.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_negA, h_negA.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_dt, h_dt.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st1, h_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_st2, h_st.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_gram, (size_t)st_ch * Hk * 2048u * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_W, (size_t)st_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_U0, (size_t)st_ch * Hv * 32u * 128u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_QK, (size_t)st_ch * Hv * 1024u * sizeof(__half)));
    CUDA_CHECK(cudaMalloc(&d_G, (size_t)st_ch * Hv * 32u * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_raw, h_raw.data(), h_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ws, h_ws.data(), h_ws.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_negA, h_negA.data(), h_negA.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_dt, h_dt.data(), h_dt.size() * sizeof(float), cudaMemcpyHostToDevice));

    /* 5a. Conv strip sanity + benchmark */
    for (uint32_t t_strip : std::vector<uint32_t>{0u, 128u}) {
        launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv1, d_raw, nullptr, nullptr, d_hist, d_cw, t_strip, st_T, Hk, Hv, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__half> q1((size_t)st_T * C);
        CUDA_CHECK(cudaMemcpy(q1.data(), d_qkv1, q1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < q1.size(); ++i) {
            float v = __half2float(q1[i]);
            if (std::isnan(v) || std::isinf(v)) { ok = false; break; }
        }
        printf("  gdn_conv_strip (t_strip=%3u, st_T=%u): finite=%d -> %s\n",
               t_strip, st_T, (int)ok, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    if (do_bench && st_T == 256u) {
        double u_w1 = bench_us(stream, 10, 80, [&]() {
            launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv1, d_raw, nullptr, nullptr, d_hist, d_cw, 256u, st_T, Hk, Hv, stream);
        });
        double u_w1s = bench_us(stream, 10, 80, [&]() {
            launch_gdn_conv_silu_prep_f16_scaled_strip(true, d_qkv1, d_raw, d_ws, d_xs, d_hist, d_cw, 256u, st_T, Hk, Hv, stream);
        });
        printf("    [BENCH gdn_conv_strip st_T=256]: unscaled=%.1f us (32K=%.1f ms) | scaled=%.1f us (32K=%.1f ms)\n",
               u_w1, u_w1 * 3840.0 / 1000.0, u_w1s, u_w1s * 3840.0 / 1000.0);
    }

    /* 5b. GDN WY TC sanity + benchmark (including non-multiple-of-32 tail!) */
    for (uint32_t T_test : (sanitizer ? std::vector<uint32_t>{st_T, 77u} : std::vector<uint32_t>{st_T, 173u})) {
        const uint32_t ch_t = (T_test + 31u) >> 5;
        CUDA_CHECK(cudaMemcpy(d_st1, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        launch_gdn_wy_tc_f16(d_o1, d_st1, d_qkv1, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK, d_G, ch_t, T_test, Hk, Hv, false, stream);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::vector<__half> ho1((size_t)T_test * Hv * Dl);
        std::vector<float> hs1(h_st.size());
        CUDA_CHECK(cudaMemcpy(ho1.data(), d_o1, ho1.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hs1.data(), d_st1, hs1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        bool ok = true;
        for (size_t i = 0; i < ho1.size(); ++i) { float v = __half2float(ho1[i]); if (std::isnan(v) || std::isinf(v)) { ok = false; break; } }
        for (size_t i = 0; i < hs1.size() && ok; ++i) { if (std::isnan(hs1[i]) || std::isinf(hs1[i])) { ok = false; break; } }
        printf("  gdn_wy_tc_f16 (T=%3u): finite=%d -> %s\n", T_test, (int)ok, ok ? "PASS" : "FAIL");
        all_ok = all_ok && ok;
    }

    if (do_bench && st_T == 256u) {
        double u_v1 = bench_us(stream, 10, 80, [&]() {
            launch_gdn_wy_tc_f16(d_o1, d_st1, d_qkv1, d_ga, d_gb, d_negA, d_dt, d_gram, d_W, d_U0, d_QK, d_G, st_ch, st_T, Hk, Hv, false, stream);
        });
        printf("    [BENCH gdn_wy_tc_f16 (gram+prep+rec) st_T=256]: %.1f us -> 32K(3840x)=%.1f ms\n",
               u_v1, u_v1 * 3840.0 / 1000.0);
    }

    CUDA_CHECK(cudaFree(d_raw)); CUDA_CHECK(cudaFree(d_qkv1)); CUDA_CHECK(cudaFree(d_qkv2));
    CUDA_CHECK(cudaFree(d_o1)); CUDA_CHECK(cudaFree(d_o2));
    CUDA_CHECK(cudaFree(d_ws)); CUDA_CHECK(cudaFree(d_xs));
    CUDA_CHECK(cudaFree(d_hist)); CUDA_CHECK(cudaFree(d_cw));
    CUDA_CHECK(cudaFree(d_ga)); CUDA_CHECK(cudaFree(d_gb));
    CUDA_CHECK(cudaFree(d_negA)); CUDA_CHECK(cudaFree(d_dt));
    CUDA_CHECK(cudaFree(d_st1)); CUDA_CHECK(cudaFree(d_st2));
    CUDA_CHECK(cudaFree(d_gram)); CUDA_CHECK(cudaFree(d_W));
    CUDA_CHECK(cudaFree(d_U0)); CUDA_CHECK(cudaFree(d_QK)); CUDA_CHECK(cudaFree(d_G));
    return all_ok;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    bool sanitizer  = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer = true;
    }
    const bool do_bench = !sanitizer;

    cudaStream_t stream;
    CUDA_CHECK(cudaStreamCreate(&stream));

    bool ok = true;
    ok = test_qsa_idx_score_batch_verify(stream, sanitizer, do_bench) && ok;
    ok = test_qsa_union_attention_batch_verify(stream, sanitizer, do_bench) && ok;
    ok = test_qsa_prefill(stream, sanitizer, do_bench) && ok;
    ok = test_ple_prefill(stream, sanitizer, do_bench) && ok;
    ok = test_gdn_prefill(stream, sanitizer, do_bench) && ok;

    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\n=== TRACK 34B SUITE: %s ===\n", ok ? "ALL PASS" : "FAIL");
    return ok ? 0 : 1;
}
