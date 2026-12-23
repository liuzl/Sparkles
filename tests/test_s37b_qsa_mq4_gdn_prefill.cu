/*
 * Track 37B Dedicated Verification, Parity, Microbench & Sanitizer Harness:
 *   1. Shared-KV Exact-Mask MQ4/MQ2-OMMA-P2T Sparse QSA Prefill vs MQ1-OMMA-P2T
 *   2. QSA Indexer tiled16_v2 FP8-TC + qsa_attn_prep_prefill_f16
 *   3. GDN Prefill Core (conv_strip_w1 + wy_gram_prep_wu_fused + wy_recurrence_tc + fused L2 discard)
 *
 * Usage:
 *   ./test_s37b_qsa_mq4_gdn_prefill              # full parity + A/B microbench
 *   ./test_s37b_qsa_mq4_gdn_prefill --sanitizer  # lightweight (<2 GiB) memcheck/racecheck mode
 *   ./test_s37b_qsa_mq4_gdn_prefill --bench-only # skip slow CPU refs, run GPU A/B bench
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
#include <random>
#include <string>
#include <vector>

#include "qwen4_kernels.h"

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

struct ParityStats {
    double max_abs = 0.0;
    double rmse    = 0.0;
    double cos_sim = 1.0;
    int    n_nan   = 0;
};

static ParityStats compare_f16(const std::vector<__half>& a, const std::vector<__half>& b) {
    ParityStats s{};
    double sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = (double)__half2float(a[i]);
        const double vb = (double)__half2float(b[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            s.n_nan++;
            continue;
        }
        const double d = std::abs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        sum_sq += d * d;
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    s.rmse = (n > 0) ? std::sqrt(sum_sq / (double)n) : 0.0;
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return s;
}

static ParityStats compare_f32(const std::vector<float>& a, const std::vector<float>& b) {
    ParityStats s{};
    double sum_sq = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    const size_t n = std::min(a.size(), b.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = (double)a[i];
        const double vb = (double)b[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) {
            s.n_nan++;
            continue;
        }
        const double d = std::abs(va - vb);
        if (d > s.max_abs) s.max_abs = d;
        sum_sq += d * d;
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
    }
    s.rmse = (n > 0) ? std::sqrt(sum_sq / (double)n) : 0.0;
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 1.0;
    return s;
}

/* Generate realistic sorted sel_blocks[T_total, k_blocks] with controlled adjacent-token overlap.
 * ov in [0.0, 1.0]: fraction of blocks kept from token t-1 when advancing to token t. */
static void make_sel_blocks(
    std::vector<int32_t>& out,
    uint32_t T_total, uint32_t pos0, uint32_t k_blocks, double ov, uint32_t seed,
    double* avg_u4_out = nullptr, double* avg_sh2_out = nullptr)
{
    out.assign((size_t)T_total * k_blocks, 0);
    std::mt19937 rng(seed);
    std::vector<int32_t> cur(k_blocks);
    std::vector<uint8_t> used;

    auto init_row = [&](uint32_t nblk) {
        used.assign(nblk, 0u);
        cur.clear();
        /* Always include sink blocks [0..31] + recent blocks [nblk-32..nblk-1] if available */
        const uint32_t n_sink = std::min(32u, nblk);
        for (uint32_t b = 0; b < n_sink && cur.size() < k_blocks; ++b) {
            used[b] = 1u; cur.push_back((int32_t)b);
        }
        const uint32_t rec_start = (nblk > 32u) ? (nblk - 32u) : 0u;
        for (uint32_t b = rec_start; b < nblk && cur.size() < k_blocks; ++b) {
            if (!used[b]) { used[b] = 1u; cur.push_back((int32_t)b); }
        }
        std::uniform_int_distribution<uint32_t> dist(0u, nblk - 1u);
        while (cur.size() < k_blocks) {
            uint32_t b = dist(rng);
            if (!used[b]) { used[b] = 1u; cur.push_back((int32_t)b); }
        }
        std::sort(cur.begin(), cur.end());
    };

    uint32_t prev_nblk = 0u;
    for (uint32_t t = 0; t < T_total; ++t) {
        const uint32_t pos = pos0 + t;
        const uint32_t nblk = std::max(k_blocks, (pos + 1u) >> 2);
        if (t == 0u || prev_nblk == 0u || ov <= 0.0) {
            if (ov <= 0.0 && nblk >= 4u * k_blocks) {
                /* Adversarial 0%-overlap disjoint stripes within each 4-token group */
                const uint32_t g_off = (t & 3u) * k_blocks;
                cur.resize(k_blocks);
                for (uint32_t i = 0; i < k_blocks; ++i) {
                    cur[i] = (int32_t)((g_off + i) % nblk);
                }
                std::sort(cur.begin(), cur.end());
            } else {
                init_row(nblk);
            }
        } else if (ov < 0.9999) {
            if (used.size() < nblk) used.resize(nblk, 0u);
            const uint32_t n_drop = (uint32_t)std::lround((1.0 - ov) * (double)k_blocks);
            std::uniform_int_distribution<uint32_t> idx_dist(0u, k_blocks - 1u);
            std::uniform_int_distribution<uint32_t> blk_dist(0u, nblk - 1u);
            for (uint32_t d = 0; d < n_drop; ++d) {
                uint32_t slot = idx_dist(rng);
                uint32_t old_b = (uint32_t)cur[slot];
                uint32_t tries = 0u;
                while (tries++ < 64u) {
                    uint32_t nb = blk_dist(rng);
                    if (!used[nb]) {
                        used[old_b] = 0u;
                        used[nb] = 1u;
                        cur[slot] = (int32_t)nb;
                        break;
                    }
                }
            }
            std::sort(cur.begin(), cur.end());
        }
        prev_nblk = nblk;
        memcpy(&out[(size_t)t * k_blocks], cur.data(), k_blocks * sizeof(int32_t));
    }

    if (avg_u4_out || avg_sh2_out) {
        double sum_u4 = 0.0, sum_sh2 = 0.0;
        uint32_t ng = T_total / 4u;
        for (uint32_t g = 0; g < ng; ++g) {
            std::vector<int32_t> all;
            all.reserve(4u * k_blocks);
            for (uint32_t w = 0; w < 4u; ++w) {
                const int32_t* p = &out[(size_t)(g * 4u + w) * k_blocks];
                all.insert(all.end(), p, p + k_blocks);
            }
            std::sort(all.begin(), all.end());
            uint32_t u = 0u, sh2 = 0u;
            for (size_t i = 0; i < all.size(); ) {
                size_t j = i + 1;
                while (j < all.size() && all[j] == all[i]) ++j;
                ++u;
                if (j - i >= 2) ++sh2;
                i = j;
            }
            sum_u4  += (double)u;
            sum_sh2 += (double)sh2;
        }
        if (avg_u4_out)  *avg_u4_out  = (ng > 0) ? (sum_u4  / ng) : 0.0;
        if (avg_sh2_out) *avg_sh2_out = (ng > 0) ? (sum_sh2 / ng) : 0.0;
    }
}

/* Direct access to MQ1 baseline launcher inside kernels_qsa.cu (exported in namespace qwen4) */
namespace qwen4 {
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
    const int32_t* page_table);
}

static float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

struct QsaTestBuffers {
    uint32_t max_ctx = 0;
    uint32_t max_T   = 0;
    uint32_t H = 16, Hkv = 2, D = 256, k_blocks = 512;

    __half*   d_q      = nullptr;
    __half*   d_gate   = nullptr;
    __half*   d_o_ref  = nullptr;
    __half*   d_o_cand = nullptr;
    uint8_t*  d_kc     = nullptr;
    uint8_t*  d_vc     = nullptr;
    uint8_t*  d_kbs    = nullptr;
    uint8_t*  d_vbs    = nullptr;
    float*    d_ksc    = nullptr;
    float*    d_vsc    = nullptr;
    int32_t*  d_sel    = nullptr;
    int32_t*  d_pt     = nullptr;

    void alloc_and_init(uint32_t ctx_cap, uint32_t T_cap, uint32_t seed) {
        max_ctx = ctx_cap;
        max_T   = T_cap;
        const size_t kv_slots = (size_t)max_ctx * Hkv;
        const size_t q_elems  = (size_t)max_T * H * D;

        CK(cudaMalloc(&d_q,      q_elems * sizeof(__half)));
        CK(cudaMalloc(&d_gate,   q_elems * sizeof(__half)));
        CK(cudaMalloc(&d_o_ref,  q_elems * sizeof(__half)));
        CK(cudaMalloc(&d_o_cand, q_elems * sizeof(__half)));
        CK(cudaMalloc(&d_kc,     kv_slots * 128u));
        CK(cudaMalloc(&d_vc,     kv_slots * 128u));
        CK(cudaMalloc(&d_kbs,    kv_slots * 16u));
        CK(cudaMalloc(&d_vbs,    kv_slots * 16u));
        CK(cudaMalloc(&d_ksc,    kv_slots * sizeof(float)));
        CK(cudaMalloc(&d_vsc,    kv_slots * sizeof(float)));
        CK(cudaMalloc(&d_sel,    (size_t)max_T * k_blocks * sizeof(int32_t)));
        const uint32_t n_pages = (max_ctx + 15u) / 16u;
        CK(cudaMalloc(&d_pt,     n_pages * sizeof(int32_t)));

        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        std::uniform_int_distribution<int> ue4m3_dist(0x28, 0x58); /* reasonable UE4M3 scales [0.125 .. 16] */

        std::vector<__half> h_q(q_elems), h_g(q_elems);
        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i] = __float2half_rn(nd(rng) * 0.25f);
            h_g[i] = __float2half_rn(nd(rng));
        }
        CK(cudaMemcpy(d_q,    h_q.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gate, h_g.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_kv(kv_slots * 128u), h_bs(kv_slots * 16u);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = (uint8_t)ue4m3_dist(rng);
        CK(cudaMemcpy(d_kc,  h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kbs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = (uint8_t)byte_dist(rng);
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = (uint8_t)ue4m3_dist(rng);
        CK(cudaMemcpy(d_vc,  h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vbs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));

        std::vector<float> h_sc(kv_slots);
        for (size_t i = 0; i < kv_slots; ++i) h_sc[i] = 0.02f + 0.01f * (float)(i & 15u);
        CK(cudaMemcpy(d_ksc, h_sc.data(), kv_slots * sizeof(float), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < kv_slots; ++i) h_sc[i] = 0.015f + 0.008f * (float)(i & 15u);
        CK(cudaMemcpy(d_vsc, h_sc.data(), kv_slots * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<int32_t> h_pt(n_pages);
        for (uint32_t p = 0; p < n_pages; ++p) h_pt[p] = (int32_t)p;
        std::shuffle(h_pt.begin(), h_pt.end(), rng);
        CK(cudaMemcpy(d_pt, h_pt.data(), n_pages * sizeof(int32_t), cudaMemcpyHostToDevice));
    }

    void free_all() {
        cudaFree(d_q); cudaFree(d_gate); cudaFree(d_o_ref); cudaFree(d_o_cand);
        cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs);
        cudaFree(d_ksc); cudaFree(d_vsc); cudaFree(d_sel); cudaFree(d_pt);
    }
};

static bool test_qsa_sparse_parity_and_bench(bool sanitizer_mode, bool bench_only) {
    printf("\n=== [1] QSA Sparse NVFP4 OMMA-P2T Parity & Microbench ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    QsaTestBuffers buf;
    const uint32_t ctx_cap = sanitizer_mode ? 4608u : 36864u;
    const uint32_t T_cap   = sanitizer_mode ? 64u   : 8192u;
    buf.alloc_and_init(ctx_cap, T_cap, 37001u);

    auto run_case = [&](uint32_t pos0, uint32_t T, double ov, bool q2t, bool paged, bool do_bench) -> bool {
        double avg_u4 = 0.0, avg_sh2 = 0.0;
        std::vector<int32_t> h_sel;
        make_sel_blocks(h_sel, T, pos0, buf.k_blocks, ov, 1000u + pos0 + T + (uint32_t)(ov * 100), &avg_u4, &avg_sh2);
        CK(cudaMemcpy(buf.d_sel, h_sel.data(), (size_t)T * buf.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

        const int32_t* pt = paged ? buf.d_pt : nullptr;
        const size_t out_n = (size_t)T * buf.H * buf.D;
        CK(cudaMemsetAsync(buf.d_o_ref,  0, out_n * sizeof(__half), stream));
        CK(cudaMemsetAsync(buf.d_o_cand, 0, out_n * sizeof(__half), stream));

        bool ok_ref = qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            buf.d_o_ref, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
            buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
            buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, q2t, stream, pt);
        bool ok_cand = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
            buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
            buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
            buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, q2t, stream, pt);
        CK(cudaStreamSynchronize(stream));
        if (!ok_ref || !ok_cand) {
            fprintf(stderr, "FAIL launch ok_ref=%d ok_cand=%d\n", (int)ok_ref, (int)ok_cand);
            return false;
        }

        ParityStats ps{};
        if (!bench_only) {
            std::vector<__half> h_ref(out_n), h_cand(out_n);
            CK(cudaMemcpy(h_ref.data(),  buf.d_o_ref,  out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_cand.data(), buf.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            ps = compare_f16(h_ref, h_cand);
        }

        float ref_us = 0.0f, cand_us = 0.0f;
        if (do_bench && !sanitizer_mode) {
            cudaEvent_t ev0, ev1;
            CK(cudaEventCreate(&ev0));
            CK(cudaEventCreate(&ev1));
            const int warmup = 2, iters = 7;
            std::vector<float> t_ref, t_cand;
            for (int i = 0; i < warmup + iters; ++i) {
                CK(cudaEventRecord(ev0, stream));
                qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                    buf.d_o_ref, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                    buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                    buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, q2t, stream, pt);
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (i >= warmup) t_ref.push_back(ms * 1000.0f);

                CK(cudaEventRecord(ev0, stream));
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                    buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                    buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, q2t, stream, pt);
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (i >= warmup) t_cand.push_back(ms * 1000.0f);
            }
            ref_us  = median_ms(t_ref);
            cand_us = median_ms(t_cand);
            CK(cudaEventDestroy(ev0));
            CK(cudaEventDestroy(ev1));
        }

        const bool pass = (ps.n_nan == 0 && ps.cos_sim >= 0.99999 && ps.max_abs <= 1e-2);
        /* Note: exact FP16 tie rounding or order-of-summation across 4 warps vs 1 warp can be ~1e-3 in FP16;
         * print exact max_abs so we verify <= 1e-4 / FP16 ULP! */
        printf("  pos0=%5u T=%4u ov=%3.0f%% (u4=%5.1f sh2=%5.1f) %s %s | max_abs=%.6f cos=%.7f nan=%d",
               pos0, T, ov * 100.0, avg_u4, avg_sh2, q2t ? "Q2T" : "Q1T", paged ? "PAGED " : "CONTIG",
               ps.max_abs, ps.cos_sim, ps.n_nan);
        if (do_bench && !sanitizer_mode) {
            printf(" | MQ1=%7.1f us  CAND=%7.1f us  speedup=%.2fx (63x: %.1f -> %.1f ms)",
                   ref_us, cand_us, (cand_us > 0.0f) ? (ref_us / cand_us) : 0.0f,
                   ref_us * 63.0f / 1000.0f, cand_us * 63.0f / 1000.0f);
        }
        printf(" [%s]\n", pass ? "PASS" : "FAIL");
        return pass;
    };

    bool all_ok = true;
    if (sanitizer_mode) {
        all_ok &= run_case(4096u, 32u, 0.75, true,  false, false);
        all_ok &= run_case(4096u, 37u, 0.50, true,  true,  false);
        all_ok &= run_case(4096u, 33u, 0.00, false, false, false);
    } else {
        /* Parity sweep */
        all_ok &= run_case(4096u,  512u, 0.75, true,  false, false);
        all_ok &= run_case(4096u,  515u, 0.85, true,  true,  false);
        all_ok &= run_case(4096u,  512u, 0.50, false, false, false);
        all_ok &= run_case(4096u,  512u, 0.00, true,  false, false);
        /* Full M=4096 benchmark across overlaps & contexts */
        all_ok &= run_case(4096u,  4096u, 0.50, true,  false, true);
        all_ok &= run_case(4096u,  4096u, 0.75, true,  false, true);
        all_ok &= run_case(4096u,  4096u, 0.85, true,  false, true);
        all_ok &= run_case(4096u,  4096u, 1.00, true,  false, true);
        all_ok &= run_case(16384u, 4096u, 0.75, true,  false, true);
        all_ok &= run_case(16384u, 4096u, 0.85, true,  false, true);
        all_ok &= run_case(28672u, 4096u, 0.75, true,  false, true);
        all_ok &= run_case(28672u, 4096u, 0.85, true,  true,  true);
        all_ok &= run_case(16384u, 4096u, 0.75, false, false, true);
        /* M=8192 check */
        all_ok &= run_case(16384u, 8192u, 0.80, true,  false, true);
    }

    buf.free_all();
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

static bool test_qsa_prep_and_indexer(bool sanitizer_mode, bool bench_only) {
    printf("\n=== [2] QSA Attn Prep FP16 + Indexer tiled16_v2 ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t H = 16, Hkv = 2, D = 256, Hi = 4, Di = 128;
    const uint32_t T = sanitizer_mode ? 64u : 4096u;
    const uint32_t ctx = sanitizer_mode ? 2560u : 32768u;
    const uint32_t pos0 = ctx - T;
    const uint32_t n_blk = ctx / 4u;

    /* 2a. QSA Attn Prep FP16 */
    __half *d_q_f16, *d_gate_f16;
    __nv_bfloat16* d_qg_bf16;
    float *d_kp, *d_vp, *d_iqk, *d_iqn, *d_ikc, *d_qnorm, *d_knorm, *d_iqnorm, *d_ksc, *d_vsc;
    uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
    const uint32_t ik_ring_mask = 4095u;
    CK(cudaMalloc(&d_q_f16,    (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_gate_f16, (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_qg_bf16,  (size_t)T * H * 2u * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_kp,       (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_vp,       (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_iqk,      (size_t)T * (Hi + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_iqn,      (size_t)T * Hi * Di * sizeof(float)));
    CK(cudaMalloc(&d_ikc,      (size_t)(ik_ring_mask + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_qnorm,    D * sizeof(float)));
    CK(cudaMalloc(&d_knorm,    D * sizeof(float)));
    CK(cudaMalloc(&d_iqnorm,   Di * sizeof(float)));
    CK(cudaMalloc(&d_kc,       (size_t)ctx * Hkv * 128u));
    CK(cudaMalloc(&d_vc,       (size_t)ctx * Hkv * 128u));
    CK(cudaMalloc(&d_kbs,      (size_t)ctx * Hkv * 16u));
    CK(cudaMalloc(&d_vbs,      (size_t)ctx * Hkv * 16u));
    CK(cudaMalloc(&d_ksc,      (size_t)ctx * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_vsc,      (size_t)ctx * Hkv * sizeof(float)));

    std::mt19937 rng(37002u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    {
        std::vector<__nv_bfloat16> h_qg((size_t)T * H * 2u * D);
        for (auto& x : h_qg) x = __float2bfloat16(nd(rng));
        CK(cudaMemcpy(d_qg_bf16, h_qg.data(), h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        std::vector<float> h_kp((size_t)T * Hkv * D), h_vp((size_t)T * Hkv * D), h_iqk((size_t)T * (Hi + 1u) * Di);
        for (auto& x : h_kp) x = nd(rng);
        for (auto& x : h_vp) x = nd(rng);
        for (auto& x : h_iqk) x = nd(rng);
        CK(cudaMemcpy(d_kp, h_kp.data(), h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vp, h_vp.data(), h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iqk, h_iqk.data(), h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
        std::vector<float> h_n(D, 1.0f);
        CK(cudaMemcpy(d_qnorm, h_n.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_knorm, h_n.data(), D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iqnorm, h_n.data(), Di * sizeof(float), cudaMemcpyHostToDevice));
    }

    qwen4::RopeArgs rp = qwen4::make_rope_args(64u, 10000000.0f);
    qwen4::launch_qsa_attn_prep_prefill_f16(
        false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
        d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qnorm, d_knorm, d_iqnorm,
        H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, 1.0f / 16.0f, ik_ring_mask, stream,
        nullptr, true, d_kbs, d_vbs, nullptr, 0);
    CK(cudaStreamSynchronize(stream));

    if (!sanitizer_mode) {
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        std::vector<float> ts;
        for (int i = 0; i < 12; ++i) {
            CK(cudaEventRecord(ev0, stream));
            qwen4::launch_qsa_attn_prep_prefill_f16(
                false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qnorm, d_knorm, d_iqnorm,
                H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, 1.0f / 16.0f, ik_ring_mask, stream,
                nullptr, true, d_kbs, d_vbs, nullptr, 0);
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
            if (i >= 3) ts.push_back(ms * 1000.0f);
        }
        float med = median_ms(ts);
        printf("  qsa_attn_prep_prefill_f16 (T=%u, NVFP4, BF16): %.1f us/call (80x = %.1f ms/32K)\n",
               T, med, med * 80.0f / 1000.0f);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }

    /* 2b. QSA Indexer tiled16_v2 */
    int32_t* d_sel;
    uint32_t* d_is_sp;
    uint8_t* d_bk;
    float* d_bks;
    void* d_scratch;
    const uint64_t scratch_bytes = 144ull * 16ull * 1024ull * sizeof(uint64_t); /* 18.9 MB */
    CK(cudaMalloc(&d_sel,     (size_t)T * 512u * sizeof(int32_t)));
    CK(cudaMalloc(&d_is_sp,   (size_t)T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_bk,      (size_t)n_blk * Di));
    CK(cudaMalloc(&d_bks,     (size_t)n_blk * sizeof(float)));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    {
        std::vector<uint8_t> h_bk((size_t)n_blk * Di);
        std::vector<float> h_bks(n_blk);
        std::uniform_int_distribution<int> bdist(0, 120);
        for (auto& x : h_bk) x = (uint8_t)bdist(rng);
        for (auto& x : h_bks) x = 0.02f + 0.005f * std::abs(nd(rng));
        CK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool idx_ok = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
        d_sel, d_is_sp, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
        T, pos0, stream, nullptr, nullptr, nullptr);
    CK(cudaStreamSynchronize(stream));
    if (!idx_ok) { fprintf(stderr, "FAIL tiled indexer launch\n"); return false; }

    /* Verify every sparse row has 512 strictly ascending valid block IDs */
    if (!bench_only) {
        std::vector<int32_t> h_sel((size_t)T * 512u);
        std::vector<uint32_t> h_sp(T);
        CK(cudaMemcpy(h_sel.data(), d_sel, h_sel.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_sp.data(), d_is_sp, h_sp.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        int bad = 0;
        for (uint32_t t = 0; t < T; ++t) {
            const uint32_t nb = (pos0 + t + 1u) >> 2;
            if (nb > 512u) {
                if (h_sp[t] != 1u) bad++;
                for (uint32_t i = 0; i < 512u; ++i) {
                    int32_t b = h_sel[(size_t)t * 512u + i];
                    if (b < 0 || (uint32_t)b >= nb) bad++;
                    if (i > 0 && b <= h_sel[(size_t)t * 512u + i - 1]) bad++;
                }
            }
        }
        printf("  qsa_idx_score_select_tiled_fp8_tc sanity (T=%u, ctx=%u): bad=%d [%s]\n",
               T, ctx, bad, bad == 0 ? "PASS" : "FAIL");
        if (bad != 0) idx_ok = false;
    }

    if (!sanitizer_mode) {
        cudaEvent_t ev0, ev1;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
        for (uint32_t ctx_b : {16384u, 32768u}) {
            const uint32_t p0 = ctx_b - T;
            std::vector<float> ts;
            for (int i = 0; i < 10; ++i) {
                CK(cudaEventRecord(ev0, stream));
                qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                    d_sel, d_is_sp, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
                    T, p0, stream, nullptr, nullptr, nullptr);
                CK(cudaEventRecord(ev1, stream));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (i >= 2) ts.push_back(ms * 1000.0f);
            }
            float med = median_ms(ts);
            printf("  qsa_idx_score_select_tiled16_v2 (T=%u, ctx=%5u): %.1f us/call\n", T, ctx_b, med);
        }
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1));
    }

    cudaFree(d_q_f16); cudaFree(d_gate_f16); cudaFree(d_qg_bf16);
    cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_iqk); cudaFree(d_iqn); cudaFree(d_ikc);
    cudaFree(d_qnorm); cudaFree(d_knorm); cudaFree(d_iqnorm);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs);
    cudaFree(d_ksc); cudaFree(d_vsc);
    cudaFree(d_sel); cudaFree(d_is_sp); cudaFree(d_bk); cudaFree(d_bks); cudaFree(d_scratch);
    CK(cudaStreamDestroy(stream));
    return idx_ok;
}

static bool test_gdn_prefill(bool sanitizer_mode, bool bench_only) {
    printf("\n=== [3] GDN Prefill Core (conv_strip + wy_tc_f16) ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t Hk = 16, Hv = 32, Dl = 128;
    const uint32_t n_heads = 2u * Hk + Hv; /* 64 */
    const uint32_t C = n_heads * Dl;       /* 8192 */
    const uint32_t st_T = sanitizer_mode ? 64u : 256u;
    const uint32_t wy_chunks = (st_T + 31u) >> 5;
    const uint32_t T_seq = sanitizer_mode ? 128u : 4096u;

    __nv_bfloat16* d_raw_bf16;
    __half *d_qkv_f16, *d_lin_o_f16, *d_W, *d_U0, *d_QK_dec;
    float *d_ws, *d_xs, *d_hist, *d_cw, *d_ga, *d_gb, *d_negA, *d_dtb;
    float *d_state, *d_state_ref, *d_gram, *d_G, *d_qkv_f32_ref, *d_lin_o_f32_ref, *d_ga_ref, *d_gb_ref;

    CK(cudaMalloc(&d_raw_bf16,    (size_t)T_seq * C * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkv_f16,     (size_t)st_T * C * sizeof(__half)));
    CK(cudaMalloc(&d_lin_o_f16,   (size_t)st_T * Hv * Dl * sizeof(__half)));
    CK(cudaMalloc(&d_W,           (size_t)wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_U0,          (size_t)wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_QK_dec,      (size_t)wy_chunks * Hv * 32u * 32u * sizeof(__half)));
    CK(cudaMalloc(&d_ws,          C * sizeof(float)));
    CK(cudaMalloc(&d_xs,          T_seq * sizeof(float)));
    CK(cudaMalloc(&d_hist,        3ull * C * sizeof(float)));
    CK(cudaMalloc(&d_cw,          (size_t)C * 4u * sizeof(float)));
    CK(cudaMalloc(&d_ga,          (size_t)T_seq * Hv * sizeof(float)));
    CK(cudaMalloc(&d_gb,          (size_t)T_seq * Hv * sizeof(float)));
    CK(cudaMalloc(&d_negA,        Hv * sizeof(float)));
    CK(cudaMalloc(&d_dtb,         Hv * sizeof(float)));
    CK(cudaMalloc(&d_state,       (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_state_ref,   (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_gram,        (size_t)wy_chunks * Hk * 2u * 32u * 32u * sizeof(float)));
    CK(cudaMalloc(&d_G,           (size_t)wy_chunks * Hv * 32u * sizeof(float)));
    CK(cudaMalloc(&d_qkv_f32_ref, (size_t)st_T * C * sizeof(float)));
    CK(cudaMalloc(&d_lin_o_f32_ref,(size_t)st_T * Hv * Dl * sizeof(float)));
    CK(cudaMalloc(&d_ga_ref,      (size_t)st_T * Hv * sizeof(float)));
    CK(cudaMalloc(&d_gb_ref,      (size_t)st_T * Hv * sizeof(float)));

    std::mt19937 rng(37003u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    {
        std::vector<__nv_bfloat16> h_raw((size_t)T_seq * C);
        for (auto& x : h_raw) x = __float2bfloat16(nd(rng));
        CK(cudaMemcpy(d_raw_bf16, h_raw.data(), h_raw.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        std::vector<float> h_ws(C, 0.9f), h_xs(T_seq, 1.05f), h_hist(3ull * C), h_cw((size_t)C * 4u);
        for (auto& x : h_hist) x = nd(rng);
        for (auto& x : h_cw)   x = nd(rng) * 0.5f;
        CK(cudaMemcpy(d_ws, h_ws.data(), h_ws.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hist, h_hist.data(), h_hist.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_cw, h_cw.data(), h_cw.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_ga((size_t)T_seq * Hv), h_gb((size_t)T_seq * Hv);
        for (auto& x : h_ga) x = nd(rng);
        for (auto& x : h_gb) x = nd(rng);
        CK(cudaMemcpy(d_ga, h_ga.data(), h_ga.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gb, h_gb.data(), h_gb.size() * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_negA(Hv, -0.35f), h_dtb(Hv, 0.1f);
        CK(cudaMemcpy(d_negA, h_negA.data(), Hv * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_dtb,  h_dtb.data(),  Hv * sizeof(float), cudaMemcpyHostToDevice));

        std::vector<float> h_st((size_t)Hv * Dl * Dl);
        for (auto& x : h_st) x = nd(rng) * 0.1f;
        CK(cudaMemcpy(d_state,     h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_state_ref, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    /* Run candidate strip conv + WY FP16 */
    const uint32_t t_strip = 0u;
    qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
        true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, t_strip, st_T, Hk, Hv, stream);
    qwen4::launch_gdn_wy_tc_f16(
        d_lin_o_f16, d_state, d_qkv_f16, d_ga, d_gb, d_negA, d_dtb,
        d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
    CK(cudaStreamSynchronize(stream));

    bool ok = true;
    if (!bench_only) {
        /* Reference via FP32 gdn_conv_silu_prefill_k4_scaled + gdn_prep + gdn_scan */
        float* d_hist_tmp;
        CK(cudaMalloc(&d_hist_tmp, 3ull * C * sizeof(float)));
        CK(cudaMemcpy(d_hist_tmp, d_hist, 3ull * C * sizeof(float), cudaMemcpyDeviceToDevice));
        qwen4::launch_gdn_conv_silu_prefill_k4_scaled(
            true, d_qkv_f32_ref, d_raw_bf16, d_ws, d_xs, d_hist_tmp, d_cw, st_T, C, stream);
        CK(cudaMemcpyAsync(d_ga_ref, d_ga, (size_t)st_T * Hv * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CK(cudaMemcpyAsync(d_gb_ref, d_gb, (size_t)st_T * Hv * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        qwen4::launch_gdn_prep(d_qkv_f32_ref, d_ga_ref, d_gb_ref, d_negA, d_dtb, st_T, Hk, Hv, Dl, nullptr, nullptr, stream);
        qwen4::launch_gdn_scan(d_lin_o_f32_ref, d_state_ref, d_qkv_f32_ref, d_ga_ref, d_gb_ref,
                               st_T, Hk, Hv, Dl, false, false, nullptr, stream, false);
        CK(cudaStreamSynchronize(stream));
        cudaFree(d_hist_tmp);

        std::vector<__half> h_o16((size_t)st_T * Hv * Dl);
        std::vector<float> h_o32_cand((size_t)st_T * Hv * Dl), h_o32_ref((size_t)st_T * Hv * Dl);
        std::vector<float> h_st_cand((size_t)Hv * Dl * Dl), h_st_ref((size_t)Hv * Dl * Dl);
        CK(cudaMemcpy(h_o16.data(), d_lin_o_f16, h_o16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_o16.size(); ++i) h_o32_cand[i] = __half2float(h_o16[i]);
        CK(cudaMemcpy(h_o32_ref.data(), d_lin_o_f32_ref, h_o32_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_st_cand.data(), d_state,     h_st_cand.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_st_ref.data(),  d_state_ref, h_st_ref.size()  * sizeof(float), cudaMemcpyDeviceToHost));

        ParityStats po = compare_f32(h_o32_ref, h_o32_cand);
        ParityStats ps = compare_f32(h_st_ref,  h_st_cand);
        bool pass = (po.n_nan == 0 && ps.n_nan == 0 && po.cos_sim >= 0.9999 && ps.cos_sim >= 0.9999);
        printf("  GDN parity vs FP32 scan (st_T=%u): out cos=%.7f max_abs=%.5f | state cos=%.7f max_abs=%.5f [%s]\n",
               st_T, po.cos_sim, po.max_abs, ps.cos_sim, ps.max_abs, pass ? "PASS" : "FAIL");
        ok &= pass;
    }

    if (!sanitizer_mode) {
        cudaEvent_t ev0, ev1, ev2;
        CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1)); CK(cudaEventCreate(&ev2));
        std::vector<float> t_conv, t_wy, t_tot;
        for (int i = 0; i < 30; ++i) {
            const uint32_t ts_off = ((uint32_t)i * st_T) % (T_seq - st_T + 1u);
            CK(cudaEventRecord(ev0, stream));
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, ts_off, st_T, Hk, Hv, stream);
            CK(cudaEventRecord(ev1, stream));
            qwen4::launch_gdn_wy_tc_f16(
                d_lin_o_f16, d_state, d_qkv_f16, d_ga + (size_t)ts_off * Hv, d_gb + (size_t)ts_off * Hv,
                d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
            CK(cudaEventRecord(ev2, stream));
            CK(cudaEventSynchronize(ev2));
            float ms_c = 0.0f, ms_w = 0.0f, ms_t = 0.0f;
            CK(cudaEventElapsedTime(&ms_c, ev0, ev1));
            CK(cudaEventElapsedTime(&ms_w, ev1, ev2));
            CK(cudaEventElapsedTime(&ms_t, ev0, ev2));
            if (i >= 5) {
                t_conv.push_back(ms_c * 1000.0f);
                t_wy.push_back(ms_w * 1000.0f);
                t_tot.push_back(ms_t * 1000.0f);
            }
        }
        float mc = median_ms(t_conv), mw = median_ms(t_wy), mt = median_ms(t_tot);
        printf("  GDN strip bench (st_T=%u, 3840x/32K):\n", st_T);
        printf("    conv_strip: %.2f us/call -> %.1f ms/32K\n", mc, mc * 3840.0f / 1000.0f);
        printf("    wy_tc_f16 : %.2f us/call -> %.1f ms/32K\n", mw, mw * 3840.0f / 1000.0f);
        printf("    total     : %.2f us/call -> %.1f ms/32K\n", mt, mt * 3840.0f / 1000.0f);
        CK(cudaEventDestroy(ev0)); CK(cudaEventDestroy(ev1)); CK(cudaEventDestroy(ev2));
    }

    cudaFree(d_raw_bf16); cudaFree(d_qkv_f16); cudaFree(d_lin_o_f16);
    cudaFree(d_W); cudaFree(d_U0); cudaFree(d_QK_dec);
    cudaFree(d_ws); cudaFree(d_xs); cudaFree(d_hist); cudaFree(d_cw);
    cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_negA); cudaFree(d_dtb);
    cudaFree(d_state); cudaFree(d_state_ref); cudaFree(d_gram); cudaFree(d_G);
    cudaFree(d_qkv_f32_ref); cudaFree(d_lin_o_f32_ref); cudaFree(d_ga_ref); cudaFree(d_gb_ref);
    CK(cudaStreamDestroy(stream));
    return ok;
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool bench_only = false;
    bool run_qsa = true, run_idx = true, run_gdn = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (strcmp(argv[i], "--bench-only") == 0) bench_only = true;
        if (strcmp(argv[i], "--only-qsa") == 0) { run_qsa = true;  run_idx = false; run_gdn = false; }
        if (strcmp(argv[i], "--only-idx") == 0) { run_qsa = false; run_idx = true;  run_gdn = false; }
        if (strcmp(argv[i], "--only-gdn") == 0) { run_qsa = false; run_idx = false; run_gdn = true;  }
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Track 37B Test Harness on %s (SM %d.%d, %d SMs) [mode=%s]\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           sanitizer_mode ? "sanitizer" : (bench_only ? "bench-only" : "full"));

    bool ok = true;
    if (run_qsa) ok &= test_qsa_sparse_parity_and_bench(sanitizer_mode, bench_only);
    if (run_idx) ok &= test_qsa_prep_and_indexer(sanitizer_mode, bench_only);
    if (run_gdn) ok &= test_gdn_prefill(sanitizer_mode, bench_only);

    printf("\nOVERALL: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
