/*
 * Track 38D Comprehensive Verification, Parity, Microbench, Power/Joules & Sanitizer Harness:
 *   1. QSA MQ1 L2-Hot CTA Scheduling & Cache-Hint Swizzle (L2_SCHED = 0, 1, 2, 3) @ 32K/64K/128K
 *   2. QSA Exact-Intersection Split-Private MQ2-OMMA-P2T vs MQ1 across 0%..100% overlap
 *   3. QSA MQ4-P2T 32K NLL Bug Root-Cause (mode=2 FP32 acc vs mode=3 FP16 acc p_scale_max=6.0 + Chunk 0 unsorted sel_blocks)
 *   4. QSA Indexer tiled16_v2 (WARPS=4 vs WARPS=8 BUF=768/1024) + attn_prep_prefill_f16 (CTA-shared RoPE)
 *   5. GDN Prefill Core: Fused Conv+Gram+WU (SPARKLES_GDN_FUSE_PREP_WY) + 3-Buffer 4-Barrier Recurrence V2 (SPARKLES_GDN_REC_V2) + CUDA Graph capture
 *   6. PLE 1-Pass Fused Gate+Conv V2 (1-wave 48-CTA + 2-barrier)
 *
 * Usage:
 *   ./test_s38d_qsa_gdn_prefill              # full parity + A/B microbench
 *   ./test_s38d_qsa_gdn_prefill --power      # also run sustained Watts/Joules power A/B
 *   ./test_s38d_qsa_gdn_prefill --sanitizer  # lightweight (<1 GiB) memcheck/racecheck mode covering ALL new kernels
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "qwen4_kernels.h"

#define CK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

namespace qwen4 {
void qsa_idx_set_v2_override(int mode);
void qsa_s38d_set_mq1_sched_override(int mode);
void qsa_s38d_set_mq2_p2t_override(int mode);
void qsa_s38d_set_mq4_p2t_override(int mode);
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

void gdn_s38d_set_fuse_prep_wy_override(int mode);
void gdn_s38d_set_rec_v2_override(int mode);
void gdn_s38d_set_discard_qk_override(int mode);
void gdn_s38d_flush_pending_conv();
void ple_s38d_set_fused_v2_override(int mode);
}

struct ParityStats {
    double max_abs = 0.0;
    double rel_l2  = 0.0;
    double cos_sim = 1.0;
    int    n_nan   = 0;
};

static ParityStats compare_f16(const std::vector<__half>& ref, const std::vector<__half>& cand) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, cand2 = 0.0;
    const size_t n = std::min(ref.size(), cand.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = (double)__half2float(ref[i]);
        const double vb = (double)__half2float(cand[i]);
        if (!std::isfinite(va) || !std::isfinite(vb)) { s.n_nan++; continue; }
        const double d = va - vb;
        if (std::abs(d) > s.max_abs) s.max_abs = std::abs(d);
        err2  += d * d;
        ref2  += va * va;
        cand2 += vb * vb;
        dot   += va * vb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    s.cos_sim = (ref2 > 0.0 && cand2 > 0.0) ? (dot / (std::sqrt(ref2) * std::sqrt(cand2))) : 1.0;
    return s;
}

static ParityStats compare_f32(const std::vector<float>& ref, const std::vector<float>& cand) {
    ParityStats s{};
    double err2 = 0.0, ref2 = 0.0, dot = 0.0, cand2 = 0.0;
    const size_t n = std::min(ref.size(), cand.size());
    for (size_t i = 0; i < n; ++i) {
        const double va = (double)ref[i];
        const double vb = (double)cand[i];
        if (!std::isfinite(va) || !std::isfinite(vb)) { s.n_nan++; continue; }
        const double d = va - vb;
        if (std::abs(d) > s.max_abs) s.max_abs = std::abs(d);
        err2  += d * d;
        ref2  += va * va;
        cand2 += vb * vb;
        dot   += va * vb;
    }
    s.rel_l2  = (ref2 > 0.0) ? std::sqrt(err2 / ref2) : std::sqrt(err2);
    s.cos_sim = (ref2 > 0.0 && cand2 > 0.0) ? (dot / (std::sqrt(ref2) * std::sqrt(cand2))) : 1.0;
    return s;
}

static float median_f(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

/* Optional power sampler using nvidia-smi during sustained loops */
static double sample_gpu_watts_once() {
    FILE* fp = popen("nvidia-smi --query-gpu=power.draw --format=csv,noheader,nounits 2>/dev/null", "r");
    if (!fp) return 0.0;
    double w = 0.0;
    if (fscanf(fp, "%lf", &w) != 1) w = 0.0;
    pclose(fp);
    return w;
}

template <typename Fn>
static void measure_sustained_power(const char* label, double calls_per_32k, Fn&& fn, cudaStream_t stream,
                                    double& out_ms_32k, double& out_watts, double& out_joules_32k) {
    /* Steady-state GPU power warmup (1.5s) BEFORE telemetry sampling so GB10's ~1s moving-average
     * power sensor settles completely (zero cold-start ramp bias!). */
    auto tw0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() < 1.5) {
        fn();
        CK(cudaStreamSynchronize(stream));
    }

    std::atomic<bool> stop{false};
    std::vector<double> watts_samples;
    std::thread sampler([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            double w = sample_gpu_watts_once();
            if (w > 1.0) watts_samples.push_back(w);
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
    });

    auto t0 = std::chrono::steady_clock::now();
    int iters = 0;
    double elapsed_s = 0.0;
    while (elapsed_s < 1.5 || iters < 10) {
        fn();
        CK(cudaStreamSynchronize(stream));
        ++iters;
        elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    stop.store(true, std::memory_order_relaxed);
    sampler.join();

    double ms_call = (elapsed_s * 1000.0) / (double)iters;
    double mean_w = 0.0;
    if (!watts_samples.empty()) {
        for (double w : watts_samples) mean_w += w;
        mean_w /= (double)watts_samples.size();
    }
    out_ms_32k     = ms_call * calls_per_32k;
    out_watts      = mean_w;
    out_joules_32k = mean_w * (out_ms_32k / 1000.0);
    printf("  [PWR] %-36s | %7.1f us/call | 32K=%6.1f ms | %5.1f W | %6.2f J/32K (%zu samples)\n",
           label, ms_call * 1000.0, out_ms_32k, mean_w, out_joules_32k, watts_samples.size());
}

static void make_sel_blocks(
    std::vector<int32_t>& out,
    uint32_t T_total, uint32_t pos0, uint32_t k_blocks, double ov, uint32_t seed,
    double* avg_sh2_out = nullptr)
{
    out.assign((size_t)T_total * k_blocks, 0);
    std::mt19937 rng(seed);
    std::vector<int32_t> cur(k_blocks);
    std::vector<uint8_t> used;

    auto init_row = [&](uint32_t nblk) {
        used.assign(nblk, 0u);
        cur.clear();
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
        const uint32_t pos  = pos0 + t;
        const uint32_t nblk = std::max(k_blocks, (pos + 1u) >> 2);
        if (t == 0u || prev_nblk == 0u || ov <= 0.0) {
            if (ov <= 0.0 && nblk >= 2u * k_blocks) {
                const uint32_t g_off = (t & 1u) * k_blocks;
                cur.resize(k_blocks);
                for (uint32_t i = 0; i < k_blocks; ++i) cur[i] = (int32_t)((g_off + i) % nblk);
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
                        used[old_b] = 0u; used[nb] = 1u; cur[slot] = (int32_t)nb;
                        break;
                    }
                }
            }
            std::sort(cur.begin(), cur.end());
        }
        prev_nblk = nblk;
        memcpy(&out[(size_t)t * k_blocks], cur.data(), k_blocks * sizeof(int32_t));
    }

    if (avg_sh2_out) {
        double sum_sh = 0.0;
        const uint32_t np = T_total / 2u;
        for (uint32_t p = 0; p < np; ++p) {
            const int32_t* a = &out[(size_t)(p * 2u) * k_blocks];
            const int32_t* b = &out[(size_t)(p * 2u + 1u) * k_blocks];
            uint32_t i = 0, j = 0, sh = 0;
            while (i < k_blocks && j < k_blocks) {
                if (a[i] == b[j]) { ++sh; ++i; ++j; }
                else if (a[i] < b[j]) ++i;
                else ++j;
            }
            sum_sh += (double)sh;
        }
        *avg_sh2_out = (np > 0) ? (sum_sh / (double)np) : 0.0;
    }
}

struct QsaBufs {
    uint32_t max_ctx = 0, max_T = 0;
    uint32_t H = 16, Hkv = 2, D = 256, k_blocks = 512;
    __half  *d_q = nullptr, *d_gate = nullptr, *d_o_ref = nullptr, *d_o_cand = nullptr;
    uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
    float   *d_ksc = nullptr, *d_vsc = nullptr;
    int32_t *d_sel = nullptr, *d_pt = nullptr;

    void alloc(uint32_t ctx_cap, uint32_t T_cap, uint32_t seed, bool spiky_logits = false) {
        max_ctx = ctx_cap; max_T = T_cap;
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
        std::uniform_int_distribution<int> bdist(0, 255);
        std::uniform_int_distribution<int> udist(0x28, 0x58);

        std::vector<__half> h_q(q_elems), h_g(q_elems);
        const float q_amp = spiky_logits ? 1.5f : 0.25f;
        for (size_t i = 0; i < q_elems; ++i) {
            h_q[i] = __float2half_rn(nd(rng) * q_amp);
            h_g[i] = __float2half_rn(nd(rng));
        }
        CK(cudaMemcpy(d_q,    h_q.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gate, h_g.data(), q_elems * sizeof(__half), cudaMemcpyHostToDevice));

        std::vector<uint8_t> h_kv(kv_slots * 128u), h_bs(kv_slots * 16u);
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = (uint8_t)bdist(rng);
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = (uint8_t)udist(rng);
        CK(cudaMemcpy(d_kc,  h_kv.data(), h_kv.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kbs, h_bs.data(), h_bs.size(), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < h_kv.size(); ++i) h_kv[i] = (uint8_t)bdist(rng);
        for (size_t i = 0; i < h_bs.size(); ++i) h_bs[i] = (uint8_t)udist(rng);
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

static bool test_qsa_sparse_suite(bool sanitizer_mode, bool power_mode) {
    printf("\n=== [1] QSA Sparse Attention: MQ1 L2-Swizzle + MQ2-P2T + MQ4 Root-Cause ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    QsaBufs buf;
    const uint32_t ctx_cap = sanitizer_mode ? 4608u : 131072u;
    const uint32_t T_cap   = sanitizer_mode ? 40u   : 4096u;
    buf.alloc(ctx_cap, T_cap, 38001u, false);

    bool all_ok = true;
    auto bench_fn = [&](auto&& launch_fn, int warmup, int iters) -> float {
        cudaEvent_t e0, e1;
        CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> ts;
        for (int i = 0; i < warmup + iters; ++i) {
            CK(cudaEventRecord(e0, stream));
            launch_fn();
            CK(cudaEventRecord(e1, stream));
            CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= warmup) ts.push_back(ms * 1000.0f);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        return median_f(ts);
    };

    /* 1A. MQ1 L2-Hot CTA Scheduling (L2_SCHED = 0, 1, 2, 3) */
    printf("\n--- [1A] MQ1 L2-Hot CTA Scheduling (L2_SCHED=0..3) ---\n");
    {
        std::vector<uint32_t> ctx_list = sanitizer_mode ? std::vector<uint32_t>{4608u} : std::vector<uint32_t>{32768u, 65536u, 131072u};
        const uint32_t T = sanitizer_mode ? 35u : 4096u;
        for (uint32_t ctx : ctx_list) {
            const uint32_t pos0 = ctx - T;
            std::vector<int32_t> h_sel;
            make_sel_blocks(h_sel, T, pos0, buf.k_blocks, 0.75, 38100u + ctx);
            CK(cudaMemcpy(buf.d_sel, h_sel.data(), (size_t)T * buf.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

            const size_t out_n = (size_t)T * buf.H * buf.D;
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq1_sched_override(0);
            CK(cudaMemsetAsync(buf.d_o_ref, 0, out_n * sizeof(__half), stream));
            qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                buf.d_o_ref, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
            CK(cudaStreamSynchronize(stream));
            std::vector<__half> h_ref(out_n), h_cand(out_n);
            CK(cudaMemcpy(h_ref.data(), buf.d_o_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

            float base_us = 0.0f;
            for (int sc = 0; sc <= 3; ++sc) {
                qwen4::qsa_s38d_set_mq1_sched_override(sc);
                CK(cudaMemsetAsync(buf.d_o_cand, 0, out_n * sizeof(__half), stream));
                qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                    buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                    buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                    buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(h_cand.data(), buf.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                ParityStats ps = compare_f16(h_ref, h_cand);
                bool ok = (ps.n_nan == 0 && ps.rel_l2 < 1e-4);
                all_ok &= ok;

                float us = 0.0f;
                if (!sanitizer_mode) {
                    us = bench_fn([&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                            buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                            buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                            buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
                    }, 2, 7);
                    if (sc == 0) base_us = us;
                }
                printf("  ctx=%6u T=%4u L2_SCHED=%d | rel_l2=%.2e max_abs=%.5f", ctx, T, sc, ps.rel_l2, ps.max_abs);
                if (!sanitizer_mode) {
                    printf(" | %7.1f us (%.3fx, 63x: %.1f ms, delta=%+.1f ms)",
                           us, base_us / us, us * 63.0f / 1000.0f, (us - base_us) * 63.0f / 1000.0f);
                }
                printf(" [%s]\n", ok ? "PASS" : "FAIL");
            }
        }
    }

    /* 1B. Exact-Intersection Split-Private MQ2-OMMA-P2T vs MQ1 */
    printf("\n--- [1B] Exact-Intersection Split-Private MQ2-OMMA-P2T vs MQ1 ---\n");
    {
        struct Case { uint32_t pos0, T; double ov; bool q2t, paged; };
        const std::vector<Case> cases = sanitizer_mode ? std::vector<Case>{
            {4096u, 32u, 0.75, true,  false},
            {4096u, 35u, 0.50, true,  true},
            {4096u, 33u, 0.00, false, false},
        } : std::vector<Case>{
            {4096u,  515u, 0.75, true,  true},
            {4096u,  512u, 0.00, true,  false},
            {4096u,  512u, 0.50, false, false},
            {28672u, 4096u, 0.00, true, false},
            {28672u, 4096u, 0.50, true, false},
            {28672u, 4096u, 0.70, true, false},
            {28672u, 4096u, 0.85, true, false},
            {28672u, 4096u, 0.95, true, false},
            {28672u, 4096u, 0.75, true, true},
            {61440u, 4096u, 0.70, true, false},
            {61440u, 4096u, 0.85, true, false},
        };

        for (const auto& c : cases) {
            double avg_sh2 = 0.0;
            std::vector<int32_t> h_sel;
            make_sel_blocks(h_sel, c.T, c.pos0, buf.k_blocks, c.ov, 38200u + c.pos0 + (uint32_t)(c.ov * 100), &avg_sh2);
            CK(cudaMemcpy(buf.d_sel, h_sel.data(), (size_t)c.T * buf.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
            const int32_t* pt = c.paged ? buf.d_pt : nullptr;
            const size_t out_n = (size_t)c.T * buf.H * buf.D;

            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq1_sched_override(0);
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
            CK(cudaMemsetAsync(buf.d_o_ref, 0, out_n * sizeof(__half), stream));
            bool ok_r = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                buf.d_o_ref, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, c.pos0, 0u, c.T, c.q2t, stream, pt);

            qwen4::qsa_s38d_set_mq2_p2t_override(1);
            CK(cudaMemsetAsync(buf.d_o_cand, 0, out_n * sizeof(__half), stream));
            bool ok_c = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, c.pos0, 0u, c.T, c.q2t, stream, pt);
            CK(cudaStreamSynchronize(stream));

            std::vector<__half> h_ref(out_n), h_cand(out_n);
            CK(cudaMemcpy(h_ref.data(),  buf.d_o_ref,  out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_cand.data(), buf.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            ParityStats ps = compare_f16(h_ref, h_cand);
            bool ok = ok_r && ok_c && (ps.n_nan == 0 && ps.rel_l2 < 1e-4);
            all_ok &= ok;

            printf("  pos0=%5u T=%4u ov=%3.0f%% (sh=%5.1f) %s %s | rel_l2=%.2e max_abs=%.5f",
                   c.pos0, c.T, c.ov * 100.0, avg_sh2, c.q2t ? "Q2T" : "Q1T", c.paged ? "PAGED " : "CONTIG",
                   ps.rel_l2, ps.max_abs);
            if (!sanitizer_mode && c.T == 4096u) {
                qwen4::qsa_s38d_set_mq2_p2t_override(0);
                float t_mq1 = bench_fn([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        buf.d_o_ref, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                        buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                        buf.k_blocks, buf.H, buf.Hkv, buf.D, c.pos0, 0u, c.T, c.q2t, stream, pt);
                }, 2, 7);
                qwen4::qsa_s38d_set_mq2_p2t_override(1);
                float t_mq2 = bench_fn([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                        buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                        buf.k_blocks, buf.H, buf.Hkv, buf.D, c.pos0, 0u, c.T, c.q2t, stream, pt);
                }, 2, 7);
                printf(" | MQ1=%6.1f us MQ2=%6.1f us (%.3fx, 63x: %.1f->%.1f ms)",
                       t_mq1, t_mq2, t_mq1 / t_mq2, t_mq1 * 63.0f / 1000.0f, t_mq2 * 63.0f / 1000.0f);
            }
            printf(" [%s]\n", ok ? "PASS" : "FAIL");
        }
    }

    /* 1C. MQ4-P2T 32K NLL Bug Root-Cause Diagnostic */
    printf("\n--- [1C] MQ4-P2T Root-Cause Diagnostic (mode=2 F32 acc vs mode=3 F16 acc + Unsorted Chunk0) ---\n");
    {
        QsaBufs spiky;
        spiky.alloc(4608u, 64u, 38300u, true /* spiky logits! */);
        const uint32_t T = 64u, pos0 = 4096u;
        std::vector<int32_t> h_sel;
        make_sel_blocks(h_sel, T, pos0, spiky.k_blocks, 0.75, 38301u);

        /* Test 1: Sorted sel_blocks on spiky logits (mode=2 vs mode=3 vs MQ1) */
        CK(cudaMemcpy(spiky.d_sel, h_sel.data(), (size_t)T * spiky.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
        const size_t out_n = (size_t)T * spiky.H * spiky.D;
        qwen4::qsa_s38d_set_mq1_sched_override(0);
        qwen4::qsa_s38d_set_mq2_p2t_override(0);
        qwen4::qsa_s38d_set_mq4_p2t_override(0);
        qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            spiky.d_o_ref, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
            spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
            spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
        CK(cudaStreamSynchronize(stream));
        std::vector<__half> h_ref(out_n), h_cand(out_n);
        CK(cudaMemcpy(h_ref.data(), spiky.d_o_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

        for (int m : {2, 3, 4}) {
            qwen4::qsa_s38d_set_mq4_p2t_override(m);
            CK(cudaMemsetAsync(spiky.d_o_cand, 0, out_n * sizeof(__half), stream));
            qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                spiky.d_o_cand, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
                spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
                spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_cand.data(), spiky.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            ParityStats ps = compare_f16(h_ref, h_cand);
            printf("  Sorted spiky logits MQ4_P2T=%d (%s) | rel_l2=%.2e max_abs=%.5f cos=%.7f\n",
                   m, (m == 2 ? "MQ4-F32" : (m == 3 ? "MQ4-F16-pmax6" : "MQ1-F16-pmax6")),
                   ps.rel_l2, ps.max_abs, ps.cos_sim);
        }

        /* Test 2: Unsorted sel_blocks mimicking Chunk 0 qsa_idx_select_blocks_kernel (ties appended at end!) */
        for (uint32_t t = 0; t < T; ++t) {
            int32_t* row = &h_sel[(size_t)t * spiky.k_blocks];
            /* Move 64 small block IDs to the end (exact behavior of qsa_idx_select_blocks_kernel ties!) */
            std::rotate(row, row + 64, row + spiky.k_blocks);
        }
        CK(cudaMemcpy(spiky.d_sel, h_sel.data(), (size_t)T * spiky.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
        qwen4::qsa_s38d_set_mq4_p2t_override(0);
        qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
            spiky.d_o_ref, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
            spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
            spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
        qwen4::qsa_s38d_set_mq4_p2t_override(2);
        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
            spiky.d_o_cand, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
            spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
            spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_ref.data(),  spiky.d_o_ref,  out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_cand.data(), spiky.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
        ParityStats ps_u = compare_f16(h_ref, h_cand);
        printf("  Unsorted Chunk0 ties MQ4_P2T=2 (F32)    | rel_l2=%.2e max_abs=%.5f cos=%.7f\n",
               ps_u.rel_l2, ps_u.max_abs, ps_u.cos_sim);

        /* Test 3: Outlier-V + Broad-Attention stress (tests FP16 PV acc overflow ceiling: 32*6*336=64512+P_lo>65504!) */
        {
            std::vector<uint8_t> h_vc_out((size_t)spiky.max_ctx * spiky.Hkv * 128u, 0x77u); /* all +6.0 in E2M1! */
            std::vector<uint8_t> h_vbs_out((size_t)spiky.max_ctx * spiky.Hkv * 16u, 0x7Eu); /* ue4m3=448.0! */
            std::vector<float>   h_vsc_out((size_t)spiky.max_ctx * spiky.Hkv, 1e-4f);
            CK(cudaMemcpy(spiky.d_vc,  h_vc_out.data(),  h_vc_out.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(spiky.d_vbs, h_vbs_out.data(), h_vbs_out.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(spiky.d_vsc, h_vsc_out.data(), h_vsc_out.size() * sizeof(float), cudaMemcpyHostToDevice));
            make_sel_blocks(h_sel, T, pos0, spiky.k_blocks, 0.75, 38301u);
            CK(cudaMemcpy(spiky.d_sel, h_sel.data(), (size_t)T * spiky.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));

            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
            qwen4::launch_qsa_attention_prefill_sparse_mq1_nvfp4_omma(
                spiky.d_o_ref, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
                spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
                spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_ref.data(), spiky.d_o_ref, out_n * sizeof(__half), cudaMemcpyDeviceToHost));

            for (int m : {2, 3, 4}) {
                qwen4::qsa_s38d_set_mq4_p2t_override(m);
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    spiky.d_o_cand, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
                    spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
                    spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(h_cand.data(), spiky.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                ParityStats ps = compare_f16(h_ref, h_cand);
                printf("  Outlier-V stress MQ4_P2T=%d (%s) | rel_l2=%.2e max_abs=%.5f n_nan=%d\n",
                       m, (m == 2 ? "MQ4-F32" : (m == 3 ? "MQ4-F16-pmax3fix" : "MQ1-F16-pmax6")),
                       ps.rel_l2, ps.max_abs, ps.n_nan);
            }
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq2_p2t_override(1);
            qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                spiky.d_o_cand, spiky.d_q, spiky.d_gate, spiky.d_kc, spiky.d_vc,
                spiky.d_ksc, spiky.d_vsc, spiky.d_kbs, spiky.d_vbs, spiky.d_sel,
                spiky.k_blocks, spiky.H, spiky.Hkv, spiky.D, pos0, 0u, T, true, stream, nullptr);
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(h_cand.data(), spiky.d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            ParityStats ps2 = compare_f16(h_ref, h_cand);
            printf("  Outlier-V stress MQ2_P2T=1 (MQ2-F32)    | rel_l2=%.2e max_abs=%.5f n_nan=%d\n",
                   ps2.rel_l2, ps2.max_abs, ps2.n_nan);
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
        }

        qwen4::qsa_s38d_set_mq4_p2t_override(0);
        spiky.free_all();
    }

    if (power_mode && !sanitizer_mode) {
        printf("\n--- [1D] QSA Sparse Sustained Power & Joules (32K, 63 calls/32K, steady-state) ---\n");
        const uint32_t T = 4096u, pos0 = 28672u;
        std::vector<int32_t> h_sel;
        make_sel_blocks(h_sel, T, pos0, buf.k_blocks, 0.75, 38400u);
        CK(cudaMemcpy(buf.d_sel, h_sel.data(), (size_t)T * buf.k_blocks * sizeof(int32_t), cudaMemcpyHostToDevice));
        double ms0, w0, j0, ms1, w1, j1, ms2, w2, j2;

        qwen4::qsa_s38d_set_mq4_p2t_override(0);
        qwen4::qsa_s38d_set_mq2_p2t_override(0);
        qwen4::qsa_s38d_set_mq1_sched_override(0);
        measure_sustained_power("MQ1-P2T baseline (SCHED=0)", 63.0, [&]() {
            qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
        }, stream, ms0, w0, j0);

        qwen4::qsa_s38d_set_mq1_sched_override(3);
        measure_sustained_power("MQ1-P2T Adaptive L2-Hot (SCHED=3)", 63.0, [&]() {
            qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
        }, stream, ms1, w1, j1);

        qwen4::qsa_s38d_set_mq2_p2t_override(1);
        measure_sustained_power("MQ2-P2T Exact-Split (ov=75%)", 63.0, [&]() {
            qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                buf.d_o_cand, buf.d_q, buf.d_gate, buf.d_kc, buf.d_vc,
                buf.d_ksc, buf.d_vsc, buf.d_kbs, buf.d_vbs, buf.d_sel,
                buf.k_blocks, buf.H, buf.Hkv, buf.D, pos0, 0u, T, true, stream, nullptr);
        }, stream, ms2, w2, j2);
        qwen4::qsa_s38d_set_mq2_p2t_override(0);
    }

    qwen4::qsa_s38d_set_mq1_sched_override(-1);
    qwen4::qsa_s38d_set_mq2_p2t_override(-1);
    qwen4::qsa_s38d_set_mq4_p2t_override(-1);
    buf.free_all();
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

static bool test_qsa_idx_and_prep(bool sanitizer_mode) {
    printf("\n=== [2] QSA Indexer tiled16_v2 (WARPS=4 vs WARPS=8) + Attn Prep FP16 ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t H = 16, Hkv = 2, D = 256, Hi = 4, Di = 128;
    const uint32_t T = sanitizer_mode ? 64u : 4096u;
    const uint32_t ctx = sanitizer_mode ? 2560u : 32768u;
    const uint32_t pos0 = ctx - T;
    const uint32_t n_blk = ctx / 4u;
    const uint32_t ik_ring_mask = 4095u;

    __half *d_q_f16, *d_gate_f16;
    __nv_bfloat16* d_qg_bf16;
    float *d_qg_f32, *d_q_f32_ref, *d_gate_f32_ref;
    float *d_kp, *d_vp, *d_iqk, *d_iqn, *d_iqn_ref, *d_ikc, *d_ikc_ref, *d_qnorm, *d_knorm, *d_iqnorm, *d_ksc, *d_vsc;
    uint8_t *d_kc, *d_vc, *d_kbs, *d_vbs;
    CK(cudaMalloc(&d_q_f16,        (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_gate_f16,     (size_t)T * H * D * sizeof(__half)));
    CK(cudaMalloc(&d_qg_bf16,      (size_t)T * H * 2u * D * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qg_f32,       (size_t)T * H * 2u * D * sizeof(float)));
    CK(cudaMalloc(&d_q_f32_ref,    (size_t)T * H * D * sizeof(float)));
    CK(cudaMalloc(&d_gate_f32_ref, (size_t)T * H * D * sizeof(float)));
    CK(cudaMalloc(&d_kp,           (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_vp,           (size_t)T * Hkv * D * sizeof(float)));
    CK(cudaMalloc(&d_iqk,          (size_t)T * (Hi + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_iqn,          (size_t)T * Hi * Di * sizeof(float)));
    CK(cudaMalloc(&d_iqn_ref,      (size_t)T * Hi * Di * sizeof(float)));
    CK(cudaMalloc(&d_ikc,          (size_t)(ik_ring_mask + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_ikc_ref,      (size_t)(ik_ring_mask + 1u) * Di * sizeof(float)));
    CK(cudaMalloc(&d_qnorm,        D * sizeof(float)));
    CK(cudaMalloc(&d_knorm,        D * sizeof(float)));
    CK(cudaMalloc(&d_iqnorm,       Di * sizeof(float)));
    CK(cudaMalloc(&d_kc,           (size_t)ctx * Hkv * 128u));
    CK(cudaMalloc(&d_vc,           (size_t)ctx * Hkv * 128u));
    CK(cudaMalloc(&d_kbs,          (size_t)ctx * Hkv * 16u));
    CK(cudaMalloc(&d_vbs,          (size_t)ctx * Hkv * 16u));
    CK(cudaMalloc(&d_ksc,          (size_t)ctx * Hkv * sizeof(float)));
    CK(cudaMalloc(&d_vsc,          (size_t)ctx * Hkv * sizeof(float)));

    std::mt19937 rng(38002u);
    std::normal_distribution<float> nd(0.0f, 0.5f);
    {
        std::vector<__nv_bfloat16> h_qg((size_t)T * H * 2u * D);
        std::vector<float> h_qg32(h_qg.size());
        for (size_t i = 0; i < h_qg.size(); ++i) {
            h_qg[i] = __float2bfloat16(nd(rng));
            h_qg32[i] = __bfloat162float(h_qg[i]);
        }
        CK(cudaMemcpy(d_qg_bf16, h_qg.data(),   h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_qg_f32,  h_qg32.data(), h_qg32.size() * sizeof(float), cudaMemcpyHostToDevice));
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
    const float q_sc = 1.0f / 16.0f;
    qwen4::launch_qsa_attn_prep(
        false, d_q_f32_ref, d_gate_f32_ref, d_kc, d_vc, d_ksc, d_vsc, d_iqn_ref, d_ikc_ref,
        d_qg_f32, d_kp, d_vp, d_iqk, d_qnorm, d_knorm, d_iqnorm,
        H, Hkv, D, Hi, Di, pos0, T, nullptr, 1e-6f, rp, ik_ring_mask, nullptr, stream,
        nullptr, true, d_kbs, d_vbs, nullptr, 0);
    qwen4::launch_qsa_attn_prep_prefill_f16(
        false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
        d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qnorm, d_knorm, d_iqnorm,
        H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, q_sc, ik_ring_mask, stream,
        nullptr, true, d_kbs, d_vbs, nullptr, 0);
    CK(cudaStreamSynchronize(stream));

    bool all_ok = true;
    {
        std::vector<__half> h_q16((size_t)T * H * D);
        std::vector<float> h_q32_ref((size_t)T * H * D), h_q32_cand((size_t)T * H * D);
        std::vector<float> h_iqn_r((size_t)T * Hi * Di), h_iqn_c((size_t)T * Hi * Di);
        CK(cudaMemcpy(h_q16.data(),    d_q_f16,     h_q16.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_q32_ref.data(),d_q_f32_ref, h_q32_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_iqn_r.data(),  d_iqn_ref,   h_iqn_r.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_iqn_c.data(),  d_iqn,       h_iqn_c.size() * sizeof(float), cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < h_q16.size(); ++i) { h_q32_ref[i] *= q_sc; h_q32_cand[i] = __half2float(h_q16[i]); }
        ParityStats pq = compare_f32(h_q32_ref, h_q32_cand);
        ParityStats pi = compare_f32(h_iqn_r, h_iqn_c);
        bool ok = (pq.n_nan == 0 && pi.n_nan == 0 && pq.rel_l2 < 1e-3 && pi.rel_l2 < 1e-6);
        all_ok &= ok;
        printf("  attn_prep_prefill_f16 parity vs FP32 prep | Q rel_l2=%.2e | IQN rel_l2=%.2e [%s]\n",
               pq.rel_l2, pi.rel_l2, ok ? "PASS" : "FAIL");
    }

    if (!sanitizer_mode) {
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        std::vector<float> ts;
        for (int i = 0; i < 12; ++i) {
            CK(cudaEventRecord(e0, stream));
            qwen4::launch_qsa_attn_prep_prefill_f16(
                false, true, d_q_f16, d_gate_f16, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                d_qg_bf16, nullptr, nullptr, d_kp, d_vp, d_iqk, d_qnorm, d_knorm, d_iqnorm,
                H, Hkv, D, Hi, Di, pos0, T, 1e-6f, rp, q_sc, ik_ring_mask, stream,
                nullptr, true, d_kbs, d_vbs, nullptr, 0);
            CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
            if (i >= 3) ts.push_back(ms * 1000.0f);
        }
        float med = median_f(ts);
        printf("  attn_prep_prefill_f16 (T=%u, CTA-RoPE): %.1f us/call (72x=%.1f ms, 80x=%.1f ms)\n",
               T, med, med * 72.0f / 1000.0f, med * 80.0f / 1000.0f);
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
    }

    /* 2b. QSA Indexer tiled16_v2: WARPS=4 (v2=1) vs WARPS=8 BUF=768 (v2=2) vs WARPS=8 BUF=1024 (v2=3) */
    int32_t *d_sel_ref, *d_sel_cand;
    uint32_t* d_is_sp;
    uint8_t* d_bk;
    float* d_bks;
    void* d_scratch;
    const uint64_t scratch_bytes = 144ull * 16ull * 1024ull * sizeof(uint64_t); /* 18.9 MB */
    CK(cudaMalloc(&d_sel_ref,  (size_t)T * 512u * sizeof(int32_t)));
    CK(cudaMalloc(&d_sel_cand, (size_t)T * 512u * sizeof(int32_t)));
    CK(cudaMalloc(&d_is_sp,    (size_t)T * sizeof(uint32_t)));
    CK(cudaMalloc(&d_bk,       (size_t)n_blk * Di));
    CK(cudaMalloc(&d_bks,      (size_t)n_blk * sizeof(float)));
    CK(cudaMalloc(&d_scratch,  scratch_bytes));
    {
        std::vector<uint8_t> h_bk((size_t)n_blk * Di);
        std::vector<float> h_bks(n_blk);
        std::uniform_int_distribution<int> bdist(0, 120);
        for (auto& x : h_bk) x = (uint8_t)bdist(rng);
        for (auto& x : h_bks) x = 0.02f + 0.005f * std::abs(nd(rng));
        CK(cudaMemcpy(d_bk, h_bk.data(), h_bk.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    qwen4::qsa_idx_set_v2_override(1);
    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
        d_sel_ref, d_is_sp, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
        T, pos0, stream, nullptr, nullptr, nullptr);
    CK(cudaStreamSynchronize(stream));
    std::vector<int32_t> h_sr((size_t)T * 512u), h_sc((size_t)T * 512u);
    CK(cudaMemcpy(h_sr.data(), d_sel_ref, h_sr.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

    for (int v2m : {1, 2, 3}) {
        qwen4::qsa_idx_set_v2_override(v2m);
        CK(cudaMemsetAsync(d_sel_cand, 0, h_sc.size() * sizeof(int32_t), stream));
        bool ok = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
            d_sel_cand, d_is_sp, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
            T, pos0, stream, nullptr, nullptr, nullptr);
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_sc.data(), d_sel_cand, h_sc.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
        int mism = 0;
        for (size_t i = 0; i < h_sr.size(); ++i) if (h_sr[i] != h_sc[i]) ++mism;
        ok = ok && (mism == 0);
        all_ok &= ok;

        printf("  tiled_v2 mode=%d (%s) ctx=%5u | bit_exact_mism=%d",
               v2m, (v2m == 1 ? "W4/B1024" : (v2m == 2 ? "W8/B768 " : "W8/B1024")), ctx, mism);
        if (!sanitizer_mode) {
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            for (uint32_t ctx_b : {16384u, 32768u}) {
                std::vector<float> ts;
                for (int i = 0; i < 10; ++i) {
                    CK(cudaEventRecord(e0, stream));
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                        d_sel_cand, d_is_sp, d_iqn, d_bk, d_bks, d_scratch, scratch_bytes,
                        T, ctx_b - T, stream, nullptr, nullptr, nullptr);
                    CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
                    float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (i >= 2) ts.push_back(ms * 1000.0f);
                }
                printf(" | %uK=%6.1f us", ctx_b / 1024u, median_f(ts));
            }
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }
        printf(" [%s]\n", ok ? "PASS" : "FAIL");
    }
    qwen4::qsa_idx_set_v2_override(-1);

    cudaFree(d_q_f16); cudaFree(d_gate_f16); cudaFree(d_qg_bf16);
    cudaFree(d_qg_f32); cudaFree(d_q_f32_ref); cudaFree(d_gate_f32_ref);
    cudaFree(d_kp); cudaFree(d_vp); cudaFree(d_iqk); cudaFree(d_iqn); cudaFree(d_iqn_ref);
    cudaFree(d_ikc); cudaFree(d_ikc_ref); cudaFree(d_qnorm); cudaFree(d_knorm); cudaFree(d_iqnorm);
    cudaFree(d_kc); cudaFree(d_vc); cudaFree(d_kbs); cudaFree(d_vbs); cudaFree(d_ksc); cudaFree(d_vsc);
    cudaFree(d_sel_ref); cudaFree(d_sel_cand); cudaFree(d_is_sp); cudaFree(d_bk); cudaFree(d_bks); cudaFree(d_scratch);
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

static bool test_gdn_and_ple(bool sanitizer_mode, bool power_mode) {
    printf("\n=== [3] GDN Prefill Core (Fused Conv+Gram+WU + 3-Buf 4-Bar Rec V2) & PLE 1-Pass V2 ===\n");
    cudaStream_t stream;
    CK(cudaStreamCreate(&stream));

    const uint32_t Hk = 16, Hv = 32, Dl = 128;
    const uint32_t C = (2u * Hk + Hv) * Dl; /* 8192 */
    const uint32_t st_T = sanitizer_mode ? 64u : 256u;
    const uint32_t wy_chunks = (st_T + 31u) >> 5;
    const uint32_t T_seq = sanitizer_mode ? 128u : 4096u;

    __nv_bfloat16* d_raw_bf16;
    __half *d_qkv_f16, *d_lin_o_ref, *d_lin_o_cand, *d_W, *d_U0, *d_QK_dec;
    float *d_ws, *d_xs, *d_hist, *d_cw, *d_ga, *d_gb, *d_negA, *d_dtb;
    float *d_state_init, *d_state_ref, *d_state_cand, *d_gram, *d_G;

    CK(cudaMalloc(&d_raw_bf16,   (size_t)T_seq * C * sizeof(__nv_bfloat16)));
    CK(cudaMalloc(&d_qkv_f16,    (size_t)st_T * C * sizeof(__half)));
    CK(cudaMalloc(&d_lin_o_ref,  (size_t)st_T * Hv * Dl * sizeof(__half)));
    CK(cudaMalloc(&d_lin_o_cand, (size_t)st_T * Hv * Dl * sizeof(__half)));
    CK(cudaMalloc(&d_W,          (size_t)wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_U0,         (size_t)wy_chunks * Hv * 32u * 128u * sizeof(__half)));
    CK(cudaMalloc(&d_QK_dec,     (size_t)wy_chunks * Hv * 32u * 32u * sizeof(__half)));
    CK(cudaMalloc(&d_ws,         C * sizeof(float)));
    CK(cudaMalloc(&d_xs,         T_seq * sizeof(float)));
    CK(cudaMalloc(&d_hist,       3ull * C * sizeof(float)));
    CK(cudaMalloc(&d_cw,         (size_t)C * 4u * sizeof(float)));
    CK(cudaMalloc(&d_ga,         (size_t)T_seq * Hv * sizeof(float)));
    CK(cudaMalloc(&d_gb,         (size_t)T_seq * Hv * sizeof(float)));
    CK(cudaMalloc(&d_negA,       Hv * sizeof(float)));
    CK(cudaMalloc(&d_dtb,        Hv * sizeof(float)));
    CK(cudaMalloc(&d_state_init, (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_state_ref,  (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_state_cand, (size_t)Hv * Dl * Dl * sizeof(float)));
    CK(cudaMalloc(&d_gram,       (size_t)wy_chunks * Hk * 2u * 32u * 32u * sizeof(float)));
    CK(cudaMalloc(&d_G,          (size_t)wy_chunks * Hv * 32u * sizeof(float)));

    std::mt19937 rng(38003u);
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
        CK(cudaMemcpy(d_state_init, h_st.data(), h_st.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    bool all_ok = true;

    /* Run baseline (FUSE=0, REC_V2=0) on both t_strip=0 (history halo) and t_strip=st_T (sequence halo), plus tail st_T-13 */
    auto run_gdn_pair = [&](uint32_t t_strip, uint32_t cur_T, bool vht, bool has_sc, int fuse, int rec2,
                            __half* dst_o, float* dst_st) {
        const uint32_t ch = (cur_T + 31u) >> 5;
        CK(cudaMemcpyAsync(dst_st, d_state_init, (size_t)Hv * Dl * Dl * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        qwen4::gdn_s38d_set_fuse_prep_wy_override(fuse);
        qwen4::gdn_s38d_set_rec_v2_override(rec2);
        qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
            true, d_qkv_f16, d_raw_bf16, has_sc ? d_ws : nullptr, has_sc ? d_xs : nullptr,
            d_hist, d_cw, t_strip, cur_T, Hk, Hv, stream);
        qwen4::launch_gdn_wy_tc_f16(
            dst_o, dst_st, d_qkv_f16,
            d_ga + (size_t)t_strip * Hv, d_gb + (size_t)t_strip * Hv,
            d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, ch, cur_T, Hk, Hv, vht, stream);
    };

    struct GdnCase { uint32_t t_strip, cur_T; bool vht, has_sc; };
    std::vector<GdnCase> gcases = {
        {0u,    st_T,       false, true},
        {st_T,  st_T,       false, false},
        {0u,    st_T - 13u, true,  true},
    };
    for (const auto& gc : gcases) {
        run_gdn_pair(gc.t_strip, gc.cur_T, gc.vht, gc.has_sc, 0, 0, d_lin_o_ref, d_state_ref);
        CK(cudaStreamSynchronize(stream));
        std::vector<__half> ho_r((size_t)gc.cur_T * Hv * Dl), ho_c((size_t)gc.cur_T * Hv * Dl);
        std::vector<float>  hs_r((size_t)Hv * Dl * Dl), hs_c((size_t)Hv * Dl * Dl);
        CK(cudaMemcpy(ho_r.data(), d_lin_o_ref, ho_r.size() * sizeof(__half), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(hs_r.data(), d_state_ref, hs_r.size() * sizeof(float),  cudaMemcpyDeviceToHost));

        for (int cfg = 1; cfg <= 3; ++cfg) {
            const int f = cfg & 1, r2 = (cfg >> 1) & 1;
            run_gdn_pair(gc.t_strip, gc.cur_T, gc.vht, gc.has_sc, f, r2, d_lin_o_cand, d_state_cand);
            CK(cudaStreamSynchronize(stream));
            CK(cudaMemcpy(ho_c.data(), d_lin_o_cand, ho_c.size() * sizeof(__half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(hs_c.data(), d_state_cand, hs_c.size() * sizeof(float),  cudaMemcpyDeviceToHost));
            ParityStats po = compare_f16(ho_r, ho_c);
            ParityStats ps = compare_f32(hs_r, hs_c);
            bool ok = (po.n_nan == 0 && ps.n_nan == 0 && po.rel_l2 < 1e-4 && ps.rel_l2 < 1e-4);
            all_ok &= ok;
            printf("  GDN t0=%3u T=%3u vht=%d sc=%d (FUSE=%d REC2=%d) | out rel_l2=%.2e max=%.5f | st rel_l2=%.2e [%s]\n",
                   gc.t_strip, gc.cur_T, (int)gc.vht, (int)gc.has_sc, f, r2,
                   po.rel_l2, po.max_abs, ps.rel_l2, ok ? "PASS" : "FAIL");
        }
    }

    /* CUDA Graph Capture & Replay Test (verifies node reduction 3 -> 2 per strip & 0 graph errors!) */
    {
        auto capture_and_count = [&](int fuse, int rec2) -> size_t {
            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            qwen4::gdn_s38d_set_fuse_prep_wy_override(fuse);
            qwen4::gdn_s38d_set_rec_v2_override(rec2);
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
            qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, 0u, st_T, Hk, Hv, stream);
            qwen4::launch_gdn_wy_tc_f16(
                d_lin_o_cand, d_state_cand, d_qkv_f16, d_ga, d_gb,
                d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
            CK(cudaStreamEndCapture(stream, &graph));
            size_t n_nodes = 0;
            CK(cudaGraphGetNodes(graph, nullptr, &n_nodes));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
            CK(cudaGraphLaunch(exec, stream));
            CK(cudaStreamSynchronize(stream));
            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));
            return n_nodes;
        };
        size_t n_base  = capture_and_count(0, 0);
        size_t n_fused = capture_and_count(1, 1);
        bool gok = (n_fused < n_base);
        all_ok &= gok;
        printf("  GDN CUDA Graph capture/replay: unfused=%zu nodes/strip -> fused=%zu nodes/strip (-%zu/strip = -%zu/4K) [%s]\n",
               n_base, n_fused, n_base - n_fused, (n_base - n_fused) * 480u, gok ? "PASS" : "FAIL");
    }

    if (!sanitizer_mode) {
        printf("\n--- [3B] GDN Strip A/B Microbench (st_T=%u, 16-strip 4K chunk, 3840x/32K) ---\n", st_T);
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        float base_us = 0.0f;
        struct GdnCfg { int f, dqk, r2; const char* name; };
        const GdnCfg cfgs[] = {
            {0, 0, 0, "FUSE=0 DQK=0 REC2=0 (v3.15.0 base)"},
            {1, 0, 0, "FUSE=1 DQK=0 REC2=0 (S38D default)"},
            {1, 1, 0, "FUSE=1 DQK=1 REC2=0"},
            {1, 0, 1, "FUSE=1 DQK=0 REC2=1"},
        };
        for (const auto& c : cfgs) {
            qwen4::gdn_s38d_set_fuse_prep_wy_override(c.f);
            qwen4::gdn_s38d_set_discard_qk_override(c.dqk);
            qwen4::gdn_s38d_set_rec_v2_override(c.r2);
            std::vector<float> ts;
            for (int i = 0; i < 16; ++i) {
                CK(cudaEventRecord(e0, stream));
                for (uint32_t s = 0; s < 16u; ++s) {
                    const uint32_t ts_off = s * st_T;
                    qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                        true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, ts_off, st_T, Hk, Hv, stream);
                    qwen4::launch_gdn_wy_tc_f16(
                        d_lin_o_cand, d_state_cand, d_qkv_f16,
                        d_ga + (size_t)ts_off * Hv, d_gb + (size_t)ts_off * Hv,
                        d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
                }
                CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
                float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
                if (i >= 4) ts.push_back((ms * 1000.0f) / 16.0f);
            }
            float med = median_f(ts);
            if (c.f == 0 && c.dqk == 0 && c.r2 == 0) base_us = med;
            printf("  GDN %-35s | %6.2f us/strip | 32K=%6.1f ms (%.3fx, delta=%+.1f ms)\n",
                   c.name, med, med * 3840.0f / 1000.0f, base_us / med, (med - base_us) * 3840.0f / 1000.0f);
        }
        CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));

        if (power_mode) {
            printf("\n--- [3C] GDN Sustained Power & Joules (3840 strips/32K, steady-state) ---\n");
            double ms0, w0, j0, ms1, w1, j1;
            uint32_t step = 0;
            qwen4::gdn_s38d_set_fuse_prep_wy_override(0);
            qwen4::gdn_s38d_set_discard_qk_override(0);
            qwen4::gdn_s38d_set_rec_v2_override(0);
            measure_sustained_power("GDN baseline (v3.15.0)", 3840.0 / 16.0, [&]() {
                for (int s = 0; s < 16; ++s) {
                    const uint32_t ts_off = ((step++) * st_T) % (T_seq - st_T + 1u);
                    qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                        true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, ts_off, st_T, Hk, Hv, stream);
                    qwen4::launch_gdn_wy_tc_f16(
                        d_lin_o_cand, d_state_cand, d_qkv_f16,
                        d_ga + (size_t)ts_off * Hv, d_gb + (size_t)ts_off * Hv,
                        d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
                }
            }, stream, ms0, w0, j0);

            qwen4::gdn_s38d_set_fuse_prep_wy_override(1);
            qwen4::gdn_s38d_set_discard_qk_override(0);
            qwen4::gdn_s38d_set_rec_v2_override(0);
            measure_sustained_power("GDN Track38D (FUSE=1 default)", 3840.0 / 16.0, [&]() {
                for (int s = 0; s < 16; ++s) {
                    const uint32_t ts_off = ((step++) * st_T) % (T_seq - st_T + 1u);
                    qwen4::launch_gdn_conv_silu_prep_f16_scaled_strip(
                        true, d_qkv_f16, d_raw_bf16, d_ws, d_xs, d_hist, d_cw, ts_off, st_T, Hk, Hv, stream);
                    qwen4::launch_gdn_wy_tc_f16(
                        d_lin_o_cand, d_state_cand, d_qkv_f16,
                        d_ga + (size_t)ts_off * Hv, d_gb + (size_t)ts_off * Hv,
                        d_negA, d_dtb, d_gram, d_W, d_U0, d_QK_dec, d_G, wy_chunks, st_T, Hk, Hv, false, stream);
                }
            }, stream, ms1, w1, j1);
            printf("  => GDN S38D Savings: %+.1f ms/32K, %+.2f J/32K (%.1f%% energy cut)\n",
                   ms1 - ms0, j1 - j0, (j0 > 0.0) ? ((j0 - j1) / j0 * 100.0) : 0.0);
        }
    }

    /* [3D] PLE 1-Pass Fused Gate+Conv V2 (1-wave 48-CTA + 2-barrier) */
    printf("\n--- [3D] PLE 1-Pass Fused Gate+Conv V2 (1-wave 48-CTA + 2-barrier) ---\n");
    {
        const uint32_t E = 2048u, hc = 4u, Tp = sanitizer_mode ? 64u : 4096u;
        const size_t r_n = (size_t)Tp * hc * E;
        float *d_R0, *d_R1, *d_R_init, *d_ph0, *d_ph1, *d_ph_init, *d_sc;
        float *d_pk, *d_pv, *d_gk, *d_gq, *d_gc, *d_pw;
        CK(cudaMalloc(&d_R0,      r_n * sizeof(float)));
        CK(cudaMalloc(&d_R1,      r_n * sizeof(float)));
        CK(cudaMalloc(&d_R_init,  r_n * sizeof(float)));
        CK(cudaMalloc(&d_ph0,     9ull * hc * E * sizeof(float)));
        CK(cudaMalloc(&d_ph1,     9ull * hc * E * sizeof(float)));
        CK(cudaMalloc(&d_ph_init, 9ull * hc * E * sizeof(float)));
        CK(cudaMalloc(&d_sc,      32ull * 9ull * hc * sizeof(float)));
        CK(cudaMalloc(&d_pk,      r_n * sizeof(float)));
        CK(cudaMalloc(&d_pv,      (size_t)Tp * E * sizeof(float)));
        CK(cudaMalloc(&d_gk,      (size_t)hc * E * sizeof(float)));
        CK(cudaMalloc(&d_gq,      (size_t)hc * E * sizeof(float)));
        CK(cudaMalloc(&d_gc,      (size_t)hc * E * sizeof(float)));
        CK(cudaMalloc(&d_pw,      (size_t)hc * E * 4u * sizeof(float)));
        {
            std::vector<float> v(r_n);
            for (auto& x : v) x = nd(rng);
            CK(cudaMemcpy(d_R_init, v.data(), r_n * sizeof(float), cudaMemcpyHostToDevice));
            for (auto& x : v) x = nd(rng);
            CK(cudaMemcpy(d_pk, v.data(), r_n * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> v2((size_t)Tp * E);
            for (auto& x : v2) x = nd(rng);
            CK(cudaMemcpy(d_pv, v2.data(), v2.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> vh(9ull * hc * E);
            for (auto& x : vh) x = nd(rng);
            CK(cudaMemcpy(d_ph_init, vh.data(), vh.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> gn((size_t)hc * E, 1.0f);
            CK(cudaMemcpy(d_gk, gn.data(), gn.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gq, gn.data(), gn.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gc, gn.data(), gn.size() * sizeof(float), cudaMemcpyHostToDevice));
            std::vector<float> pw((size_t)hc * E * 4u, 0.25f);
            CK(cudaMemcpy(d_pw, pw.data(), pw.size() * sizeof(float), cudaMemcpyHostToDevice));
        }

        CK(cudaMemcpy(d_R0,  d_R_init,  r_n * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_ph0, d_ph_init, 9ull * hc * E * sizeof(float), cudaMemcpyDeviceToDevice));
        qwen4::ple_s38d_set_fused_v2_override(0);
        bool ok0 = qwen4::launch_ple_gate_conv_fused_prefill(
            d_R0, d_ph0, d_sc, d_pk, d_pv, d_gk, d_gq, d_gc, d_pw, E, hc, Tp, 4u, 3u, 1e-6f, stream);

        CK(cudaMemcpy(d_R1,  d_R_init,  r_n * sizeof(float), cudaMemcpyDeviceToDevice));
        CK(cudaMemcpy(d_ph1, d_ph_init, 9ull * hc * E * sizeof(float), cudaMemcpyDeviceToDevice));
        qwen4::ple_s38d_set_fused_v2_override(1);
        bool ok1 = qwen4::launch_ple_gate_conv_fused_prefill(
            d_R1, d_ph1, d_sc, d_pk, d_pv, d_gk, d_gq, d_gc, d_pw, E, hc, Tp, 4u, 3u, 1e-6f, stream);
        CK(cudaStreamSynchronize(stream));

        std::vector<float> h_r0(r_n), h_r1(r_n), h_h0(9ull * hc * E), h_h1(9ull * hc * E);
        CK(cudaMemcpy(h_r0.data(), d_R0,  r_n * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_r1.data(), d_R1,  r_n * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_h0.data(), d_ph0, h_h0.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(h_h1.data(), d_ph1, h_h1.size() * sizeof(float), cudaMemcpyDeviceToHost));
        ParityStats pr = compare_f32(h_r0, h_r1);
        ParityStats ph = compare_f32(h_h0, h_h1);
        bool pok = ok0 && ok1 && (pr.n_nan == 0 && ph.n_nan == 0 && pr.rel_l2 < 1e-5 && ph.rel_l2 < 1e-5);
        all_ok &= pok;
        printf("  PLE fused V2 parity (T=%u) | R rel_l2=%.2e max=%.6f | hist rel_l2=%.2e [%s]\n",
               Tp, pr.rel_l2, pr.max_abs, ph.rel_l2, pok ? "PASS" : "FAIL");

        if (!sanitizer_mode) {
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            float t0_us = 0.0f, t1_us = 0.0f;
            for (int v2 = 0; v2 <= 1; ++v2) {
                qwen4::ple_s38d_set_fused_v2_override(v2);
                std::vector<float> ts;
                for (int i = 0; i < 16; ++i) {
                    CK(cudaEventRecord(e0, stream));
                    qwen4::launch_ple_gate_conv_fused_prefill(
                        d_R1, d_ph1, d_sc, d_pk, d_pv, d_gk, d_gq, d_gc, d_pw, E, hc, Tp, 4u, 3u, 1e-6f, stream);
                    CK(cudaEventRecord(e1, stream)); CK(cudaEventSynchronize(e1));
                    float ms = 0.0f; CK(cudaEventElapsedTime(&ms, e0, e1));
                    if (i >= 4) ts.push_back(ms * 1000.0f);
                }
                if (v2 == 0) t0_us = median_f(ts); else t1_us = median_f(ts);
            }
            printf("  PLE fused bench (T=%u, 8x/32K): V1(64CTA)=%.1f us -> V2(48CTA)=%.1f us (%.3fx, 8x: %.2f->%.2f ms)\n",
                   Tp, t0_us, t1_us, t0_us / t1_us, t0_us * 8.0f / 1000.0f, t1_us * 8.0f / 1000.0f);
            CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
        }

        cudaFree(d_R0); cudaFree(d_R1); cudaFree(d_R_init);
        cudaFree(d_ph0); cudaFree(d_ph1); cudaFree(d_ph_init); cudaFree(d_sc);
        cudaFree(d_pk); cudaFree(d_pv); cudaFree(d_gk); cudaFree(d_gq); cudaFree(d_gc); cudaFree(d_pw);
    }

    qwen4::gdn_s38d_set_fuse_prep_wy_override(-1);
    qwen4::gdn_s38d_set_rec_v2_override(-1);
    qwen4::ple_s38d_set_fused_v2_override(-1);
    cudaFree(d_raw_bf16); cudaFree(d_qkv_f16); cudaFree(d_lin_o_ref); cudaFree(d_lin_o_cand);
    cudaFree(d_W); cudaFree(d_U0); cudaFree(d_QK_dec);
    cudaFree(d_ws); cudaFree(d_xs); cudaFree(d_hist); cudaFree(d_cw);
    cudaFree(d_ga); cudaFree(d_gb); cudaFree(d_negA); cudaFree(d_dtb);
    cudaFree(d_state_init); cudaFree(d_state_ref); cudaFree(d_state_cand); cudaFree(d_gram); cudaFree(d_G);
    CK(cudaStreamDestroy(stream));
    return all_ok;
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false, power_mode = false;
    bool run_qsa = true, run_idx = true, run_gdn = true;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        if (strcmp(argv[i], "--power") == 0)     power_mode = true;
        if (strcmp(argv[i], "--only-qsa") == 0)  { run_qsa = true;  run_idx = false; run_gdn = false; }
        if (strcmp(argv[i], "--only-idx") == 0)  { run_qsa = false; run_idx = true;  run_gdn = false; }
        if (strcmp(argv[i], "--only-gdn") == 0)  { run_qsa = false; run_idx = false; run_gdn = true;  }
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    printf("Track 38D Harness on %s (SM %d.%d, %d SMs, L2=%.1f MiB) [mode=%s%s]\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.l2CacheSize / (1024.0 * 1024.0),
           sanitizer_mode ? "sanitizer" : "full", power_mode ? "+power" : "");

    bool ok = true;
    if (run_qsa) ok &= test_qsa_sparse_suite(sanitizer_mode, power_mode);
    if (run_idx) ok &= test_qsa_idx_and_prep(sanitizer_mode);
    if (run_gdn) ok &= test_gdn_and_ple(sanitizer_mode, power_mode);

    printf("\nOVERALL TRACK 38D: %s\n", ok ? "ALL PASS" : "FAILED");
    return ok ? 0 : 1;
}
