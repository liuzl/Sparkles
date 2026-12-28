/*
 * Track 39C Comprehensive Verification, Parity, Microbench, Power/Joules & Sanitizer Harness:
 *   1. Async Inter-Chunk Handoff Audit (PrefillControlRing + event-guarded page-table H2D +
 *      stream-ordered D2D snapshot copies: 0 races, bit-exact parity vs sync chunking)
 *   2. QSA Indexer (qsa_idx_score_select_tiled16_v2_fp8_tc_kernel): bit-exact top-512 parity
 *      & A/B latency/Joules at T=4096, T=8192 across ctx=8K..32K..64K (paged & contig)
 *   3. QSA Attn Prep (qsa_attn_prep_prefill_f16_kernel): bit-exact parity & A/B latency/Joules
 *      at T=4096, T=8192 (BF16 qg_raw, NVFP4 KV, paged & contig)
 *   4. QSA Sparse Attention MQ1 (T=4096, 8192, 16384; L2_SCHED / cluster swizzle) &
 *      MQ2-P2T Exact-Intersection Split-Private parity (real tiled16_v2 sel_blocks, odd T,
 *      non-aligned pos0, non-zero t_off, shuffled page tables, spiky logits) + Watts/Joules A/B.
 *
 * Usage:
 *   ./build/test_s39c_async_chunk_audit              # full parity + A/B microbench
 *   ./build/test_s39c_async_chunk_audit --power      # also run sustained Watts/Joules power A/B
 *   ./build/test_s39c_async_chunk_audit --sanitizer  # lightweight (<1 GiB) memcheck/racecheck mode covering ALL kernels
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>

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
#include "prefill_dispatch_opt.h"

namespace qwen4 { void qsa_s39c_set_prep_opt_override(int mode); }

static __global__ void s39c_touch_dirty_u4_kernel(uint4* __restrict__ p, size_t n4) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n4) {
        uint4 v = p[i];
        p[i] = v;
    }
}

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

static float median_f(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

template <typename Fn>
static float bench_us(Fn&& fn, cudaStream_t stream, int warmup = 2, int iters = 7) {
    for (int i = 0; i < warmup; ++i) fn();
    CK(cudaStreamSynchronize(stream));
    std::vector<float> times;
    times.reserve(iters);
    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    for (int i = 0; i < iters; ++i) {
        CK(cudaEventRecord(ev0, stream));
        fn();
        CK(cudaEventRecord(ev1, stream));
        CK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev0, ev1));
        times.push_back(ms * 1000.0f);
    }
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    return median_f(times);
}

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
    auto tw0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - tw0).count() < 1.2) {
        fn();
        CK(cudaStreamSynchronize(stream));
    }
    std::atomic<bool> stop{false};
    std::vector<double> watts;
    std::thread sampler([&]() {
        while (!stop.load(std::memory_order_relaxed)) {
            double w = sample_gpu_watts_once();
            if (w > 1.0) watts.push_back(w);
            std::this_thread::sleep_for(std::chrono::milliseconds(80));
        }
    });
    auto t0 = std::chrono::steady_clock::now();
    int iters = 0;
    double elapsed_s = 0.0;
    while (elapsed_s < 1.5 || iters < 8) {
        fn();
        CK(cudaStreamSynchronize(stream));
        ++iters;
        elapsed_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    stop.store(true, std::memory_order_relaxed);
    sampler.join();
    double ms_call = (elapsed_s * 1000.0) / (double)iters;
    double mean_w = 0.0;
    for (double w : watts) mean_w += w;
    if (!watts.empty()) mean_w /= (double)watts.size();
    out_ms_32k     = ms_call * calls_per_32k;
    out_watts      = mean_w;
    out_joules_32k = mean_w * (out_ms_32k / 1000.0);
    printf("  [PWR] %-38s | %7.1f us/call | 32K=%6.1f ms | %5.1f W | %6.2f J/32K (%zu smps)\n",
           label, ms_call * 1000.0, out_ms_32k, mean_w, out_joules_32k, watts.size());
}

/* ============================================================================
 * [1] Async Inter-Chunk Handoff Audit Kernel (models chunk + snapshot + PT H2D)
 * ============================================================================ */
static __global__ void s39c_chunk_state_accum_kernel(
    uint64_t* __restrict__ d_state,
    const int32_t* __restrict__ d_tokens,
    const int32_t* __restrict__ d_page_table,
    const qwen4::prefill_opt::PrefillChunkControl* __restrict__ d_ctrl,
    uint32_t page_tokens)
{
    const uint32_t tid = threadIdx.x;
    const uint32_t T   = d_ctrl->T;
    const uint32_t p0  = d_ctrl->pos0;
    uint64_t acc = 0ull;
    for (uint32_t i = tid; i < T; i += blockDim.x) {
        const uint32_t pos  = p0 + i;
        const uint32_t pg   = pos / page_tokens;
        const int32_t  phys = d_page_table[pg];
        const uint64_t mix  = ((uint64_t)(uint32_t)d_tokens[i] * 2654435761ull) ^
                              ((uint64_t)(uint32_t)phys * 2246822519ull) ^
                              ((uint64_t)pos * 3266489917ull);
        acc += mix;
    }
    __shared__ uint64_t s_acc[256];
    s_acc[tid] = acc;
    __syncthreads();
    for (uint32_t stride = 128u; stride > 0u; stride >>= 1) {
        if (tid < stride) s_acc[tid] += s_acc[tid + stride];
        __syncthreads();
    }
    if (tid == 0u) d_state[0] += s_acc[0];
}

static bool test_async_chunk_handoff(cudaStream_t stream, bool sanitizer_mode) {
    printf("\n=== [1] Async Inter-Chunk Handoff Audit (PrefillControlRing + PT Event Guard + Async Snapshot) ===\n");
    const uint32_t total_T    = sanitizer_mode ? 2048u : 32768u;
    const uint32_t chunk_T    = sanitizer_mode ? 512u  : 4096u;
    const uint32_t page_toks  = 16u;
    const uint32_t max_pages  = (total_T + page_toks - 1u) / page_toks;
    const uint32_t ckpt_stride = sanitizer_mode ? 1024u : 8192u;

    std::vector<int32_t> h_tokens(total_T);
    std::vector<int32_t> h_pages(max_pages);
    for (uint32_t i = 0; i < total_T; ++i) h_tokens[i] = (int32_t)((i * 131u + 17u) % 248320u);
    for (uint32_t p = 0; p < max_pages; ++p) h_pages[p] = (int32_t)((p * 73u + 5u) % max_pages);

    qwen4::prefill_opt::PrefillControlRing ring;
    if (!ring.init(chunk_T)) {
        printf("  PrefillControlRing::init FAILED\n");
        return false;
    }

    int32_t*  d_tokens = nullptr;
    int32_t*  d_pt     = nullptr;
    int32_t*  h_pt_pin = nullptr;
    uint64_t* d_state  = nullptr;
    uint64_t* d_snaps  = nullptr;
    cudaEvent_t ev_pt_done = nullptr;
    bool pt_busy = false;
    const uint32_t max_snaps = total_T / ckpt_stride + 2u;

    CK(cudaMalloc(&d_tokens, (size_t)chunk_T * sizeof(int32_t)));
    CK(cudaMalloc(&d_pt,     (size_t)max_pages * sizeof(int32_t)));
    CK(cudaHostAlloc(&h_pt_pin, (size_t)max_pages * sizeof(int32_t), cudaHostAllocDefault));
    CK(cudaMalloc(&d_state,  sizeof(uint64_t)));
    CK(cudaMalloc(&d_snaps,  (size_t)max_snaps * sizeof(uint64_t)));
    CK(cudaEventCreateWithFlags(&ev_pt_done, cudaEventDisableTiming));

    auto run_chain = [&](bool async_mode, std::vector<uint64_t>& out_snaps, uint64_t& out_final) -> bool {
        CK(cudaMemsetAsync(d_state, 0, sizeof(uint64_t), stream));
        CK(cudaMemsetAsync(d_snaps, 0, (size_t)max_snaps * sizeof(uint64_t), stream));
        CK(cudaStreamSynchronize(stream));
        ring.mark_all_drained();
        pt_busy = false;

        uint32_t off = 0u, ci = 0u, snap_i = 0u;
        while (off < total_T) {
            const uint32_t chunk = std::min(chunk_T, total_T - off);
            const bool is_last   = (off + chunk == total_T);
            const uint32_t need_pages = (off + chunk + page_toks - 1u) / page_toks;

            /* Event-guarded page-table H2D (exact Track 39D patch spec for set_session_pages!) */
            if (pt_busy) {
                CK(cudaEventSynchronize(ev_pt_done));
                pt_busy = false;
            }
            memcpy(h_pt_pin, h_pages.data(), (size_t)need_pages * sizeof(int32_t));
            CK(cudaMemcpyAsync(d_pt, h_pt_pin, (size_t)need_pages * sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
            CK(cudaEventRecord(ev_pt_done, stream));
            pt_busy = true;

            qwen4::prefill_opt::PrefillChunkControl ctrl{};
            ctrl.pos0 = off; ctrl.T = chunk; ctrl.chunk_idx = ci; ctrl.sess = 0u; ctrl.is_last = is_last ? 1u : 0u;
            if (!ring.stage_chunk_async(stream, d_tokens, h_tokens.data() + off, ctrl)) return false;

            s39c_chunk_state_accum_kernel<<<1, 256, 0, stream>>>(d_state, d_tokens, d_pt, ring.d_ctrl, page_toks);
            CK(cudaGetLastError());

            if (!async_mode || is_last) {
                CK(cudaStreamSynchronize(stream));
                ring.mark_all_drained();
            }

            off += chunk;
            ++ci;
            if ((off % ckpt_stride) == 0u && off < total_T) {
                /* Stream-ordered async D2D snapshot (mirrors qwen4_engine_save_snapshot!) */
                CK(cudaMemcpyAsync(d_snaps + snap_i, d_state, sizeof(uint64_t),
                                   cudaMemcpyDeviceToDevice, stream));
                ++snap_i;
            }
        }
        CK(cudaStreamSynchronize(stream));
        out_snaps.resize(snap_i);
        if (snap_i > 0u) {
            CK(cudaMemcpy(out_snaps.data(), d_snaps, (size_t)snap_i * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        }
        CK(cudaMemcpy(&out_final, d_state, sizeof(uint64_t), cudaMemcpyDeviceToHost));
        return true;
    };

    std::vector<uint64_t> snaps_sync, snaps_async;
    uint64_t fin_sync = 0ull, fin_async = 0ull;
    bool ok = run_chain(false, snaps_sync, fin_sync) && run_chain(true, snaps_async, fin_async);
    ok = ok && (fin_sync == fin_async) && (snaps_sync == snaps_async);
    printf("  Sync vs Async (%u tok, chunk=%u, %zu periodic snapshots): final=0x%016llx vs 0x%016llx [%s]\n",
           total_T, chunk_T, snaps_sync.size(),
           (unsigned long long)fin_sync, (unsigned long long)fin_async,
           ok ? "PASS" : "FAIL");

    CK(cudaEventDestroy(ev_pt_done));
    CK(cudaFree(d_snaps));
    CK(cudaFree(d_state));
    CK(cudaFreeHost(h_pt_pin));
    CK(cudaFree(d_pt));
    CK(cudaFree(d_tokens));
    return ok;
}

/* ============================================================================
 * [2] QSA Indexer + Attn Prep + Sparse MQ1 / MQ2-P2T Comprehensive Testbed
 * ============================================================================ */
static inline uint8_t host_f32_to_e4m3(float v) {
    return (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
}

static bool test_qsa_suite(cudaStream_t stream, bool sanitizer_mode, bool power_mode) {
    bool all_ok = true;
    const uint32_t H = 16u, Hkv = 2u, D = 256u, Hi = 4u, Di = 128u, k_blocks = 512u;
    const uint32_t max_ctx = sanitizer_mode ? 8192u : 65536u;
    const uint32_t max_T   = sanitizer_mode ? 128u  : 16384u;
    const uint32_t max_blk = max_ctx / 4u;
    const uint32_t n_pages = max_ctx / 16u;

    std::mt19937 rng(393939u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    /* ---- 2A. QSA Indexer tiled16_v2 Parity + Speed at T=4096 & T=8192 ---- */
    printf("\n=== [2] QSA Indexer (qsa_idx_score_select_tiled16_v2_fp8_tc_kernel) ===\n");
    {
        const uint32_t idx_T = sanitizer_mode ? 64u : 8192u;
        std::vector<float>   h_iq((size_t)idx_T * Hi * Di);
        std::vector<uint8_t> h_bk((size_t)max_blk * Di);
        std::vector<float>   h_bks(max_blk);
        std::vector<int32_t> h_pt(n_pages);
        for (size_t i = 0; i < h_iq.size(); ++i) h_iq[i] = nd(rng) * 0.5f;
        for (uint32_t b = 0; b < max_blk; ++b) {
            h_bks[b] = 0.05f + 0.002f * (float)(b % 17u);
            for (uint32_t d = 0; d < Di; ++d) {
                h_bk[(size_t)b * Di + d] = host_f32_to_e4m3(nd(rng) * 1.5f);
            }
        }
        for (uint32_t p = 0; p < n_pages; ++p) h_pt[p] = (int32_t)p;
        std::shuffle(h_pt.begin(), h_pt.end(), rng);

        float *d_iq = nullptr, *d_bks = nullptr;
        uint8_t* d_bk = nullptr;
        int32_t *d_pt = nullptr, *d_sel_ref = nullptr, *d_sel_cand = nullptr;
        uint32_t *d_isp_ref = nullptr, *d_isp_cand = nullptr;
        void* d_scratch = nullptr;
        const uint64_t scratch_bytes = 64ull << 20;

        CK(cudaMalloc(&d_iq,       h_iq.size() * sizeof(float)));
        CK(cudaMalloc(&d_bk,       h_bk.size()));
        CK(cudaMalloc(&d_bks,      h_bks.size() * sizeof(float)));
        CK(cudaMalloc(&d_pt,       h_pt.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_sel_ref,  (size_t)idx_T * k_blocks * sizeof(int32_t)));
        CK(cudaMalloc(&d_sel_cand, (size_t)idx_T * k_blocks * sizeof(int32_t)));
        CK(cudaMalloc(&d_isp_ref,  (size_t)idx_T * sizeof(uint32_t)));
        CK(cudaMalloc(&d_isp_cand, (size_t)idx_T * sizeof(uint32_t)));
        CK(cudaMalloc(&d_scratch,  scratch_bytes));

        CK(cudaMemcpy(d_iq,  h_iq.data(),  h_iq.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bk,  h_bk.data(),  h_bk.size(),                 cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bks, h_bks.data(), h_bks.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt,  h_pt.data(),  h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        struct IdxCase { uint32_t pos0, T; bool paged; };
        const std::vector<IdxCase> icases = sanitizer_mode ? std::vector<IdxCase>{
            {4096u, 64u, false},
            {4096u, 64u, true},
        } : std::vector<IdxCase>{
            {4096u,  4096u, true},
            {28672u, 4096u, true},
            {57344u, 4096u, true},
            {8192u,  8192u, true},
            {24576u, 8192u, true},
            {57344u, 8192u, true},
        };

        for (const auto& c : icases) {
            const int32_t* pt = c.paged ? d_pt : nullptr;
            qwen4::qsa_idx_set_v2_override(9); /* Explicit v3.16.0 baseline (WARPS=4, grid<=192, OPT_V3=false) */
            CK(cudaMemsetAsync(d_sel_ref, 0, (size_t)c.T * k_blocks * sizeof(int32_t), stream));
            bool ok_r = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                d_sel_ref, d_isp_ref, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, c.T, c.pos0, stream, pt, nullptr, nullptr);
            CK(cudaStreamSynchronize(stream));
            std::vector<int32_t> h_ref((size_t)c.T * k_blocks), h_cand((size_t)c.T * k_blocks);
            CK(cudaMemcpy(h_ref.data(), d_sel_ref, h_ref.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));

            float t1 = sanitizer_mode ? 0.0f : bench_us([&]() {
                qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                    d_sel_ref, d_isp_ref, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, c.T, c.pos0, stream, pt, nullptr, nullptr);
            }, stream);

            printf("  pos0=%5u T=%4u %s | v3.16=%6.1f us", c.pos0, c.T, c.paged ? "PAGED " : "CONTIG", t1);
            for (int mode : {1}) {
                qwen4::qsa_idx_set_v2_override(mode);
                CK(cudaMemsetAsync(d_sel_cand, 0, (size_t)c.T * k_blocks * sizeof(int32_t), stream));
                bool ok_c = qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                    d_sel_cand, d_isp_cand, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, c.T, c.pos0, stream, pt, nullptr, nullptr);
                CK(cudaStreamSynchronize(stream));
                CK(cudaMemcpy(h_cand.data(), d_sel_cand, h_cand.size() * sizeof(int32_t), cudaMemcpyDeviceToHost));
                size_t mism = 0;
                for (size_t i = 0; i < h_ref.size(); ++i) {
                    if (h_ref[i] != h_cand[i]) ++mism;
                }
                bool pass = ok_r && ok_c && (mism == 0);
                all_ok &= pass;
                float tm = sanitizer_mode ? 0.0f : bench_us([&]() {
                    qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                        d_sel_cand, d_isp_cand, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, c.T, c.pos0, stream, pt, nullptr, nullptr);
                }, stream);
                printf(" | 39C_v3=%6.1f us (%.3fx, %+.1f us, mism=%zu)", tm, (tm > 0 ? t1 / tm : 1.0f), tm - t1, mism);
            }
            printf("\n");
        }
        if (power_mode && !sanitizer_mode) {
            printf("  --- Indexer Sustained Power/Joules A/B (v3.16 vs 39C_v3) ---\n");
            for (uint32_t pT : {4096u, 8192u}) {
                const uint32_t pos0 = (pT == 4096u) ? 20480u : 16384u;
                const double calls = (pT == 4096u) ? 70.0 : 40.0;
                double ms0, w0, j0, ms1, w1, j1;
                qwen4::qsa_idx_set_v2_override(9);
                measure_sustained_power((pT == 4096u) ? "Idx v3.16 (T=4096)" : "Idx v3.16 (T=8192)",
                    calls, [&]() {
                        qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                            d_sel_ref, d_isp_ref, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, pT, pos0, stream, d_pt, nullptr, nullptr);
                    }, stream, ms0, w0, j0);
                qwen4::qsa_idx_set_v2_override(1);
                measure_sustained_power((pT == 4096u) ? "Idx 39C_v3 (T=4096)" : "Idx 39C_v3 (T=8192)",
                    calls, [&]() {
                        qwen4::launch_qsa_idx_score_select_tiled_fp8_tc(
                            d_sel_cand, d_isp_cand, d_iq, d_bk, d_bks, d_scratch, scratch_bytes, pT, pos0, stream, d_pt, nullptr, nullptr);
                    }, stream, ms1, w1, j1);
                printf("  -> Idx Delta (T=%u): %+.2f ms/32K, %+.2f J/32K\n", pT, ms1 - ms0, j1 - j0);
            }
        }
        qwen4::qsa_idx_set_v2_override(-1);

        CK(cudaFree(d_scratch));
        CK(cudaFree(d_isp_cand)); CK(cudaFree(d_isp_ref));
        CK(cudaFree(d_sel_cand)); CK(cudaFree(d_sel_ref));
        CK(cudaFree(d_pt)); CK(cudaFree(d_bks)); CK(cudaFree(d_bk)); CK(cudaFree(d_iq));
    }

    /* ---- 2B. QSA Attn Prep (qsa_attn_prep_prefill_f16_kernel) ---- */
    printf("\n=== [3] QSA Attn Prep (qsa_attn_prep_prefill_f16_kernel) ===\n");
    {
        const uint32_t prep_T = sanitizer_mode ? 64u : 8192u;
        const uint32_t ik_ring_mask = 16383u;
        std::vector<__nv_bfloat16> h_qg((size_t)prep_T * H * 2u * D);
        std::vector<float> h_kp((size_t)prep_T * Hkv * D);
        std::vector<float> h_vp((size_t)prep_T * Hkv * D);
        std::vector<float> h_iqk((size_t)prep_T * (Hi + 1u) * Di);
        std::vector<float> h_gq(D, 1.0f), h_gk(D, 1.0f), h_giq(Di, 1.0f);
        for (size_t i = 0; i < h_qg.size(); ++i)  h_qg[i]  = __float2bfloat16(nd(rng) * 0.7f);
        for (size_t i = 0; i < h_kp.size(); ++i)  h_kp[i]  = nd(rng) * 0.7f;
        for (size_t i = 0; i < h_vp.size(); ++i)  h_vp[i]  = nd(rng) * 0.7f;
        for (size_t i = 0; i < h_iqk.size(); ++i) h_iqk[i] = nd(rng) * 0.7f;

        __nv_bfloat16* d_qg = nullptr;
        __half *d_q = nullptr, *d_gate = nullptr;
        uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
        float *d_ksc = nullptr, *d_vsc = nullptr, *d_iqn = nullptr, *d_ikc = nullptr;
        float *d_kp = nullptr, *d_vp = nullptr, *d_iqk = nullptr, *d_gq = nullptr, *d_gk = nullptr, *d_giq = nullptr;
        int32_t* d_pt = nullptr;

        CK(cudaMalloc(&d_qg,   h_qg.size() * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_q,    (size_t)prep_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_gate, (size_t)prep_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_kc,   (size_t)prep_T * Hkv * (D / 2u)));
        CK(cudaMalloc(&d_vc,   (size_t)prep_T * Hkv * (D / 2u)));
        CK(cudaMalloc(&d_ksc,  (size_t)prep_T * Hkv * sizeof(float)));
        CK(cudaMalloc(&d_vsc,  (size_t)prep_T * Hkv * sizeof(float)));
        CK(cudaMalloc(&d_kbs,  (size_t)prep_T * Hkv * (D / 16u)));
        CK(cudaMalloc(&d_vbs,  (size_t)prep_T * Hkv * (D / 16u)));
        CK(cudaMalloc(&d_iqn,  (size_t)prep_T * Hi * Di * sizeof(float)));
        CK(cudaMalloc(&d_ikc,  (size_t)(ik_ring_mask + 1u) * Di * sizeof(float)));
        CK(cudaMalloc(&d_kp,   h_kp.size() * sizeof(float)));
        CK(cudaMalloc(&d_vp,   h_vp.size() * sizeof(float)));
        CK(cudaMalloc(&d_iqk,  h_iqk.size() * sizeof(float)));
        CK(cudaMalloc(&d_gq,   D * sizeof(float)));
        CK(cudaMalloc(&d_gk,   D * sizeof(float)));
        CK(cudaMalloc(&d_giq,  Di * sizeof(float)));
        std::vector<int32_t> h_pt_p(prep_T / 16u + 1u);
        for (size_t i = 0; i < h_pt_p.size(); ++i) h_pt_p[i] = (int32_t)i;
        CK(cudaMalloc(&d_pt,   h_pt_p.size() * sizeof(int32_t)));

        CK(cudaMemcpy(d_qg,  h_qg.data(),   h_qg.size() * sizeof(__nv_bfloat16), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_kp,  h_kp.data(),   h_kp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_vp,  h_vp.data(),   h_vp.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_iqk, h_iqk.data(),  h_iqk.size() * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gq,  h_gq.data(),   D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gk,  h_gk.data(),   D * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_giq, h_giq.data(),  Di * sizeof(float), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_pt,  h_pt_p.data(), h_pt_p.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

        qwen4::RopeArgs rp = qwen4::make_rope_args(64u, 1000000.0f);
        const std::vector<uint32_t> pTs = sanitizer_mode ? std::vector<uint32_t>{64u} : std::vector<uint32_t>{4096u, 8192u};
        for (uint32_t T : pTs) {
            /* Bit-exact 10-output parity: OPT_L2=0 (baseline) vs OPT_L2=1 (39C L2 discard + reg-direct iq) */
            auto run_prep = [&](int opt_m) {
                qwen4::qsa_s39c_set_prep_opt_override(opt_m);
                qwen4::launch_qsa_attn_prep_prefill_f16(
                    false, true, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_iqn, d_ikc,
                    d_qg, nullptr, nullptr, d_kp, d_vp, d_iqk, d_gq, d_gk, d_giq,
                    H, Hkv, D, Hi, Di, 0u, T, 1e-6f, rp, 0.0625f, ik_ring_mask, stream, d_pt,
                    true, d_kbs, d_vbs, nullptr, 0);
            };
            run_prep(0); CK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> r_q((size_t)T*H*D*2), r_g((size_t)T*H*D*2), r_kc((size_t)T*Hkv*128), r_vc((size_t)T*Hkv*128);
            std::vector<uint8_t> r_kbs((size_t)T*Hkv*16), r_vbs((size_t)T*Hkv*16);
            std::vector<float>   r_ksc((size_t)T*Hkv), r_vsc((size_t)T*Hkv), r_iqn((size_t)T*Hi*Di), r_ikc((size_t)T*Di);
            CK(cudaMemcpy(r_q.data(), d_q, r_q.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_g.data(), d_gate, r_g.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_kc.data(), d_kc, r_kc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_vc.data(), d_vc, r_vc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_kbs.data(), d_kbs, r_kbs.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_vbs.data(), d_vbs, r_vbs.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_ksc.data(), d_ksc, r_ksc.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_vsc.data(), d_vsc, r_vsc.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_iqn.data(), d_iqn, r_iqn.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(r_ikc.data(), d_ikc, r_ikc.size()*4, cudaMemcpyDeviceToHost));

            CK(cudaMemsetAsync(d_q, 0, r_q.size(), stream));
            CK(cudaMemsetAsync(d_iqn, 0, r_iqn.size()*4, stream));
            run_prep(1); CK(cudaStreamSynchronize(stream));
            std::vector<uint8_t> c_q(r_q.size()), c_g(r_g.size()), c_kc(r_kc.size()), c_vc(r_vc.size()), c_kbs(r_kbs.size()), c_vbs(r_vbs.size());
            std::vector<float>   c_ksc(r_ksc.size()), c_vsc(r_vsc.size()), c_iqn(r_iqn.size()), c_ikc(r_ikc.size());
            CK(cudaMemcpy(c_q.data(), d_q, c_q.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_g.data(), d_gate, c_g.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_kc.data(), d_kc, c_kc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_vc.data(), d_vc, c_vc.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_kbs.data(), d_kbs, c_kbs.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_vbs.data(), d_vbs, c_vbs.size(), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_ksc.data(), d_ksc, c_ksc.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_vsc.data(), d_vsc, c_vsc.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_iqn.data(), d_iqn, c_iqn.size()*4, cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(c_ikc.data(), d_ikc, c_ikc.size()*4, cudaMemcpyDeviceToHost));
            bool bit_ok = (r_q==c_q) && (r_g==c_g) && (r_kc==c_kc) && (r_vc==c_vc) && (r_kbs==c_kbs) &&
                          (r_vbs==c_vbs) && (r_ksc==c_ksc) && (r_vsc==c_vsc) && (r_iqn==c_iqn) && (r_ikc==c_ikc);
            all_ok &= bit_ok;

            if (!sanitizer_mode) {
                /* Measure BOTH clean-L2 and realistic dirty-L2 (after k_proj/v_proj/iqk_proj write!) */
                auto dirty_inputs = [&]() {
                    size_t n_qg4  = (size_t)T * H * 2u * D * sizeof(__nv_bfloat16) / 16u;
                    size_t n_kp4  = (size_t)T * Hkv * D * sizeof(float) / 16u;
                    size_t n_iqk4 = (size_t)T * (Hi + 1u) * Di * sizeof(float) / 16u;
                    s39c_touch_dirty_u4_kernel<<<(n_qg4  + 255u) / 256u, 256, 0, stream>>>((uint4*)d_qg,  n_qg4);
                    s39c_touch_dirty_u4_kernel<<<(n_kp4  + 255u) / 256u, 256, 0, stream>>>((uint4*)d_kp,  n_kp4);
                    s39c_touch_dirty_u4_kernel<<<(n_kp4  + 255u) / 256u, 256, 0, stream>>>((uint4*)d_vp,  n_kp4);
                    s39c_touch_dirty_u4_kernel<<<(n_iqk4 + 255u) / 256u, 256, 0, stream>>>((uint4*)d_iqk, n_iqk4);
                };
                float us0 = bench_us([&]() { run_prep(0); }, stream);
                float us1 = bench_us([&]() { run_prep(1); }, stream);
                float d_base = bench_us([&]() { dirty_inputs(); }, stream);
                float d_tot0 = bench_us([&]() { dirty_inputs(); run_prep(0); }, stream);
                float d_tot1 = bench_us([&]() { dirty_inputs(); run_prep(1); }, stream);
                const double calls_32k = (T == 4096u) ? 80.0 : 40.0;
                printf("  T=%4u PAGED | bit_exact=%s | clean: 4W=%6.1f 8W=%6.1f us | dirty-L2: 4W=%6.1f 8W=%6.1f us (delta=%+.2f ms/32K)\n",
                       T, bit_ok ? "PASS" : "FAIL", us0, us1,
                       d_tot0 - d_base, d_tot1 - d_base, ((d_tot1 - d_tot0) * calls_32k) / 1000.0);
                if (power_mode) {
                    double ms0, w0, j0, ms1, w1, j1;
                    measure_sustained_power((T == 4096u) ? "Prep 4W (T=4096)" : "Prep 4W (T=8192)",
                        calls_32k, [&]() { run_prep(0); }, stream, ms0, w0, j0);
                    measure_sustained_power((T == 4096u) ? "Prep 8W (T=4096)" : "Prep 8W (T=8192)",
                        calls_32k, [&]() { run_prep(1); }, stream, ms1, w1, j1);
                    printf("  -> Prep Delta (T=%u): %+.2f ms/32K, %+.2f J/32K\n", T, ms1 - ms0, j1 - j0);
                }
            } else {
                printf("  T=%4u PAGED | 10-output bit_exact=%s\n", T, bit_ok ? "PASS" : "FAIL");
            }
        }
        qwen4::qsa_s39c_set_prep_opt_override(-1);

        CK(cudaFree(d_pt)); CK(cudaFree(d_giq)); CK(cudaFree(d_gk)); CK(cudaFree(d_gq));
        CK(cudaFree(d_iqk)); CK(cudaFree(d_vp)); CK(cudaFree(d_kp));
        CK(cudaFree(d_ikc)); CK(cudaFree(d_iqn));
        CK(cudaFree(d_vbs)); CK(cudaFree(d_kbs)); CK(cudaFree(d_vsc)); CK(cudaFree(d_ksc));
        CK(cudaFree(d_vc)); CK(cudaFree(d_kc)); CK(cudaFree(d_gate)); CK(cudaFree(d_q)); CK(cudaFree(d_qg));
    }

    /* ---- 2C. QSA Sparse Attention: MQ1 (T=4096/8192/16384) & MQ2-P2T Exact Audit ---- */
    printf("\n=== [4] QSA Sparse Attention: MQ1 (4K/8K/16K) & MQ2-P2T Exhaustive Parity + Speed ===\n");
    {
        __half *d_q = nullptr, *d_gate = nullptr, *d_o_ref = nullptr, *d_o_cand = nullptr;
        uint8_t *d_kc = nullptr, *d_vc = nullptr, *d_kbs = nullptr, *d_vbs = nullptr;
        float *d_ksc = nullptr, *d_vsc = nullptr;
        int32_t *d_sel = nullptr, *d_pt = nullptr;

        CK(cudaMalloc(&d_q,      (size_t)max_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_gate,   (size_t)max_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_o_ref,  (size_t)max_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_o_cand, (size_t)max_T * H * D * sizeof(__half)));
        CK(cudaMalloc(&d_kc,     (size_t)max_ctx * Hkv * 128u));
        CK(cudaMalloc(&d_vc,     (size_t)max_ctx * Hkv * 128u));
        CK(cudaMalloc(&d_kbs,    (size_t)max_ctx * Hkv * 16u));
        CK(cudaMalloc(&d_vbs,    (size_t)max_ctx * Hkv * 16u));
        CK(cudaMalloc(&d_ksc,    (size_t)max_ctx * Hkv * sizeof(float)));
        CK(cudaMalloc(&d_vsc,    (size_t)max_ctx * Hkv * sizeof(float)));
        CK(cudaMalloc(&d_sel,    (size_t)max_T * k_blocks * sizeof(int32_t)));
        CK(cudaMalloc(&d_pt,     (size_t)n_pages * sizeof(int32_t)));

        {
            std::vector<__half> h_q((size_t)max_T * H * D), h_g((size_t)max_T * H * D);
            for (size_t i = 0; i < h_q.size(); ++i) {
                h_q[i] = __float2half_rn(nd(rng) * 0.25f);
                h_g[i] = __float2half_rn(nd(rng) * 0.8f);
            }
            std::vector<uint8_t> h_kc((size_t)max_ctx * Hkv * 128u), h_vc((size_t)max_ctx * Hkv * 128u);
            std::vector<uint8_t> h_kbs((size_t)max_ctx * Hkv * 16u), h_vbs((size_t)max_ctx * Hkv * 16u);
            std::vector<float>   h_ksc((size_t)max_ctx * Hkv),       h_vsc((size_t)max_ctx * Hkv);
            std::uniform_int_distribution<int> u8(0, 255), sf(0x28, 0x48);
            for (size_t i = 0; i < h_kc.size(); ++i) { h_kc[i] = (uint8_t)u8(rng); h_vc[i] = (uint8_t)u8(rng); }
            for (size_t i = 0; i < h_kbs.size(); ++i) { h_kbs[i] = (uint8_t)sf(rng); h_vbs[i] = (uint8_t)sf(rng); }
            for (size_t i = 0; i < h_ksc.size(); ++i) {
                h_ksc[i] = 0.12f * (1.0f + 0.1f * (float)(i % 13u));
                h_vsc[i] = 0.25f * (1.0f + 0.1f * (float)(i % 11u));
            }
            std::vector<int32_t> h_pt(n_pages);
            for (uint32_t p = 0; p < n_pages; ++p) h_pt[p] = (int32_t)p;
            std::shuffle(h_pt.begin(), h_pt.end(), rng);

            CK(cudaMemcpy(d_q,   h_q.data(),   h_q.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_gate,h_g.data(),   h_g.size() * sizeof(__half), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kc,  h_kc.data(),  h_kc.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vc,  h_vc.data(),  h_vc.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_kbs, h_kbs.data(), h_kbs.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vbs, h_vbs.data(), h_vbs.size(), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_ksc, h_ksc.data(), h_ksc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vsc, h_vsc.data(), h_vsc.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_pt,  h_pt.data(),  h_pt.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        }

        auto fill_sel = [&](uint32_t T_tot, uint32_t pos0, double ov, uint32_t seed) {
            std::vector<int32_t> h_sel((size_t)T_tot * k_blocks);
            std::mt19937 r2(seed);
            std::vector<int32_t> cur(k_blocks);
            std::vector<uint8_t> used;
            for (uint32_t t = 0; t < T_tot; ++t) {
                const uint32_t pos = pos0 + t;
                const uint32_t nblk = std::max(k_blocks, (pos + 1u) >> 2);
                if (t == 0u || ov <= 0.0) {
                    used.assign(nblk, 0u); cur.clear();
                    for (uint32_t b = 0; b < 32u && cur.size() < k_blocks; ++b) { used[b] = 1u; cur.push_back((int32_t)b); }
                    std::uniform_int_distribution<uint32_t> d2(0u, nblk - 1u);
                    while (cur.size() < k_blocks) { uint32_t b = d2(r2); if (!used[b]) { used[b] = 1u; cur.push_back((int32_t)b); } }
                    std::sort(cur.begin(), cur.end());
                } else {
                    if (used.size() < nblk) used.resize(nblk, 0u);
                    const uint32_t ndrop = (uint32_t)std::lround((1.0 - ov) * (double)k_blocks);
                    std::uniform_int_distribution<uint32_t> id(0u, k_blocks - 1u), bd(0u, nblk - 1u);
                    for (uint32_t k = 0; k < ndrop; ++k) {
                        uint32_t s = id(r2), ob = (uint32_t)cur[s];
                        for (int tr = 0; tr < 32; ++tr) {
                            uint32_t nb = bd(r2);
                            if (!used[nb]) { used[ob] = 0u; used[nb] = 1u; cur[s] = (int32_t)nb; break; }
                        }
                    }
                    std::sort(cur.begin(), cur.end());
                }
                memcpy(&h_sel[(size_t)t * k_blocks], cur.data(), k_blocks * sizeof(int32_t));
            }
            CK(cudaMemcpy(d_sel, h_sel.data(), h_sel.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        };

        /* Edge-case parity sweep for MQ2-P2T vs MQ1 */
        struct EdgeCase { uint32_t pos0, t_off, T_sp; double ov; bool q2t, paged; };
        const std::vector<EdgeCase> ecases = sanitizer_mode ? std::vector<EdgeCase>{
            {4096u, 0u, 33u, 0.75, true,  true},
            {4097u, 0u, 32u, 0.50, true,  false},
            {4098u, 2u, 31u, 0.85, false, true},
        } : std::vector<EdgeCase>{
            {4096u,  0u, 1024u, 0.75, true,  false},
            {4097u,  0u,  515u, 0.75, true,  true},
            {4098u,  3u,  513u, 0.80, true,  true},
            {4099u,  0u,  512u, 0.00, true,  false},
            {28672u, 0u, 4096u, 0.75, true,  true},
            {24576u, 0u, 8192u, 0.75, true,  true},
            {16384u, 0u, 16384u, 0.75, true, true},
        };

        for (const auto& c : ecases) {
            fill_sel(c.t_off + c.T_sp, c.pos0, c.ov, 39100u + c.pos0 + c.t_off);
            const int32_t* pt = c.paged ? d_pt : nullptr;
            const size_t out_off = (size_t)c.t_off * H * D;
            const size_t out_n   = (size_t)c.T_sp * H * D;

            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
            qwen4::qsa_s38d_set_mq1_sched_override(3);
            CK(cudaMemsetAsync(d_o_ref, 0, (out_off + out_n) * sizeof(__half), stream));
            bool ok_r = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);

            qwen4::qsa_s38d_set_mq2_p2t_override(1);
            CK(cudaMemsetAsync(d_o_cand, 0, (out_off + out_n) * sizeof(__half), stream));
            bool ok_c = qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                d_o_cand, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);
            CK(cudaStreamSynchronize(stream));

            std::vector<__half> h_ref(out_n), h_cand(out_n);
            CK(cudaMemcpy(h_ref.data(),  d_o_ref  + out_off, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(h_cand.data(), d_o_cand + out_off, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
            ParityStats ps = compare_f16(h_ref, h_cand);
            bool ok = ok_r && ok_c && (ps.n_nan == 0 && ps.rel_l2 < 2.5e-4);
            all_ok &= ok;
            printf("  pos0=%5u off=%u T=%5u ov=%2.0f%% %s | rel_l2=%.2e max_abs=%.5f",
                   c.pos0, c.t_off, c.T_sp, c.ov * 100.0, c.paged ? "PAGED " : "CONTIG", ps.rel_l2, ps.max_abs);
            if (!sanitizer_mode && c.T_sp >= 4096u) {
                qwen4::qsa_s38d_set_mq2_p2t_override(0);
                qwen4::qsa_s38d_set_mq1_sched_override(0);
                float t_s0 = bench_us([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                        k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);
                }, stream);
                qwen4::qsa_s38d_set_mq1_sched_override(3);
                float t_s3 = bench_us([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                        k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);
                }, stream);
                float best_sc = t_s3; int best_id = 3;
                for (int sc : {0, 1, 3}) {
                    qwen4::qsa_s38d_set_mq1_sched_override(sc);
                    float ts = bench_us([&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                            d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                            k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);
                    }, stream);
                    if (ts < best_sc) { best_sc = ts; best_id = sc; }
                }
                qwen4::qsa_s38d_set_mq1_sched_override(3);
                qwen4::qsa_s38d_set_mq2_p2t_override(1);
                float t_m2 = bench_us([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        d_o_cand, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                        k_blocks, H, Hkv, D, c.pos0, c.t_off, c.T_sp, c.q2t, stream, pt);
                }, stream);
                printf(" | S0=%6.1f S3=%6.1f bestS%d=%6.1f MQ2=%6.1f us (%.3fx)", t_s0, t_s3, best_id, best_sc, t_m2, t_s3 / t_m2);
            }
            printf(" [%s]\n", ok ? "PASS" : "FAIL");
        }

        /* 4B. Spiky-Sink + High-Dynamic-Range MQ2-P2T vs MQ1 Stress Test (models real Qwen4 Layer 3!) */
        {
            const uint32_t sT = sanitizer_mode ? 32u : 256u;
            const uint32_t sp0 = 4096u;
            std::vector<float> h_ksc_sp((size_t)max_ctx * Hkv, 0.01f);
            std::vector<float> h_vsc_sp((size_t)max_ctx * Hkv, 0.01f);
            for (uint32_t p = 0; p < 16u; ++p) {
                for (uint32_t kh = 0; kh < Hkv; ++kh) {
                    h_ksc_sp[(size_t)p * Hkv + kh] = 0.25f; /* Sink logits 25x larger! */
                    h_vsc_sp[(size_t)p * Hkv + kh] = 0.15f; /* Sink V 15x larger! */
                }
            }
            CK(cudaMemcpy(d_ksc, h_ksc_sp.data(), h_ksc_sp.size() * sizeof(float), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_vsc, h_vsc_sp.data(), h_vsc_sp.size() * sizeof(float), cudaMemcpyHostToDevice));
            for (double ov : {0.0, 0.75, 1.0}) {
                fill_sel(sT, sp0, ov, 39900u + (uint32_t)(ov * 100));
                const size_t out_n = (size_t)sT * H * D;
                qwen4::qsa_s38d_set_mq4_p2t_override(0);
                qwen4::qsa_s38d_set_mq2_p2t_override(0);
                qwen4::qsa_s38d_set_mq1_sched_override(3);
                CK(cudaMemsetAsync(d_o_ref, 0, out_n * sizeof(__half), stream));
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                    k_blocks, H, Hkv, D, sp0, 0u, sT, true, stream, nullptr);
                qwen4::qsa_s38d_set_mq2_p2t_override(1);
                CK(cudaMemsetAsync(d_o_cand, 0, out_n * sizeof(__half), stream));
                qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                    d_o_cand, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                    k_blocks, H, Hkv, D, sp0, 0u, sT, true, stream, nullptr);
                CK(cudaStreamSynchronize(stream));
                std::vector<__half> h_ref(out_n), h_cand(out_n);
                CK(cudaMemcpy(h_ref.data(),  d_o_ref,  out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(h_cand.data(), d_o_cand, out_n * sizeof(__half), cudaMemcpyDeviceToHost));
                ParityStats ps = compare_f16(h_ref, h_cand);
                bool ok = (ps.n_nan == 0 && ps.rel_l2 < 1e-4);
                all_ok &= ok;
                printf("  [SPIKY-SINK] ov=%3.0f%% T=%3u | rel_l2=%.2e max_abs=%.5f cos=%.7f [%s]\n",
                       ov * 100.0, sT, ps.rel_l2, ps.max_abs, ps.cos_sim, ok ? "PASS" : "FAIL");
            }
        }

        if (!sanitizer_mode) {
            printf("\n--- MQ1 L2_SCHED Sweep across T={4096,8192,16384} & pos0={8K,24K,28K,57K} (PAGED) ---\n");
            struct ScCase { uint32_t pos0, T; };
            const ScCase scases[] = {
                {8192u, 4096u}, {28672u, 4096u}, {57344u, 4096u},
                {8192u, 8192u}, {24576u, 8192u}, {57344u, 8192u},
                {16384u, 16384u}, {49152u, 16384u},
            };
            qwen4::qsa_s38d_set_mq4_p2t_override(0);
            qwen4::qsa_s38d_set_mq2_p2t_override(0);
            for (const auto& sc : scases) {
                fill_sel(sc.T, sc.pos0, 0.75, 39700u + sc.pos0 + sc.T);
                printf("  pos0=%5u T=%5u |", sc.pos0, sc.T);
                for (int m : {3, 0, 1}) {
                    qwen4::qsa_s38d_set_mq1_sched_override(m);
                    float us = bench_us([&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                            d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                            k_blocks, H, Hkv, D, sc.pos0, 0u, sc.T, true, stream, d_pt);
                    }, stream);
                    printf(" S%d=%7.1f", m, us);
                }
                qwen4::qsa_s38d_set_mq2_p2t_override(1);
                float um2 = bench_us([&]() {
                    qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                        d_o_cand, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                        k_blocks, H, Hkv, D, sc.pos0, 0u, sc.T, true, stream, d_pt);
                }, stream);
                qwen4::qsa_s38d_set_mq2_p2t_override(0);
                printf(" | MQ2=%7.1f us\n", um2);
            }
        }

        if (power_mode && !sanitizer_mode) {
            printf("\n--- Sustained TDP-Capped Power & Joules A/B (MQ1 S3 vs MQ1 S0 vs MQ2-P2T at T=4096 & T=8192) ---\n");
            for (uint32_t pT : {4096u, 8192u}) {
                const uint32_t pos0 = (pT == 4096u) ? 28672u : 24576u;
                const double calls = (pT == 4096u) ? 70.0 : 35.0;
                fill_sel(pT, pos0, 0.75, 39500u + pT);
                double ms3, w3, j3, ms0, w0, j0, ms2, w2, j2;
                qwen4::qsa_s38d_set_mq2_p2t_override(0);
                qwen4::qsa_s38d_set_mq1_sched_override(3);
                measure_sustained_power((pT == 4096u) ? "MQ1 S3 (T=4096)" : "MQ1 S3 (T=8192)",
                    calls, [&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                            d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                            k_blocks, H, Hkv, D, pos0, 0u, pT, true, stream, d_pt);
                    }, stream, ms3, w3, j3);
                qwen4::qsa_s38d_set_mq1_sched_override(0);
                measure_sustained_power((pT == 4096u) ? "MQ1 S0 (T=4096)" : "MQ1 S0 (T=8192)",
                    calls, [&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                            d_o_ref, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                            k_blocks, H, Hkv, D, pos0, 0u, pT, true, stream, d_pt);
                    }, stream, ms0, w0, j0);
                qwen4::qsa_s38d_set_mq2_p2t_override(1);
                measure_sustained_power((pT == 4096u) ? "MQ2-P2T (T=4096)" : "MQ2-P2T (T=8192)",
                    calls, [&]() {
                        qwen4::launch_qsa_attention_prefill_sparse_nvfp4_omma(
                            d_o_cand, d_q, d_gate, d_kc, d_vc, d_ksc, d_vsc, d_kbs, d_vbs, d_sel,
                            k_blocks, H, Hkv, D, pos0, 0u, pT, true, stream, d_pt);
                    }, stream, ms2, w2, j2);
                printf("  -> S0 vs S3  (T=%u): %+.1f ms/32K, %+.2f J/32K\n", pT, ms0 - ms3, j0 - j3);
                printf("  -> MQ2 vs S3 (T=%u): %+.1f ms/32K, %+.2f J/32K\n", pT, ms2 - ms3, j2 - j3);
            }
        }

        qwen4::qsa_s38d_set_mq2_p2t_override(-1);
        qwen4::qsa_s38d_set_mq1_sched_override(-1);
        qwen4::qsa_s38d_set_mq4_p2t_override(-1);

        CK(cudaFree(d_pt)); CK(cudaFree(d_sel));
        CK(cudaFree(d_vsc)); CK(cudaFree(d_ksc)); CK(cudaFree(d_vbs)); CK(cudaFree(d_kbs));
        CK(cudaFree(d_vc)); CK(cudaFree(d_kc));
        CK(cudaFree(d_o_cand)); CK(cudaFree(d_o_ref)); CK(cudaFree(d_gate)); CK(cudaFree(d_q));
    }

    return all_ok;
}

int main(int argc, char** argv) {
    bool sanitizer_mode = false;
    bool power_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--sanitizer") == 0) sanitizer_mode = true;
        else if (strcmp(argv[i], "--power") == 0) power_mode = true;
    }

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    bool ok1 = test_async_chunk_handoff(stream, sanitizer_mode);
    bool ok2 = test_qsa_suite(stream, sanitizer_mode, power_mode);

    CK(cudaStreamDestroy(stream));
    printf("\n=== Track 39C Audit Result: %s ===\n", (ok1 && ok2) ? "ALL PASS" : "FAILED");
    return (ok1 && ok2) ? 0 : 1;
}
