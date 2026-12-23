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
 * Sprint 30A Unit, Bit-Exactness, CUDA Graph Update/Replay, Sanitizer &
 * 8-Chunk x 40-Layer Prefill Dispatch Microbenchmark Suite.
 *
 * Pass `--quick` for fast compute-sanitizer memcheck runs (exercises every code path).
 */

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "models/qwen4/prefill_dispatch_opt.h"

namespace po = qwen4::prefill_opt;

#define CUDA_CHECK(expr) do {                                                            \
    cudaError_t _e = (expr);                                                             \
    if (_e != cudaSuccess) {                                                             \
        fprintf(stderr, "CUDA ERROR %s:%d: %s\n", __FILE__, __LINE__,                    \
                cudaGetErrorString(_e));                                                 \
        exit(1);                                                                         \
    }                                                                                    \
} while (0)

#define TEST_CHECK(cond, msg) do {                                                       \
    if (!(cond)) {                                                                       \
        fprintf(stderr, "TEST FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));             \
        exit(1);                                                                         \
    }                                                                                    \
} while (0)

/* ============================================================================
 * Minimal Bit-Exact Test Kernels (STACK:0 LOCAL:0 CALL.REL:0)
 * ============================================================================ */

__global__ void __launch_bounds__(256, 2) k_consume_chunk_ctrl(
    uint32_t* __restrict__ out_log,
    const int32_t* __restrict__ d_tokens,
    const po::PrefillChunkControl* __restrict__ d_ctrl)
{
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        const uint32_t c = d_ctrl->chunk_idx;
        const uint32_t T = d_ctrl->T;
        uint32_t acc = d_ctrl->pos0 ^ (T << 3) ^ (d_ctrl->is_last << 31);
        acc ^= static_cast<uint32_t>(d_tokens[0]);
        acc ^= static_cast<uint32_t>(d_tokens[T - 1u]) * 17u;
        out_log[c] = acc;
    }
}

__global__ void __launch_bounds__(256, 2) k_strip_step(
    float* __restrict__ state,
    uint32_t n,
    uint32_t layer_id,
    uint32_t step_id)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = state[i];
        const float delta = static_cast<float>(((layer_id * 13u + step_id * 7u + i) & 31u)) * 1e-4f;
        state[i] = v * 0.9995f + delta;
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

__global__ void __launch_bounds__(256, 2) k_aux_branch_step(
    float* __restrict__ aux_buf,
    uint32_t n,
    uint32_t tag)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        aux_buf[i] = aux_buf[i] + static_cast<float>((tag + i) & 15u) * 1e-3f;
    }
}

__global__ void __launch_bounds__(256, 2) k_qsa_pos_dependent(
    float* __restrict__ state,
    const float* __restrict__ aux_buf,
    uint32_t n,
    uint32_t pos0,
    uint32_t qsa_layer)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float pos_term = static_cast<float>((pos0 + qsa_layer * 17u + i) & 63u) * 1e-4f;
        state[i] = state[i] + aux_buf[i] * 0.01f + pos_term;
    }
}

/* ============================================================================
 * Test 1: PrefillControlRing Zero-Sync Multi-Chunk Staging
 * ============================================================================ */

static void test_control_ring(cudaStream_t stream) {
    constexpr uint32_t kChunkT = 4096u;
    constexpr uint32_t kChunks = 8u;

    po::PrefillControlRing ring;
    TEST_CHECK(ring.init(kChunkT), "PrefillControlRing::init failed");

    int32_t* d_tokens = nullptr;
    uint32_t* d_log = nullptr;
    CUDA_CHECK(cudaMalloc(&d_tokens, kChunkT * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_log, kChunks * sizeof(uint32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_log, 0, kChunks * sizeof(uint32_t), stream));

    std::vector<int32_t> prompt(kChunkT * kChunks);
    for (size_t i = 0; i < prompt.size(); ++i) {
        prompt[i] = static_cast<int32_t>((i * 2654435761ull) & 0x3FFFFu);
    }

    std::vector<uint32_t> expected(kChunks, 0u);
    for (uint32_t c = 0u; c < kChunks; ++c) {
        po::PrefillChunkControl ctrl{};
        ctrl.pos0 = c * kChunkT;
        ctrl.T = kChunkT;
        ctrl.chunk_idx = c;
        ctrl.sess = 0u;
        ctrl.rope_delta = 0;
        ctrl.is_last = (c + 1u == kChunks) ? 1u : 0u;

        const int32_t* src = prompt.data() + static_cast<size_t>(c) * kChunkT;
        expected[c] = ctrl.pos0 ^ (ctrl.T << 3) ^ (ctrl.is_last << 31)
                    ^ static_cast<uint32_t>(src[0])
                    ^ (static_cast<uint32_t>(src[ctrl.T - 1u]) * 17u);

        TEST_CHECK(ring.stage_chunk_async(stream, d_tokens, src, ctrl),
                   "stage_chunk_async failed");
        k_consume_chunk_ctrl<<<1, 32, 0, stream>>>(d_log, d_tokens, ring.d_ctrl);
        CUDA_CHECK(cudaGetLastError());
    }

    /* Single sync at the very end of all 8 chunks (ZERO inter-chunk syncs!) */
    CUDA_CHECK(cudaStreamSynchronize(stream));
    ring.mark_all_drained();

    std::vector<uint32_t> got(kChunks, 0u);
    CUDA_CHECK(cudaMemcpy(got.data(), d_log, kChunks * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    for (uint32_t c = 0u; c < kChunks; ++c) {
        TEST_CHECK(got[c] == expected[c], "ControlRing bit-exact mismatch");
    }

    CUDA_CHECK(cudaFree(d_log));
    CUDA_CHECK(cudaFree(d_tokens));
    ring.destroy();
    printf("[PASS] Test 1: PrefillControlRing zero-sync 8-chunk staging (bit-exact)\n");
}

/* ============================================================================
 * Test 2: 11-Segment 40-Layer Prefill Graph Cache + aux_stream Fork-Join
 * ============================================================================ */

static void test_segmented_graph_cache(cudaStream_t stream, cudaStream_t aux_stream, bool quick) {
    constexpr uint32_t kNumLayers = 40u;
    constexpr uint32_t kStateN = 1024u;
    constexpr uint32_t kChunks = 8u;
    const uint32_t gdn_steps = quick ? 2u : 8u;
    const uint32_t hc_steps  = quick ? 2u : 4u;

    float* d_state_ref = nullptr;
    float* d_aux_ref   = nullptr;
    float* d_state_opt = nullptr;
    float* d_aux_opt   = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state_ref, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux_ref,   kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_opt, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux_opt,   kStateN * sizeof(float)));

    cudaEvent_t ev_fork = nullptr, ev_join = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CUDA_CHECK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));

    /* Helper emitting one pos0-invariant segment [seg_idx] (layers between QSA windows) */
    auto emit_segment = [&](float* d_state, float* d_aux, uint32_t seg_idx, bool use_pdl) -> bool {
        const uint32_t l_begin = seg_idx * 4u;
        const uint32_t l_end   = (seg_idx < 10u) ? (l_begin + 4u) : kNumLayers;
        const dim3 grid((kStateN + 255u) / 256u);
        const dim3 block(256u);

        for (uint32_t il = l_begin; il < l_end; ++il) {
            const bool is_qsa = ((il % 4u) == 3u);
            /* HC pre-strip */
            for (uint32_t s = 0u; s < hc_steps; ++s) {
                if (po::launch_with_pdl(grid, block, 0u, stream, use_pdl,
                                        k_strip_step, d_state, kStateN, il, s) != cudaSuccess) {
                    return false;
                }
            }
            /* Multi-stream fork-join (mirrors MoE shared expert / QSA iqk aux overlap) */
            if (cudaEventRecord(ev_fork, stream) != cudaSuccess ||
                cudaStreamWaitEvent(aux_stream, ev_fork, 0u) != cudaSuccess) {
                return false;
            }
            k_aux_branch_step<<<grid, block, 0, aux_stream>>>(d_aux, kStateN, il);
            if (cudaGetLastError() != cudaSuccess) return false;

            if (!is_qsa) {
                /* GDN strip loop */
                for (uint32_t s = 0u; s < gdn_steps; ++s) {
                    if (po::launch_with_pdl(grid, block, 0u, stream, use_pdl,
                                            k_strip_step, d_state, kStateN, il, 100u + s) != cudaSuccess) {
                        return false;
                    }
                }
            }
            if (cudaEventRecord(ev_join, aux_stream) != cudaSuccess ||
                cudaStreamWaitEvent(stream, ev_join, 0u) != cudaSuccess) {
                return false;
            }
        }
        return true;
    };

    /* 1. Run Eager Reference across 8 chunks (32K) */
    CUDA_CHECK(cudaMemsetAsync(d_state_ref, 0, kStateN * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_aux_ref,   0, kStateN * sizeof(float), stream));
    for (uint32_t c = 0u; c < kChunks; ++c) {
        const uint32_t pos0 = c * 4096u;
        for (uint32_t seg = 0u; seg < 10u; ++seg) {
            TEST_CHECK(emit_segment(d_state_ref, d_aux_ref, seg, false), "ref emit failed");
            /* Eager pos0-dependent QSA window (5 kernels per QSA layer in Qwen4) */
            k_qsa_pos_dependent<<<(kStateN + 255u) / 256u, 256u, 0, stream>>>(
                d_state_ref, d_aux_ref, kStateN, pos0, seg);
            CUDA_CHECK(cudaGetLastError());
        }
        /* Final segment 10 (L39 post-QSA epilogue) */
        TEST_CHECK(emit_segment(d_state_ref, d_aux_ref, 10u, false), "ref epilogue failed");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* 2. Pre-warm 11-segment CUDA Graph Cache at engine init (warmup phase) */
    po::PrefillSegmentedGraphCache cache;
    cache.begin_warmup();
    constexpr uint32_t kFlags = po::PGF_R_BF16 | po::PGF_L39_TAIL_SKIP;
    for (uint32_t seg = 0u; seg <= 10u; ++seg) {
        const uint64_t key = po::make_prefill_graph_key(4096u, seg, 0u, kFlags, 0u);
        TEST_CHECK(cache.capture_and_register(
            key, stream, [&]() { return emit_segment(d_state_opt, d_aux_opt, seg, true); }, true),
            "Warmup segment capture failed");
    }
    cache.seal_after_warmup();
    CUDA_CHECK(cudaStreamSynchronize(stream));
    TEST_CHECK(cache.stats().warm_captures == 11ull, "Expected 11 warm captures");
    TEST_CHECK(cache.lazy_graph_captures() == 0ull, "Expected 0 lazy captures after warmup");

    /* 3. Reset state & replay 8 chunks (32K) using Pre-Warmed Segmented Graphs */
    CUDA_CHECK(cudaMemsetAsync(d_state_opt, 0, kStateN * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_aux_opt,   0, kStateN * sizeof(float), stream));
    for (uint32_t c = 0u; c < kChunks; ++c) {
        const uint32_t pos0 = c * 4096u;
        for (uint32_t seg = 0u; seg < 10u; ++seg) {
            const uint64_t key = po::make_prefill_graph_key(4096u, seg, 0u, kFlags, 0u);
            TEST_CHECK(cache.launch(key, stream), "Expected O(1) graph hit");
            k_qsa_pos_dependent<<<(kStateN + 255u) / 256u, 256u, 0, stream>>>(
                d_state_opt, d_aux_opt, kStateN, pos0, seg);
            CUDA_CHECK(cudaGetLastError());
        }
        const uint64_t epi_key = po::make_prefill_graph_key(4096u, 10u, 0u, kFlags, 0u);
        TEST_CHECK(cache.launch(epi_key, stream), "Expected O(1) epilogue graph hit");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    /* 4. Verify strict lazy_graph_captures == 0 on an un-warmed miss key */
    const uint64_t miss_key = po::make_prefill_graph_key(512u, 0u, 0u, kFlags, 0u);
    TEST_CHECK(!cache.capture_and_register(
        miss_key, stream, [&]() { return emit_segment(d_state_opt, d_aux_opt, 0u, true); }),
        "Sealed cache must reject lazy capture");
    TEST_CHECK(!cache.launch(miss_key, stream), "Un-warmed key must miss cleanly");
    TEST_CHECK(cache.lazy_graph_captures() == 0ull, "lazy_graph_captures MUST stay 0");
    TEST_CHECK(cache.stats().graph_hits == 88ull, "Expected 88 hits (8 chunks x 11 segs)");
    TEST_CHECK(cache.stats().graph_misses == 1ull, "Expected 1 clean miss");

    /* 5. Verify 0.0000 BIT-EXACT equality between Eager and Segmented Graph + Fork-Join */
    std::vector<float> h_ref(kStateN), h_opt(kStateN);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_state_ref, kStateN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_opt.data(), d_state_opt, kStateN * sizeof(float), cudaMemcpyDeviceToHost));
    double max_abs_diff = 0.0;
    for (uint32_t i = 0u; i < kStateN; ++i) {
        const double d = std::fabs(static_cast<double>(h_ref[i]) - static_cast<double>(h_opt[i]));
        if (d > max_abs_diff) max_abs_diff = d;
    }
    TEST_CHECK(std::memcmp(h_ref.data(), h_opt.data(), kStateN * sizeof(float)) == 0,
               "Segmented CUDA Graph output not bit-exact with eager");

    CUDA_CHECK(cudaEventDestroy(ev_join));
    CUDA_CHECK(cudaEventDestroy(ev_fork));
    CUDA_CHECK(cudaFree(d_aux_opt));
    CUDA_CHECK(cudaFree(d_state_opt));
    CUDA_CHECK(cudaFree(d_aux_ref));
    CUDA_CHECK(cudaFree(d_state_ref));
    printf("[PASS] Test 2: 11-Segment 40-Layer Graph + aux_stream fork-join "
           "(max_diff=%.6f, bit-exact=YES, lazy_captures=%llu, nodes=%llu)\n",
           max_abs_diff,
           static_cast<unsigned long long>(cache.lazy_graph_captures()),
           static_cast<unsigned long long>(cache.stats().total_captured_nodes));
}

/* ============================================================================
 * Test 3: In-Place cudaGraphExecUpdate Across Dynamic pos0 Chunks
 * ============================================================================ */

static void test_graph_exec_update(cudaStream_t stream) {
    constexpr uint32_t kStateN = 512u;
    float* d_state_ref = nullptr;
    float* d_state_upd = nullptr;
    float* d_aux       = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state_ref, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_state_upd, kStateN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux,       kStateN * sizeof(float)));
    CUDA_CHECK(cudaMemsetAsync(d_state_ref, 0, kStateN * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_state_upd, 0, kStateN * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_aux,       0, kStateN * sizeof(float), stream));

    po::PrefillSegmentedGraphCache cache;
    const uint64_t key = po::make_prefill_graph_key(4096u, 99u, 0u, po::PGF_R_BF16, 0u);
    auto emit_pos = [&](float* dst, uint32_t pos0) -> bool {
        k_qsa_pos_dependent<<<(kStateN + 255u) / 256u, 256u, 0, stream>>>(dst, d_aux, kStateN, pos0, 3u);
        return cudaGetLastError() == cudaSuccess;
    };

    cache.begin_warmup();
    TEST_CHECK(cache.capture_and_register(key, stream, [&]() { return emit_pos(d_state_upd, 0u); }),
               "Initial capture for update test failed");
    cache.seal_after_warmup();

    for (uint32_t c = 0u; c < 8u; ++c) {
        const uint32_t pos0 = c * 4096u;
        TEST_CHECK(emit_pos(d_state_ref, pos0), "ref emit_pos failed");
        TEST_CHECK(cache.update_exec_in_place(key, stream, [&]() { return emit_pos(d_state_upd, pos0); }),
                   "update_exec_in_place failed");
        TEST_CHECK(cache.launch(key, stream), "updated launch failed");
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref(kStateN), h_upd(kStateN);
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_state_ref, kStateN * sizeof(float), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(h_upd.data(), d_state_upd, kStateN * sizeof(float), cudaMemcpyDeviceToHost));
    TEST_CHECK(std::memcmp(h_ref.data(), h_upd.data(), kStateN * sizeof(float)) == 0,
               "cudaGraphExecUpdate output not bit-exact");
    TEST_CHECK(cache.stats().graph_updates_ok == 8ull, "Expected 8 updates ok");
    TEST_CHECK(cache.stats().graph_updates_failed == 0ull, "Expected 0 update failures");
    TEST_CHECK(cache.lazy_graph_captures() == 0ull, "Expected 0 lazy captures");

    CUDA_CHECK(cudaFree(d_aux));
    CUDA_CHECK(cudaFree(d_state_upd));
    CUDA_CHECK(cudaFree(d_state_ref));
    printf("[PASS] Test 3: cudaGraphExecUpdate in-place across 8 pos0 chunks (bit-exact, 8/8 ok)\n");
}

/* ============================================================================
 * Test 4: Canonical Tail-Tp Ladder, Warmup Shape Table & VMM Hoist Planner
 * ============================================================================ */

static void test_tail_ladder_and_vmm_planner() {
    TEST_CHECK(po::canonical_prefill_tp(7u,    4096u, true)  == 16u,   "T=7 -> 16");
    TEST_CHECK(po::canonical_prefill_tp(32u,   4096u, true)  == 32u,   "T=32 -> 32");
    TEST_CHECK(po::canonical_prefill_tp(46u,   4096u, true)  == 64u,   "T=46 -> 64 (avoids cold Tp=48)");
    TEST_CHECK(po::canonical_prefill_tp(46u,   4096u, false) == 48u,   "strict T=46 -> 48");
    TEST_CHECK(po::canonical_prefill_tp(65u,   4096u, true)  == 128u,  "T=65 -> 128");
    TEST_CHECK(po::canonical_prefill_tp(1024u, 4096u, true)  == 1024u, "T=1024 exact");
    TEST_CHECK(po::canonical_prefill_tp(4096u, 4096u, true)  == 4096u, "T=4096 exact");

    uint32_t fp8_cnt = 0u, bf16_cnt = 0u;
    const uint32_t total = po::enumerate_qwen4_prefill_warmup_shapes(
        4096u, 1024u, [&](po::PrefillLtKind k, uint32_t N, uint32_t Tp, uint32_t K) -> bool {
            TEST_CHECK(N > 0u && Tp >= 64u && Tp <= 4096u && K > 0u, "Invalid shape");
            if (k == po::LT_KIND_FP8) fp8_cnt += 1u;
            else if (k == po::LT_KIND_BF16) bf16_cnt += 1u;
            return true;
        });
    TEST_CHECK(total == 76u && fp8_cnt == 55u && bf16_cnt == 21u, "Unexpected warmup shape count");

    const auto p_upfront = po::PrefillVmmPrefetchPlan::plan_prompt(0u, 32814u, 40960u, true);
    TEST_CHECK(p_upfront.upfront_end_pos == 32814u && !p_upfront.overlap_next, "VMM upfront plan");
    const auto p_clamp = po::PrefillVmmPrefetchPlan::plan_prompt(35000u, 10000u, 40960u, true);
    TEST_CHECK(p_clamp.upfront_end_pos == 40960u, "VMM clamp plan");
    TEST_CHECK(po::PrefillVmmPrefetchPlan::next_chunk_lookahead_end(4096u, 4096u, 40960u) == 8192u,
               "VMM lookahead");

    printf("[PASS] Test 4: Tail-Tp ladder (7 buckets), Qwen4 warmup table (%u shapes: %u FP8 + %u BF16), VMM planner\n",
           total, fp8_cnt, bf16_cnt);
}

/* ============================================================================
 * Test 5: Batched Vectorized Zeroing Kernel (Aligned + Unaligned + Graph Safe)
 * ============================================================================ */

static void test_batched_zero_regions(cudaStream_t stream) {
    constexpr size_t kSlabBytes = 1024u * 1024u;
    uint8_t* d_slab = nullptr;
    CUDA_CHECK(cudaMalloc(&d_slab, kSlabBytes));
    CUDA_CHECK(cudaMemsetAsync(d_slab, 0xA5, kSlabBytes, stream));

    /* 20 mixed regions: 128B, 512B, unaligned 137B, 4096B, 65536B, etc. */
    struct Spec { size_t off; size_t len; };
    const Spec specs[] = {
        { 0u,       128u   },
        { 256u,     512u   },
        { 1027u,    137u   }, /* unaligned base + odd length */
        { 2048u,    19u    }, /* aligned base + 3B tail */
        { 4096u,    4096u  },
        { 16384u,   65536u },
        { 131072u,  262144u},
        { 524288u,  128u   },
        { 524544u,  512u   },
        { 525312u,  376832u},
    };
    po::BatchedZeroPlan plan{};
    for (const auto& sp : specs) {
        TEST_CHECK(plan.add(d_slab + sp.off, sp.len), "BatchedZeroPlan::add failed");
    }

    /* Test inside a captured CUDA Graph + PDL */
    po::PrefillSegmentedGraphCache cache;
    const uint64_t key = po::make_prefill_graph_key(4096u, 200u, 0u, po::PGF_NONE, 0u);
    cache.begin_warmup();
    TEST_CHECK(cache.capture_and_register(
        key, stream, [&]() { return po::launch_batched_zero_regions(plan, stream, true); }),
        "Batched zero graph capture failed");
    cache.seal_after_warmup();

    TEST_CHECK(cache.launch(key, stream), "Batched zero graph launch failed");
    CUDA_CHECK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> h_slab(kSlabBytes);
    CUDA_CHECK(cudaMemcpy(h_slab.data(), d_slab, kSlabBytes, cudaMemcpyDeviceToHost));
    std::vector<uint8_t> expect_zero(kSlabBytes, 0u);
    for (const auto& sp : specs) {
        for (size_t i = 0; i < sp.len; ++i) expect_zero[sp.off + i] = 1u;
    }
    for (size_t i = 0; i < kSlabBytes; ++i) {
        const uint8_t want = expect_zero[i] ? 0x00u : 0xA5u;
        TEST_CHECK(h_slab[i] == want, "BatchedZeroRegion byte mismatch or OOB clobber");
    }

    CUDA_CHECK(cudaFree(d_slab));
    printf("[PASS] Test 5: k_batched_zero_regions (10 mixed aligned/unaligned regions, PDL + Graph, 0 OOB)\n");
}

/* ============================================================================
 * Benchmark: 8-Chunk x 40-Layer Prefill Dispatch Overhead (Before vs After)
 * Matches exact warm_32k nsys launch topology: 35,704 launches across 8 chunks!
 * ============================================================================ */

static void bench_32k_dispatch(cudaStream_t stream, bool quick) {
    constexpr uint32_t kChunks = 8u;
    /* Exact warm_32k T=4096 chunk launch counts from nsys:
     *   - 10 pos0-invariant segments x 441 kernels = 4,410 kernels
     *   - 10 QSA pos0-dependent windows x 5 kernels = 50 kernels
     *   - Total = 4,460 kernels/chunk x 8 chunks = 35,680 launches (vs 35,704 in nsys)
     */
    const uint32_t seg_kernels = quick ? 20u : 441u;
    const uint32_t qsa_kernels = 5u;
    const uint32_t kN = 1024u;
    const uint32_t total_launches = kChunks * (10u * seg_kernels + 10u * qsa_kernels);

    float* d_state = nullptr;
    float* d_aux   = nullptr;
    int32_t* d_tok = nullptr;
    CUDA_CHECK(cudaMalloc(&d_state, kN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_aux,   kN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_tok,   4096u * sizeof(int32_t)));
    CUDA_CHECK(cudaMemsetAsync(d_state, 0, kN * sizeof(float), stream));
    CUDA_CHECK(cudaMemsetAsync(d_aux,   0, kN * sizeof(float), stream));

    std::vector<int32_t> h_tok(4096u, 42);
    po::PrefillControlRing ring;
    TEST_CHECK(ring.init(4096u), "ring.init failed");

    auto emit_seg = [&](uint32_t seg, bool pdl) -> bool {
        const dim3 grid((kN + 255u) / 256u);
        const dim3 block(256u);
        for (uint32_t k = 0u; k < seg_kernels; ++k) {
            if (po::launch_with_pdl(grid, block, 0u, stream, pdl,
                                    k_strip_step, d_state, kN, seg, k) != cudaSuccess) {
                return false;
            }
        }
        return true;
    };
    auto emit_qsa = [&](uint32_t seg, uint32_t pos0) {
        for (uint32_t k = 0u; k < qsa_kernels; ++k) {
            k_qsa_pos_dependent<<<(kN + 255u) / 256u, 256u, 0, stream>>>(
                d_state, d_aux, kN, pos0, seg * 5u + k);
        }
    };

    /* Pre-warm Graph Cache (both non-PDL and PDL) */
    po::PrefillSegmentedGraphCache cache_graph;
    po::PrefillSegmentedGraphCache cache_graph_pdl;
    cache_graph.begin_warmup();
    cache_graph_pdl.begin_warmup();
    for (uint32_t seg = 0u; seg < 10u; ++seg) {
        const uint64_t key = po::make_prefill_graph_key(4096u, seg, 0u, po::PGF_R_BF16, 0u);
        TEST_CHECK(cache_graph.capture_and_register(key, stream, [&]() { return emit_seg(seg, false); }),
                   "bench graph capture failed");
        TEST_CHECK(cache_graph_pdl.capture_and_register(key, stream, [&]() { return emit_seg(seg, true); }),
                   "bench graph+pdl capture failed");
    }
    cache_graph.seal_after_warmup();
    cache_graph_pdl.seal_after_warmup();
    CUDA_CHECK(cudaStreamSynchronize(stream));

    cudaEvent_t e0, e1;
    CUDA_CHECK(cudaEventCreate(&e0));
    CUDA_CHECK(cudaEventCreate(&e1));

    auto run_eager = [&]() {
        for (uint32_t c = 0u; c < kChunks; ++c) {
            CUDA_CHECK(cudaMemcpyAsync(d_tok, h_tok.data(), 4096u * sizeof(int32_t),
                                       cudaMemcpyHostToDevice, stream));
            for (uint32_t seg = 0u; seg < 10u; ++seg) {
                TEST_CHECK(emit_seg(seg, false), "eager emit failed");
                emit_qsa(seg, c * 4096u);
            }
            /* Mirrors legacy qwen4_engine.cu:13362 per-chunk cudaStreamSynchronize */
            CUDA_CHECK(cudaStreamSynchronize(stream));
        }
    };

    auto run_opt = [&](po::PrefillSegmentedGraphCache& cobj) {
        for (uint32_t c = 0u; c < kChunks; ++c) {
            po::PrefillChunkControl ctrl{};
            ctrl.pos0 = c * 4096u;
            ctrl.T = 4096u;
            ctrl.chunk_idx = c;
            ctrl.is_last = (c + 1u == kChunks) ? 1u : 0u;
            TEST_CHECK(ring.stage_chunk_async(stream, d_tok, h_tok.data(), ctrl), "stage failed");
            for (uint32_t seg = 0u; seg < 10u; ++seg) {
                const uint64_t key = po::make_prefill_graph_key(4096u, seg, 0u, po::PGF_R_BF16, 0u);
                TEST_CHECK(cobj.launch(key, stream), "graph hit failed");
                emit_qsa(seg, ctrl.pos0);
            }
        }
        /* Single sync at end of final chunk */
        CUDA_CHECK(cudaStreamSynchronize(stream));
        ring.mark_all_drained();
    };

    /* Warmup pass */
    run_eager();
    run_opt(cache_graph);
    run_opt(cache_graph_pdl);

    const int iters = quick ? 1 : 3;
    auto time_fn = [&](auto&& fn) -> float {
        CUDA_CHECK(cudaEventRecord(e0, stream));
        for (int it = 0; it < iters; ++it) fn();
        CUDA_CHECK(cudaEventRecord(e1, stream));
        CUDA_CHECK(cudaEventSynchronize(e1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, e0, e1));
        return ms / static_cast<float>(iters);
    };

    const float ms_eager = time_fn(run_eager);
    const float ms_graph = time_fn([&]() { run_opt(cache_graph); });
    const float ms_pdl   = time_fn([&]() { run_opt(cache_graph_pdl); });

    printf("\n=== 8-Chunk x 40-Layer (32K) Dispatch Microbench (%u launches) ===\n", total_launches);
    printf("  BEFORE (Eager + per-chunk sync)          : %7.3f ms (%.3f us/launch)\n",
           ms_eager, (ms_eager * 1000.0f) / total_launches);
    printf("  AFTER  (11-Seg Graph + ControlRing)      : %7.3f ms (%.3f us/launch) | saved = %6.3f ms (%.2fx)\n",
           ms_graph, (ms_graph * 1000.0f) / total_launches, ms_eager - ms_graph, ms_eager / ms_graph);
    printf("  AFTER  (11-Seg Graph + PDL + ControlRing): %7.3f ms (%.3f us/launch) | saved = %6.3f ms (%.2fx)\n",
           ms_pdl, (ms_pdl * 1000.0f) / total_launches, ms_eager - ms_pdl, ms_eager / ms_pdl);
    printf("  lazy_graph_captures: graph=%llu, graph+pdl=%llu\n",
           static_cast<unsigned long long>(cache_graph.lazy_graph_captures()),
           static_cast<unsigned long long>(cache_graph_pdl.lazy_graph_captures()));

    TEST_CHECK(cache_graph.lazy_graph_captures() == 0ull, "Bench graph lazy_captures != 0");
    TEST_CHECK(cache_graph_pdl.lazy_graph_captures() == 0ull, "Bench pdl lazy_captures != 0");

    CUDA_CHECK(cudaEventDestroy(e1));
    CUDA_CHECK(cudaEventDestroy(e0));
    ring.destroy();
    CUDA_CHECK(cudaFree(d_tok));
    CUDA_CHECK(cudaFree(d_aux));
    CUDA_CHECK(cudaFree(d_state));
}

int main(int argc, char** argv) {
    bool quick = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--quick") == 0) quick = true;
    }

    cudaStream_t stream = nullptr, aux_stream = nullptr;
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&aux_stream, cudaStreamNonBlocking));

    test_control_ring(stream);
    test_segmented_graph_cache(stream, aux_stream, quick);
    test_graph_exec_update(stream);
    test_tail_ladder_and_vmm_planner();
    test_batched_zero_regions(stream);
    bench_32k_dispatch(stream, quick);

    CUDA_CHECK(cudaStreamDestroy(aux_stream));
    CUDA_CHECK(cudaStreamDestroy(stream));
    printf("\nALL SPRINT 30A DISPATCH TESTS PASSED!\n");
    return 0;
}
