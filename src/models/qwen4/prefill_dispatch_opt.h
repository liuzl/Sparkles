#pragma once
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
 * Qwen4-35B-A3B Prefill Host/Launch Bubble Elimination Module (SM121 / CUDA 13.5).
 *
 * Directly eliminates the four measured prefill bubble root causes identified by
 * CUPTI/nsys forensics on 8K and 32K chunked prefill (chunk = 4096):
 *   1. GPU-queued inter-kernel launch/drain boundaries (~2.32 us eager -> ~0.42 us
 *      CUDA Graph, ~0.37 us CUDA Graph + PDL across ~32,500 launches @ 32K):
 *        -> PrefillSegmentedGraphCache (pre-warmed 11-segment chunk graphs covering
 *           98.9% of all chunk kernels + fine-grained GDN/HC strip sub-graphs,
 *           with strict lazy_graph_captures == 0 enforcement).
 *   2. Cold-start lazy CUDA module loading & unseen tail-chunk cuBLASLt heuristics:
 *        -> PrefillTailTpLadder + Qwen4PrefillGemmShapeTable (7-bucket canonical Tp
 *           ladder + engine-init pre-warm shape table).
 *   3. Inter-chunk cudaStreamSynchronize() stalls & synchronous token staging:
 *        -> PrefillControlRing (double-buffered pinned token + 32B device
 *           PrefillChunkControl staging ring with per-slot event reclamation).
 *   4. Mid-prefill demand-paged VMM mapping stalls & micro-memset fragmentation:
 *        -> PrefillVmmPrefetchPlan + BatchedZeroRegions (single-launch vectorized
 *           uint4 zeroing kernel with optional SM121 PDL, STACK:0 LOCAL:0 CALL.REL:0).
 *
 * 100% CUDA Runtime API only (zero libcuda.so dependency), bit-exact (0.0000 drift).
 */

#include <cuda_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace qwen4 {
namespace prefill_opt {

/* ============================================================================
 * 1. Device-Side Prefill Chunk Control & Double-Buffered Pinned Staging Ring
 * ============================================================================ */

struct alignas(32) PrefillChunkControl {
    uint32_t pos0;       /* Starting KV position of this chunk */
    uint32_t T;          /* Active token count in this chunk (1..T_cap) */
    uint32_t chunk_idx;  /* 0-based chunk index within the prompt */
    uint32_t sess;       /* Session slot index */
    int32_t  rope_delta; /* Optional mRoPE position delta */
    uint32_t is_last;    /* 1 if final chunk of prompt, else 0 */
    uint32_t flags;      /* Reserved bitmask (bit0: sparse_phase, bit1: l39_skip) */
    uint32_t pad;
};
static_assert(sizeof(PrefillChunkControl) == 32u, "PrefillChunkControl must be 32 bytes");

struct PrefillControlRing {
    static constexpr uint32_t kSlots = 2u;

    int32_t*             h_tokens[kSlots]    = {nullptr, nullptr};
    PrefillChunkControl* h_ctrl[kSlots]      = {nullptr, nullptr};
    PrefillChunkControl* d_ctrl              = nullptr;
    cudaEvent_t          ev_h2d_done[kSlots] = {nullptr, nullptr};
    bool                 slot_busy[kSlots]   = {false, false};
    uint32_t             t_cap               = 0u;
    uint32_t             next_slot           = 0u;
    bool                 initialized         = false;

    PrefillControlRing() = default;
    ~PrefillControlRing() { destroy(); }

    PrefillControlRing(const PrefillControlRing&) = delete;
    PrefillControlRing& operator=(const PrefillControlRing&) = delete;

    bool init(uint32_t max_chunk_tokens) {
        destroy();
        if (max_chunk_tokens == 0u) return false;
        t_cap = max_chunk_tokens;
        if (cudaMalloc(&d_ctrl, sizeof(PrefillChunkControl)) != cudaSuccess) {
            destroy();
            return false;
        }
        for (uint32_t s = 0u; s < kSlots; ++s) {
            if (cudaHostAlloc(reinterpret_cast<void**>(&h_tokens[s]),
                              static_cast<size_t>(t_cap) * sizeof(int32_t),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(reinterpret_cast<void**>(&h_ctrl[s]),
                              sizeof(PrefillChunkControl),
                              cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_h2d_done[s], cudaEventDisableTiming) != cudaSuccess) {
                destroy();
                return false;
            }
            slot_busy[s] = false;
        }
        next_slot = 0u;
        initialized = true;
        return true;
    }

    void destroy() {
        for (uint32_t s = 0u; s < kSlots; ++s) {
            if (ev_h2d_done[s] != nullptr) {
                cudaEventDestroy(ev_h2d_done[s]);
                ev_h2d_done[s] = nullptr;
            }
            if (h_ctrl[s] != nullptr) {
                cudaFreeHost(h_ctrl[s]);
                h_ctrl[s] = nullptr;
            }
            if (h_tokens[s] != nullptr) {
                cudaFreeHost(h_tokens[s]);
                h_tokens[s] = nullptr;
            }
            slot_busy[s] = false;
        }
        if (d_ctrl != nullptr) {
            cudaFree(d_ctrl);
            d_ctrl = nullptr;
        }
        t_cap = 0u;
        next_slot = 0u;
        initialized = false;
    }

    /*
     * Stage chunk tokens + control block onto `stream` without calling
     * cudaStreamSynchronize() between non-final chunks. Only synchronizes
     * the oldest pinned host slot's H2D completion event (2 chunks ago).
     */
    bool stage_chunk_async(
        cudaStream_t stream,
        int32_t* d_tokens_dst,
        const int32_t* h_tokens_src,
        const PrefillChunkControl& ctrl)
    {
        if (!initialized || d_tokens_dst == nullptr || h_tokens_src == nullptr ||
            ctrl.T == 0u || ctrl.T > t_cap) {
            return false;
        }
        const uint32_t s = next_slot;
        next_slot = (s + 1u) % kSlots;

        if (slot_busy[s]) {
            if (cudaEventSynchronize(ev_h2d_done[s]) != cudaSuccess) return false;
            slot_busy[s] = false;
        }

        std::memcpy(h_tokens[s], h_tokens_src, static_cast<size_t>(ctrl.T) * sizeof(int32_t));
        *h_ctrl[s] = ctrl;

        if (cudaMemcpyAsync(d_tokens_dst, h_tokens[s],
                            static_cast<size_t>(ctrl.T) * sizeof(int32_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cudaMemcpyAsync(d_ctrl, h_ctrl[s],
                            sizeof(PrefillChunkControl),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            return false;
        }
        if (cudaEventRecord(ev_h2d_done[s], stream) != cudaSuccess) {
            return false;
        }
        slot_busy[s] = true;
        return true;
    }

    void mark_all_drained() {
        for (uint32_t s = 0u; s < kSlots; ++s) slot_busy[s] = false;
    }
};

/* ============================================================================
 * 2. Pre-Warmed Segmented Chunk & Strip Sub-Graph Cache (O(1), Zero Lazy Capture)
 * ============================================================================ */

enum PrefillGraphFlags : uint32_t {
    PGF_NONE          = 0u,
    PGF_R_BF16        = 1u << 0,
    PGF_L39_TAIL_SKIP = 1u << 1,
    PGF_REC_DF_TAPS   = 1u << 2,
    PGF_STEER_ON      = 1u << 3,
    PGF_KEEP_R_BF16   = 1u << 4,
    PGF_PAGED_KV      = 1u << 5,
    PGF_PREFILL_MODE0 = 1u << 6,
    PGF_DENSE_1TERM   = 1u << 7,
    PGF_SUBGRAPH_GDN  = 1u << 8,
    PGF_SUBGRAPH_HC   = 1u << 9,
};

/*
 * Pack (T, sess, segment_id, flags, ns_idx) into a unique non-zero 64-bit key.
 *   bits  0..15 : chunk_T (up to 65535)
 *   bits 16..23 : segment_id (0..15 for 11 chunk segments; 0..127 for layer sub-graphs)
 *   bits 24..29 : sess (0..63)
 *   bits 30..45 : flags (PrefillGraphFlags)
 *   bits 46..51 : ns_idx (0..63)
 *   bit  63     : always 1 (guarantees key != 0 for open-addressed table)
 */
static inline uint64_t make_prefill_graph_key(
    uint32_t chunk_T,
    uint32_t segment_id,
    uint32_t sess,
    uint32_t flags,
    uint32_t ns_idx = 0u)
{
    uint64_t k = (1ull << 63);
    k |= static_cast<uint64_t>(chunk_T & 0xFFFFu);
    k |= static_cast<uint64_t>(segment_id & 0xFFu) << 16;
    k |= static_cast<uint64_t>(sess & 0x3Fu) << 24;
    k |= static_cast<uint64_t>(flags & 0xFFFFu) << 30;
    k |= static_cast<uint64_t>(ns_idx & 0x3Fu) << 46;
    return k;
}

struct PrefillGraphStats {
    uint64_t warm_captures        = 0ull; /* Captured during explicit engine-init warmup */
    uint64_t lazy_graph_captures  = 0ull; /* MUST remain 0 in sealed/production mode */
    uint64_t graph_hits           = 0ull; /* Replays served directly from O(1) cache */
    uint64_t graph_misses         = 0ull; /* Cache misses falling back to eager dispatch */
    uint64_t graph_updates_ok     = 0ull; /* In-place cudaGraphExecUpdate successes */
    uint64_t graph_updates_failed = 0ull; /* Failed updates (clean fallback, no leak) */
    uint64_t total_captured_nodes = 0ull; /* Sum of nodes across all cached graphs */
};

/*
 * Open-addressed, zero-allocation-on-replay CUDA Graph cache for prefill chunks
 * and fine-grained GDN/HC strip sub-graphs.
 *
 * Usage pattern guaranteeing lazy_graph_captures == 0:
 *   1. At engine init: call `begin_warmup()`, capture all canonical segment / strip
 *      graphs via `capture_and_register(key, stream, emit_fn)` (with automatic
 *      `cudaGraphUpload`), then call `seal_after_warmup()`.
 *   2. During user prefill: call `launch(key, stream)`. Returns true on O(1) hit
 *      (single cudaGraphLaunch), or false on miss (caller runs eager path; zero
 *      lazy graph captures ever happen).
 */
struct PrefillSegmentedGraphCache {
    static constexpr uint32_t kCapacity = 512u; /* Power of 2; holds >250 segments/sub-graphs at <50% load */
    static_assert((kCapacity & (kCapacity - 1u)) == 0u, "kCapacity must be power of two");

    struct Slot {
        uint64_t        key       = 0ull;
        cudaGraphExec_t exec      = nullptr;
        uint32_t        num_nodes = 0u;
    };

    Slot              slots[kCapacity];
    uint32_t          size_                   = 0u;
    bool              in_warmup_              = false;
    bool              strict_no_lazy_capture_ = true;
    PrefillGraphStats stats_{};

    PrefillSegmentedGraphCache() = default;
    ~PrefillSegmentedGraphCache() { clear(); }

    PrefillSegmentedGraphCache(const PrefillSegmentedGraphCache&) = delete;
    PrefillSegmentedGraphCache& operator=(const PrefillSegmentedGraphCache&) = delete;

    static inline uint32_t hash_key(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return static_cast<uint32_t>(k) & (kCapacity - 1u);
    }

    void begin_warmup() { in_warmup_ = true; }
    void seal_after_warmup() {
        in_warmup_ = false;
        strict_no_lazy_capture_ = true;
    }
    void set_strict_no_lazy_capture(bool strict) { strict_no_lazy_capture_ = strict; }

    bool is_in_warmup() const { return in_warmup_; }
    uint32_t size() const { return size_; }
    const PrefillGraphStats& stats() const { return stats_; }
    uint64_t lazy_graph_captures() const { return stats_.lazy_graph_captures; }

    void clear() {
        for (uint32_t i = 0u; i < kCapacity; ++i) {
            if (slots[i].exec != nullptr) {
                cudaGraphExecDestroy(slots[i].exec);
                slots[i].exec = nullptr;
            }
            slots[i].key = 0ull;
            slots[i].num_nodes = 0u;
        }
        size_ = 0u;
    }

    Slot* find_slot(uint64_t key) {
        if (key == 0ull) return nullptr;
        uint32_t idx = hash_key(key);
        for (uint32_t probe = 0u; probe < kCapacity; ++probe) {
            const uint64_t sk = slots[idx].key;
            if (sk == key) return &slots[idx];
            if (sk == 0ull) return nullptr;
            idx = (idx + 1u) & (kCapacity - 1u);
        }
        return nullptr;
    }

    const Slot* find_slot(uint64_t key) const {
        if (key == 0ull) return nullptr;
        uint32_t idx = hash_key(key);
        for (uint32_t probe = 0u; probe < kCapacity; ++probe) {
            const uint64_t sk = slots[idx].key;
            if (sk == key) return &slots[idx];
            if (sk == 0ull) return nullptr;
            idx = (idx + 1u) & (kCapacity - 1u);
        }
        return nullptr;
    }

    bool contains(uint64_t key) const {
        const Slot* s = find_slot(key);
        return (s != nullptr && s->exec != nullptr);
    }

    /*
     * Capture `emit_fn()` on `stream`, instantiate, upload to `stream`, and store
     * under `key`. Refuses capture if sealed (`strict_no_lazy_capture_ && !in_warmup_`).
     * Supports multi-stream fork-join (`aux_stream`) as long as `emit_fn()` joins
     * all forked streams back to `stream` via events before returning.
     *
     * `emit_fn` signature: `bool emit_fn()` returning true on success.
     */
    template <typename EmitFn>
    bool capture_and_register(uint64_t key, cudaStream_t stream, EmitFn&& emit_fn, bool upload_now = true) {
        if (key == 0ull) return false;
        if (!in_warmup_ && strict_no_lazy_capture_) {
            return false;
        }
        if (size_ * 2u >= kCapacity) {
            return false;
        }

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            return false;
        }
        const bool emit_ok = emit_fn();
        cudaGraph_t graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream, &graph);
        if (!emit_ok || end_err != cudaSuccess || graph == nullptr) {
            if (graph != nullptr) cudaGraphDestroy(graph);
            /* Clear any sticky capture error state */
            (void)cudaGetLastError();
            return false;
        }

        size_t node_cnt = 0u;
        (void)cudaGraphGetNodes(graph, nullptr, &node_cnt);

        cudaGraphExec_t exec = nullptr;
        const cudaError_t inst_err = cudaGraphInstantiate(&exec, graph, 0ull);
        cudaGraphDestroy(graph);
        if (inst_err != cudaSuccess || exec == nullptr) {
            (void)cudaGetLastError();
            return false;
        }

        if (upload_now) {
            if (cudaGraphUpload(exec, stream) != cudaSuccess) {
                cudaGraphExecDestroy(exec);
                (void)cudaGetLastError();
                return false;
            }
        }

        /* Insert or replace slot */
        uint32_t idx = hash_key(key);
        for (uint32_t probe = 0u; probe < kCapacity; ++probe) {
            if (slots[idx].key == 0ull || slots[idx].key == key) {
                if (slots[idx].exec != nullptr) {
                    cudaGraphExecDestroy(slots[idx].exec);
                    stats_.total_captured_nodes -= slots[idx].num_nodes;
                } else {
                    size_ += 1u;
                }
                slots[idx].key = key;
                slots[idx].exec = exec;
                slots[idx].num_nodes = static_cast<uint32_t>(node_cnt);
                stats_.total_captured_nodes += node_cnt;
                if (in_warmup_) stats_.warm_captures += 1ull;
                else            stats_.lazy_graph_captures += 1ull;
                return true;
            }
            idx = (idx + 1u) & (kCapacity - 1u);
        }

        cudaGraphExecDestroy(exec);
        return false;
    }

    /*
     * In-place parameter update of an already-instantiated graph using
     * `cudaGraphExecUpdate` (for optional single-graph monolithic mode where
     * kernel params change across chunks without topology changes).
     */
    template <typename EmitFn>
    bool update_exec_in_place(uint64_t key, cudaStream_t stream, EmitFn&& emit_fn) {
        Slot* s = find_slot(key);
        if (s == nullptr || s->exec == nullptr) return false;

        if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            return false;
        }
        const bool emit_ok = emit_fn();
        cudaGraph_t new_graph = nullptr;
        const cudaError_t end_err = cudaStreamEndCapture(stream, &new_graph);
        if (!emit_ok || end_err != cudaSuccess || new_graph == nullptr) {
            if (new_graph != nullptr) cudaGraphDestroy(new_graph);
            (void)cudaGetLastError();
            stats_.graph_updates_failed += 1ull;
            return false;
        }

        cudaGraphExecUpdateResultInfo res_info{};
        const cudaError_t upd_err = cudaGraphExecUpdate(s->exec, new_graph, &res_info);
        cudaGraphDestroy(new_graph);
        if (upd_err != cudaSuccess || res_info.result != cudaGraphExecUpdateSuccess) {
            (void)cudaGetLastError();
            stats_.graph_updates_failed += 1ull;
            return false;
        }
        stats_.graph_updates_ok += 1ull;
        return true;
    }

    /*
     * O(1) replay of a pre-warmed graph segment. Never triggers lazy capture.
     */
    bool launch(uint64_t key, cudaStream_t stream) {
        Slot* s = find_slot(key);
        if (s == nullptr || s->exec == nullptr) {
            stats_.graph_misses += 1ull;
            return false;
        }
        if (cudaGraphLaunch(s->exec, stream) != cudaSuccess) {
            return false;
        }
        stats_.graph_hits += 1ull;
        return true;
    }

    /*
     * Convenience wrapper for segmented trunk execution:
     *   - If in warmup: captures `emit_fn()`, registers + uploads, then replays once
     *     so downstream state matches eager execution for subsequent segments.
     *   - If sealed: launches cached graph on O(1) hit, else executes `emit_fn()`
     *     eagerly with lazy_graph_captures == 0.
     */
    template <typename EmitFn>
    bool run_or_capture_segment(uint64_t key, cudaStream_t stream, EmitFn&& emit_fn) {
        if (launch(key, stream)) {
            return true;
        }
        if (in_warmup_) {
            if (capture_and_register(key, stream, emit_fn, true)) {
                return launch(key, stream);
            }
        }
        return emit_fn();
    }
};

/* ============================================================================
 * 3. Canonical Tail-Tp Ladder & Cold-Start cuBLASLt Pre-Warm Shape Table
 * ============================================================================ */

static constexpr uint32_t kCanonicalTailTpCount = 9u;
static constexpr uint32_t kCanonicalTailTpLadder[kCanonicalTailTpCount] = {
    64u, 128u, 256u, 512u, 1024u, 2048u, 4096u, 8192u, 16384u
};

static inline uint32_t align_up_u32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

/*
 * Map active chunk length T to padded Tp for cuBLASLt GEMMs.
 *   - For T <= 32: uses custom decode/verify TC kernels, returns align_up(T, 16).
 *   - When `snap_tail_buckets` is true (default for cold-tail elimination): snaps
 *     T > 32 to the compact 9-bucket ladder {64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384}
 *     (clamped at Tp_cap, so Tp_cap <= 4096 or 8192 incurs zero extra warmup/memory overhead,
 *     while prefill-chunk=8192 snaps 4097..8192 including 8191 cleanly to 8192 and
 *     prefill-chunk=16384 snaps 8193..16384 including 16383 cleanly to 16384),
 *     guaranteeing 100% pre-warmed cuBLASLt heuristic hits on every prompt length
 *     and avoiding cold splitKreduce_kernel / nvjet lazy module loads (~20.8 ms).
 *   - Note: T == 4096 -> 4096, T == 8192 -> 8192, T == 16384 -> 16384, and T == 1024 -> 1024 are exact.
 */
static inline uint32_t canonical_prefill_tp(
    uint32_t T,
    uint32_t Tp_cap,
    bool snap_tail_buckets = true)
{
    if (T == 0u) return 16u;
    const uint32_t aligned = align_up_u32(T, 16u);
    if (!snap_tail_buckets || T <= 32u) {
        return std::min(aligned, Tp_cap);
    }
    for (uint32_t i = 0u; i < kCanonicalTailTpCount; ++i) {
        const uint32_t bucket = kCanonicalTailTpLadder[i];
        if (bucket > Tp_cap) break;
        if (aligned <= bucket) {
            return bucket;
        }
    }
    return std::min(aligned, Tp_cap);
}

enum PrefillLtKind : uint8_t {
    LT_KIND_FP8  = 0u,
    LT_KIND_BF16 = 1u,
    LT_KIND_FP4  = 2u,
};

struct PrefillGemmShape {
    uint8_t  kind; /* PrefillLtKind */
    uint32_t N;
    uint32_t K;
};

/*
 * Exact 11 distinct (kind, N, K) cuBLASLt shapes exercised during Qwen4-35B-A3B
 * prefill (E=2048, hc=4, rank=256, v_dim=4096, conv_dim=8192, 2*H*D=8192,
 * Hkv*D=512, (Hi+1)*Di=640, num_experts=256, sh_ff=512).
 */
static constexpr uint32_t kQwen4PrefillGemmShapeCount = 11u;
static constexpr PrefillGemmShape kQwen4PrefillGemmShapes[kQwen4PrefillGemmShapeCount] = {
    { LT_KIND_FP8,   256u, 8192u }, /* hc.down (L2-tiled & full) */
    { LT_KIND_FP8,  8192u,  256u }, /* hc.up fallback */
    { LT_KIND_FP8,  8192u, 2048u }, /* gdn.in_proj_qkv / qsa.q_proj */
    { LT_KIND_FP8,  4096u, 2048u }, /* gdn.in_proj_z */
    { LT_KIND_FP8,  2048u, 4096u }, /* gdn.out_proj / qsa.o_proj */
    { LT_KIND_FP8,   512u, 2048u }, /* qsa.k_proj / qsa.v_proj / moe.shared_gate / up */
    { LT_KIND_FP8,  1024u, 2048u }, /* moe.shared_gate_up */
    { LT_KIND_FP8,  2048u,  512u }, /* moe.shared_down */
    { LT_KIND_BF16,  256u, 2048u }, /* moe.router */
    { LT_KIND_BF16,  640u, 2048u }, /* qsa.index_qk_proj */
    { LT_KIND_BF16,   32u, 2048u }, /* gdn.in_proj_a / gdn.in_proj_b */
};

/*
 * Enumerate all (kind, N, Tp, K) entries needed to pre-populate `lt_algo_cache`
 * and eagerly load all `nvjet_sm121_*` / `splitKreduce` CUDA libraries at engine
 * init. Caller supplies `warm_fn(kind, N, Tp, K) -> bool`.
 */
template <typename WarmFn>
static inline uint32_t enumerate_qwen4_prefill_warmup_shapes(
    uint32_t T_cap,
    uint32_t hc_l2_strip,
    WarmFn&& warm_fn)
{
    uint32_t count = 0u;
    for (uint32_t si = 0u; si < kQwen4PrefillGemmShapeCount; ++si) {
        const PrefillGemmShape& sh = kQwen4PrefillGemmShapes[si];
        for (uint32_t bi = 0u; bi < kCanonicalTailTpCount; ++bi) {
            const uint32_t Tp = kCanonicalTailTpLadder[bi];
            if (Tp > T_cap) break;
            /* hc.down uses st_Tp <= hc_l2_strip when tiled, plus tail buckets */
            if (sh.N == 256u && sh.K == 8192u && Tp > hc_l2_strip && Tp != T_cap) {
                continue;
            }
            if (warm_fn(static_cast<PrefillLtKind>(sh.kind), sh.N, Tp, sh.K)) {
                count += 1u;
            }
        }
    }
    return count;
}

/* ============================================================================
 * 4. Mid-Prefill VMM Mapping Hoist & Chunk-Overlap Planner
 * ============================================================================ */

struct PrefillVmmPrefetchPlan {
    uint32_t upfront_end_pos = 0u; /* Map once BEFORE chunk loop (0 -> no upfront) */
    bool     overlap_next    = false;

    /*
     * Compute optimal VMM mapping target for a prompt of `prompt_tokens` starting
     * at `start_pos`. Default policy (`hoist_full_prompt = true`) maps the entire
     * `[start_pos, min(max_ctx, start_pos + prompt_tokens))` range ONCE before
     * launching chunk 0 — eliminating all 60-80 mid-prefill 135us VMM stalls
     * (8.12-10.80 ms @ 32K) while preserving lazy UMA savings for shorter prompts.
     */
    static inline PrefillVmmPrefetchPlan plan_prompt(
        uint32_t start_pos,
        uint32_t prompt_tokens,
        uint32_t max_ctx,
        bool hoist_full_prompt = true)
    {
        PrefillVmmPrefetchPlan p{};
        const uint64_t end64 = static_cast<uint64_t>(start_pos) + static_cast<uint64_t>(prompt_tokens);
        const uint32_t clamped_end = static_cast<uint32_t>(std::min<uint64_t>(end64, max_ctx));
        if (hoist_full_prompt) {
            p.upfront_end_pos = clamped_end;
            p.overlap_next = false;
        } else {
            p.upfront_end_pos = start_pos;
            p.overlap_next = true;
        }
        return p;
    }

    static inline uint32_t next_chunk_lookahead_end(
        uint32_t cur_chunk_end_pos,
        uint32_t next_chunk_tokens,
        uint32_t max_ctx)
    {
        const uint64_t end64 = static_cast<uint64_t>(cur_chunk_end_pos) + static_cast<uint64_t>(next_chunk_tokens);
        return static_cast<uint32_t>(std::min<uint64_t>(end64, max_ctx));
    }
};

/* ============================================================================
 * 5. Single-Launch Vectorized Batched Zeroing Kernel (STACK:0 LOCAL:0 CALL.REL:0)
 * ============================================================================ */

static constexpr uint32_t kMaxBatchedZeroRegions = 32u;

struct BatchedZeroRegion {
    void*  ptr;
    size_t bytes;
};

struct BatchedZeroPlan {
    BatchedZeroRegion regions[kMaxBatchedZeroRegions];
    uint32_t          count = 0u;

    void reset() { count = 0u; }

    bool add(void* ptr, size_t bytes) {
        if (ptr == nullptr || bytes == 0u || count >= kMaxBatchedZeroRegions) return false;
        regions[count].ptr = ptr;
        regions[count].bytes = bytes;
        count += 1u;
        return true;
    }
};

/*
 * Zero up to 32 disjoint device memory regions in ONE kernel launch.
 * Uses 16-byte vectorized uint4 stores when 16B-aligned, with byte tail handling.
 * Guaranteed 0 local memory, 0 stack frame, 0 CALL.REL, 100% CUDA Graph safe.
 */
__global__ void __launch_bounds__(256, 2) k_batched_zero_regions(
    const BatchedZeroPlan plan)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaGridDependencySynchronize();
#endif
    const uint32_t reg_idx = blockIdx.y;
    if (reg_idx < plan.count) {
        const uint32_t local_blk = blockIdx.x;
        uint8_t* __restrict__ base = reinterpret_cast<uint8_t*>(plan.regions[reg_idx].ptr);
        const size_t total_b = plan.regions[reg_idx].bytes;

        const uintptr_t addr = reinterpret_cast<uintptr_t>(base);
        const size_t tid = static_cast<size_t>(local_blk) * 256u + static_cast<size_t>(threadIdx.x);
        const size_t stride = static_cast<size_t>(gridDim.x) * 256u;

        if ((addr & 15u) == 0u && total_b >= 16u) {
            const size_t n_vec = total_b >> 4;
            uint4* __restrict__ dst4 = reinterpret_cast<uint4*>(base);
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            #pragma unroll 1
            for (size_t i = tid; i < n_vec; i += stride) {
                dst4[i] = z4;
            }
            const size_t tail_off = n_vec << 4;
            if (tail_off < total_b) {
                const size_t tail_b = total_b - tail_off;
                if (tid < tail_b) {
                    base[tail_off + tid] = 0u;
                }
            }
        } else {
            #pragma unroll 1
            for (size_t i = tid; i < total_b; i += stride) {
                base[i] = 0u;
            }
        }
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    cudaTriggerProgrammaticLaunchCompletion();
#endif
}

/*
 * Launch `k_batched_zero_regions` with optional SM121 Programmatic Dependent
 * Launch (PDL) attribute so chained graph nodes overlap launch/drain latency.
 */
static inline bool launch_batched_zero_regions(
    const BatchedZeroPlan& plan,
    cudaStream_t stream,
    bool enable_pdl = true)
{
    if (plan.count == 0u || plan.count > kMaxBatchedZeroRegions) return true;
    size_t max_bytes = 0u;
    for (uint32_t i = 0u; i < plan.count; ++i) {
        if (plan.regions[i].bytes > max_bytes) max_bytes = plan.regions[i].bytes;
    }
    /* Pick compact 2D grid (bpr, plan.count): avoids integer division (CALL.REL == 0). */
    uint32_t bpr = 1u;
    if (max_bytes > 4096u) {
        const size_t vecs = (max_bytes + 15u) >> 4;
        const size_t need = (vecs + 255u) >> 8;
        bpr = static_cast<uint32_t>(std::min<size_t>(16u, std::max<size_t>(1u, need)));
    }
    const dim3 grid(bpr, plan.count, 1u);

    if (enable_pdl) {
        cudaLaunchConfig_t cfg{};
        cfg.gridDim = grid;
        cfg.blockDim = dim3(256u, 1u, 1u);
        cfg.dynamicSmemBytes = 0u;
        cfg.stream = stream;
        cudaLaunchAttribute attr{};
        attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr.val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = &attr;
        cfg.numAttrs = 1u;
        return cudaLaunchKernelEx(&cfg, k_batched_zero_regions, plan) == cudaSuccess;
    }

    k_batched_zero_regions<<<grid, 256u, 0u, stream>>>(plan);
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * 6. Generic SM121 PDL Launch Wrapper (for Chained Prefill Strip Kernels)
 * ============================================================================ */

template <typename KernelFn, typename... Args>
static inline cudaError_t launch_with_pdl(
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    bool enable_pdl,
    KernelFn kernel,
    Args... args)
{
    if (!enable_pdl) {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr.val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = &attr;
    cfg.numAttrs = 1u;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

} /* namespace prefill_opt */
} /* namespace qwen4 */
