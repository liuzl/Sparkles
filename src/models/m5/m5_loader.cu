/*
 * Weight Loader, Lifecycle & Snapshot/Checkpoint Serialization for Mistral 5
 * (Nano & Flash — NemotronShortcut architecture).
 */

#include "core/vmm_slab.h"
#include "m5_common.cuh"
#include "m5_engine_internal.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

using namespace sparkles::m5;

/* ============================================================================
 * File-local MXFP8 Quantization Kernels (zero CALL.REL, zero STACK, zero LOCAL)
 * ============================================================================ */

/* Tier 1: Quantize BF16 [rows, cols] -> MXFP8 E4M3 + UE8M0 using shipped F32
 * block-32 qscale_weight [rows, cols / 32]. Exact bit match for power-of-2
 * Mistral-native qscale_weight (`e8m0 = (float_bits(s) >> 23) & 0xFF`). */
static __global__ void k_quantize_bf16_to_mxfp8_with_scale(
    const __nv_bfloat16* __restrict__ src_bf16,
    const float* __restrict__ src_qscale,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    uint32_t rows,
    uint32_t cols)
{
    const uint64_t total = (uint64_t)rows * (uint64_t)cols;
    const uint64_t idx   = (uint64_t)blockIdx.x * (uint64_t)blockDim.x + (uint64_t)threadIdx.x;
    if (idx >= total) return;

    const uint64_t blk  = idx >> 5;
    const float    s    = src_qscale[blk];
    const uint32_t bits = __float_as_uint(s);
    const uint32_t exp  = (bits >> 23) & 0xFFu;
    const uint32_t man  = bits & 0x007FFFFFu;
    const bool is_pos_finite = ((bits & 0x80000000u) == 0u) && (exp != 0xFFu) && ((exp | man) != 0u);

    uint8_t e8m0  = 255u;
    float   inv_s = 0.0f;
    if (is_pos_finite) {
        if (exp == 0u) {
            e8m0  = 0u;
            inv_s = __uint_as_float(254u << 23); /* 2^+127 = 1 / 2^-127 */
        } else {
            uint32_t e = exp + ((man >= 0x00400000u) ? 1u : 0u);
            if (e > 254u) e = 254u;
            e8m0  = static_cast<uint8_t>(e);
            inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23)
                                : 5.877471754111438e-39f; /* 2^-127 = 1 / 2^+127 */
        }
    }

    if ((idx & 31u) == 0u) {
        dst_ue8m0[blk] = e8m0;
    }
    const float w = __bfloat162float(src_bf16[idx]);
    dst_e4m3[idx] = sparkles::sm121::dev_float_to_e4m3_rn(w * inv_s);
}

/* Tier 2: Quantize unscaled BF16 [rows, cols] -> MXFP8 E4M3 + UE8M0 using exact
 * block-32 ceiling power-of-2 scale `ceil(log2(amax / 448.0f)) + 127` (bit-exact
 * integer exponent extraction, matching f32_to_ue8m0_ceil with zero CALL.REL). */
static __global__ void k_quantize_bf16_to_mxfp8_auto(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_ue8m0,
    uint32_t rows,
    uint32_t cols)
{
    const uint64_t total_blocks = (uint64_t)rows * (uint64_t)(cols >> 5);
    const uint64_t blk = ((uint64_t)blockIdx.x * (uint64_t)(blockDim.x >> 5)) + (uint64_t)(threadIdx.x >> 5);
    if (blk >= total_blocks) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t idx  = (blk << 5) + lane;
    const float    w    = __bfloat162float(src_bf16[idx]);
    const float    amax = sparkles::sm121::warp_max(fabsf(w));

    uint8_t e8m0  = 0u;
    float   inv_s = 0.0f;
    if (amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        e8m0  = static_cast<uint8_t>(e);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23)
                            : 5.877471754111438e-39f;
    }

    if (lane == 0u) {
        dst_ue8m0[blk] = e8m0;
    }
    dst_e4m3[idx] = sparkles::sm121::dev_float_to_e4m3_rn(w * inv_s);
}

namespace {

constexpr size_t kBulkMaxChunkBytes  = 16u * 1024u * 1024u; /* 16 MiB per sequential pread chunk */
constexpr size_t kBulkMaxGapBytes    = 256u * 1024u;        /* bridge tiny <=256 KiB gaps */
constexpr size_t kBulkRingSlots      = 8u;                  /* 8 x 16 MiB = 128 MiB max pinned */
constexpr size_t kBulkReaderThreads  = 6u;                  /* parallel POSIX pread worker pool */

/* ============================================================================
 * Offset-Sorted Multi-Threaded Bulk H2D Loader (Pinned Staging Ring)
 * ============================================================================ */

struct BulkCopyOp {
    uint32_t    shard_idx   = 0u;
    size_t      file_offset = 0u;
    size_t      nbytes      = 0u;
    uint8_t*    dst_gpu     = nullptr;
    const void* alloc_base  = nullptr;
    int         dst_dev     = 0;
};

class BulkCopyQueue {
public:
    void add(uint32_t shard_idx, size_t file_offset, size_t nbytes, void* dst_gpu,
             int dst_dev = 0, const void* alloc_base = nullptr) {
        if (!dst_gpu || nbytes == 0u) return;
        if (!alloc_base) alloc_base = dst_gpu;
        uint8_t* dst = static_cast<uint8_t*>(dst_gpu);
        size_t off = 0u;
        while (off < nbytes) {
            const size_t step = std::min(kBulkMaxChunkBytes, nbytes - off);
            ops_.push_back(BulkCopyOp{shard_idx, file_offset + off, step, dst + off, alloc_base, dst_dev});
            off += step;
        }
    }

    bool flush(const M5SafetensorsReader& r, cudaStream_t stream) {
        return flush(r, stream, [](const void*, size_t) {});
    }

    template <typename OnOpEnqueuedFn>
    bool flush(const M5SafetensorsReader& r, cudaStream_t stream, OnOpEnqueuedFn&& on_op_enqueued) {
        if (ops_.empty()) return true;

        /* 1. Sort strictly by (shard_idx, file_offset) for 100% sequential NVMe I/O */
        std::sort(ops_.begin(), ops_.end(), [](const BulkCopyOp& a, const BulkCopyOp& b) {
            if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
            if (a.file_offset != b.file_offset) return a.file_offset < b.file_offset;
            return a.dst_dev < b.dst_dev;
        });

        /* 2. Merge adjacent ops that are contiguous in BOTH file and the SAME GPU allocation */
        std::vector<BulkCopyOp> merged;
        merged.reserve(ops_.size());
        for (const BulkCopyOp& op : ops_) {
            if (!merged.empty()) {
                BulkCopyOp& prev = merged.back();
                if (prev.shard_idx == op.shard_idx &&
                    prev.dst_dev == op.dst_dev &&
                    prev.alloc_base == op.alloc_base &&
                    prev.file_offset + prev.nbytes == op.file_offset &&
                    prev.dst_gpu + prev.nbytes == op.dst_gpu &&
                    prev.nbytes + op.nbytes <= kBulkMaxChunkBytes) {
                    prev.nbytes += op.nbytes;
                    continue;
                }
            }
            merged.push_back(op);
        }

        /* 3. Coalesce same-shard sorted ops into <= 16 MiB sequential pread chunks */
        struct ReadChunk {
            uint32_t shard_idx  = 0u;
            size_t   file_start = 0u;
            size_t   read_bytes = 0u;
            size_t   op_begin   = 0u;
            size_t   op_end     = 0u;
        };
        std::vector<ReadChunk> chunks;
        chunks.reserve(merged.size() / 8u + 1u);
        size_t max_chunk_bytes = 0u;
        for (size_t i = 0u; i < merged.size(); ) {
            ReadChunk ch{};
            ch.shard_idx  = merged[i].shard_idx;
            ch.file_start = merged[i].file_offset;
            size_t ch_end = merged[i].file_offset + merged[i].nbytes;
            ch.op_begin   = i;
            ++i;
            while (i < merged.size() && merged[i].shard_idx == ch.shard_idx) {
                const size_t op_start = merged[i].file_offset;
                const size_t op_end   = op_start + merged[i].nbytes;
                const size_t gap      = (op_start > ch_end) ? (op_start - ch_end) : 0u;
                const size_t new_end  = std::max(ch_end, op_end);
                if (gap > kBulkMaxGapBytes || (new_end - ch.file_start) > kBulkMaxChunkBytes) break;
                ch_end = new_end;
                ++i;
            }
            ch.read_bytes = ch_end - ch.file_start;
            ch.op_end     = i;
            max_chunk_bytes = std::max(max_chunk_bytes, ch.read_bytes);
            chunks.push_back(ch);
        }

        /* 4. Allocate dynamically sized pinned host ring + CUDA events (RAII cleaned) */
        struct Slot {
            uint8_t*    buf = nullptr;
            cudaEvent_t ev  = nullptr;
        };
        const size_t slot_bytes  = std::min(kBulkMaxChunkBytes, std::max<size_t>(max_chunk_bytes, 64u * 1024u));
        const size_t num_slots   = std::min(kBulkRingSlots, chunks.size());
        const size_t num_threads = std::min(kBulkReaderThreads, chunks.size());

        std::vector<Slot> slots(num_slots);
        struct RingGuard {
            std::vector<Slot>& s;
            ~RingGuard() {
                for (Slot& sl : s) {
                    if (sl.ev)  cudaEventDestroy(sl.ev);
                    if (sl.buf) cudaFreeHost(sl.buf);
                }
            }
        } ring_guard{slots};

        for (size_t s = 0u; s < num_slots; ++s) {
            const cudaError_t ha_err = cudaHostAlloc(&slots[s].buf, slot_bytes, cudaHostAllocDefault);
            if (ha_err != cudaSuccess) {
                std::fprintf(stderr, "[m5_loader] cudaHostAlloc(%zu) failed: %s\n", slot_bytes, cudaGetErrorString(ha_err));
                ops_.clear();
                return false;
            }
            const cudaError_t ev_err = cudaEventCreateWithFlags(&slots[s].ev, cudaEventDisableTiming);
            if (ev_err != cudaSuccess) {
                std::fprintf(stderr, "[m5_loader] cudaEventCreate failed: %s\n", cudaGetErrorString(ev_err));
                ops_.clear();
                return false;
            }
        }

        /* 5. Producer-consumer pipeline: worker threads do pure POSIX pread(),
         *    main thread owns ALL CUDA calls (cudaMemcpyAsync + cudaEventRecord/Query/Sync). */
        std::mutex              mu;
        std::condition_variable cv_free;
        std::condition_variable cv_ready;
        std::deque<size_t>      free_slots;
        std::deque<std::pair<size_t, size_t>> ready_q; /* (slot_idx, chunk_idx) */
        std::deque<size_t>      in_flight;             /* slots pending GPU DMA */
        std::atomic<size_t>     next_chunk{0u};
        std::atomic<bool>       stop{false};
        bool                    io_error = false;

        for (size_t s = 0u; s < num_slots; ++s) free_slots.push_back(s);

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0u; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t s = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_free.wait(lk, [&]() { return !free_slots.empty() || stop.load(); });
                        if (stop.load()) return;
                        s = free_slots.front();
                        free_slots.pop_front();
                    }
                    const size_t ci = next_chunk.fetch_add(1u);
                    if (ci >= chunks.size()) {
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(s);
                        cv_free.notify_one();
                        return;
                    }
                    const ReadChunk& ch = chunks[ci];
                    if (!r.pread_exact(ch.shard_idx, ch.file_start, slots[s].buf, ch.read_bytes)) {
                        std::lock_guard<std::mutex> lk(mu);
                        io_error = true;
                        stop.store(true);
                        cv_ready.notify_all();
                        cv_free.notify_all();
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ready_q.emplace_back(s, ci);
                    }
                    cv_ready.notify_one();
                }
            });
        }

        bool cuda_ok = true;
        size_t dispatched = 0u;
        while (dispatched < chunks.size()) {
            /* Reclaim any slots whose GPU DMA has already completed (non-blocking) */
            while (!in_flight.empty()) {
                const size_t s_done = in_flight.front();
                const cudaError_t q = cudaEventQuery(slots[s_done].ev);
                if (q == cudaSuccess) {
                    in_flight.pop_front();
                    std::lock_guard<std::mutex> lk(mu);
                    free_slots.push_back(s_done);
                    cv_free.notify_one();
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    cuda_ok = false;
                    break;
                }
            }
            if (!cuda_ok) break;

            size_t s = 0u, ci = 0u;
            bool got_ready = false;
            bool failed    = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (!ready_q.empty()) {
                    s  = ready_q.front().first;
                    ci = ready_q.front().second;
                    ready_q.pop_front();
                    got_ready = true;
                } else if (io_error) {
                    failed = true;
                } else if (in_flight.empty()) {
                    cv_ready.wait(lk, [&]() { return !ready_q.empty() || io_error; });
                    if (!ready_q.empty()) {
                        s  = ready_q.front().first;
                        ci = ready_q.front().second;
                        ready_q.pop_front();
                        got_ready = true;
                    } else {
                        failed = true;
                    }
                }
            }
            if (failed) break;
            if (!got_ready) {
                /* Wait for oldest in-flight GPU DMA slot to free up a slot for workers */
                const size_t s_done = in_flight.front();
                in_flight.pop_front();
                if (cudaEventSynchronize(slots[s_done].ev) != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
                std::lock_guard<std::mutex> lk(mu);
                free_slots.push_back(s_done);
                cv_free.notify_one();
                continue;
            }

            const ReadChunk& ch = chunks[ci];
            for (size_t k = ch.op_begin; k < ch.op_end; ++k) {
                const BulkCopyOp& op = merged[k];
                const uint8_t* src   = slots[s].buf + (op.file_offset - ch.file_start);
                const cudaMemcpyKind kind = (op.dst_dev == 0) ? cudaMemcpyHostToDevice : cudaMemcpyDefault;
                const cudaError_t mc_err = cudaMemcpyAsync(op.dst_gpu, src, op.nbytes, kind, stream);
                if (mc_err != cudaSuccess) {
                    std::fprintf(stderr, "[m5_loader] cudaMemcpyAsync(dst=%p, src=%p, n=%zu, dev=%d) failed: %s\n",
                                 static_cast<const void*>(op.dst_gpu), static_cast<const void*>(src),
                                 op.nbytes, op.dst_dev, cudaGetErrorString(mc_err));
                    cuda_ok = false;
                    break;
                }
            }
            if (!cuda_ok || cudaEventRecord(slots[s].ev, stream) != cudaSuccess) {
                cuda_ok = false;
                break;
            }
            for (size_t k = ch.op_begin; k < ch.op_end; ++k) {
                on_op_enqueued(merged[k].alloc_base, merged[k].nbytes);
            }
            in_flight.push_back(s);
            ++dispatched;
        }

        stop.store(true);
        cv_free.notify_all();
        for (std::thread& w : workers) {
            if (w.joinable()) w.join();
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        ops_.clear();
        return cuda_ok && !io_error && (sync_err == cudaSuccess);
    }

private:
    std::vector<BulkCopyOp> ops_;
};

/* ============================================================================
 * Offset-Sorted Multi-Threaded MXFP8 Quantization Queue (Tier 1 & Tier 2)
 * ============================================================================ */

struct QuantMxfp8Strip {
    const StTensorInfo* w_info      = nullptr;
    const StTensorInfo* s_info      = nullptr; /* non-null => Tier 1 (shipped qscale_weight) */
    uint32_t            src_row_off = 0u;
    uint32_t            rows        = 0u;
    uint32_t            cols        = 0u;
    uint8_t*            dst_e4m3    = nullptr;
    uint8_t*            dst_ue8m0   = nullptr;
    size_t              w_file_off  = 0u;
    size_t              w_bf16_bytes = 0u;
    size_t              w_buf_off   = 0u;
    size_t              s_buf_off   = 0u;
};

size_t st_dtype_bytes(StDtype dt) {
    switch (dt) {
        case StDtype::BF16:    return 2u;
        case StDtype::F16:     return 2u;
        case StDtype::F32:     return 4u;
        case StDtype::I32:     return 4u;
        case StDtype::F8_E4M3: return 1u;
        case StDtype::U8:      return 1u;
        default:               return 0u;
    }
}

class Mxfp8QuantQueue {
public:
    void add(const StTensorInfo* w_info,
             const StTensorInfo* s_info,
             uint32_t src_row_off,
             uint32_t rows,
             uint32_t cols,
             uint8_t* dst_e4m3,
             uint8_t* dst_ue8m0) {
        if (!w_info || rows == 0u || cols == 0u || (cols % 32u) != 0u || !dst_e4m3 || !dst_ue8m0) return;
        const size_t bf16_row_bytes = (size_t)cols * sizeof(uint16_t);
        const size_t src_elem_b     = st_dtype_bytes(w_info->dtype);
        const uint32_t max_rows     = std::max<uint32_t>(1u, static_cast<uint32_t>(kBulkMaxChunkBytes / bf16_row_bytes));
        const uint32_t scale_cols   = cols >> 5;

        uint32_t r_off = 0u;
        while (r_off < rows) {
            const uint32_t step = std::min(max_rows, rows - r_off);
            QuantMxfp8Strip st{};
            st.w_info       = w_info;
            st.s_info       = s_info;
            st.src_row_off  = src_row_off + r_off;
            st.rows         = step;
            st.cols         = cols;
            st.dst_e4m3     = dst_e4m3  + (size_t)r_off * cols;
            st.dst_ue8m0    = dst_ue8m0 + (size_t)r_off * scale_cols;
            st.w_file_off   = w_info->data_off + (size_t)st.src_row_off * cols * src_elem_b;
            st.w_bf16_bytes = (size_t)step * bf16_row_bytes;
            strips_.push_back(st);
            r_off += step;
        }
    }

    bool flush(const M5SafetensorsReader& r, cudaStream_t stream) {
        if (strips_.empty()) return true;

        /* 1. Sort strips by (shard_idx, file_offset) for sequential BF16 reads */
        std::sort(strips_.begin(), strips_.end(), [](const QuantMxfp8Strip& a, const QuantMxfp8Strip& b) {
            if (a.w_info->shard_idx != b.w_info->shard_idx) return a.w_info->shard_idx < b.w_info->shard_idx;
            return a.w_file_off < b.w_file_off;
        });

        /* 2. Coalesce consecutive native-BF16 strips in the same shard into <= 16 MiB chunks */
        struct QuantChunk {
            uint32_t shard_idx         = 0u;
            bool     direct_bf16       = false;
            size_t   file_start        = 0u;
            size_t   read_bytes        = 0u;
            size_t   total_scale_bytes = 0u;
            size_t   begin             = 0u;
            size_t   end               = 0u;
        };
        std::vector<QuantChunk> chunks;
        chunks.reserve(strips_.size());
        size_t max_w_bytes = 0u;
        size_t max_s_bytes = 0u;

        for (size_t i = 0u; i < strips_.size(); ) {
            QuantChunk ch{};
            ch.shard_idx   = strips_[i].w_info->shard_idx;
            ch.direct_bf16 = (strips_[i].w_info->dtype == StDtype::BF16);
            ch.file_start  = strips_[i].w_file_off;
            ch.begin       = i;

            size_t ch_end  = strips_[i].w_file_off + strips_[i].w_bf16_bytes;
            size_t s_off   = 0u;
            strips_[i].w_buf_off = 0u;
            if (strips_[i].s_info) {
                strips_[i].s_buf_off = s_off;
                s_off += (size_t)strips_[i].rows * (strips_[i].cols >> 5) * sizeof(float);
            }
            ++i;

            if (ch.direct_bf16) {
                while (i < strips_.size() &&
                       strips_[i].w_info->dtype == StDtype::BF16 &&
                       strips_[i].w_info->shard_idx == ch.shard_idx) {
                    const size_t op_start = strips_[i].w_file_off;
                    const size_t op_end   = op_start + strips_[i].w_bf16_bytes;
                    const size_t gap      = (op_start > ch_end) ? (op_start - ch_end) : 0u;
                    const size_t new_end  = std::max(ch_end, op_end);
                    /* Ensure 2-byte BF16 alignment relative to chunk start */
                    if (((op_start - ch.file_start) & 1u) != 0u) break;
                    if (gap > kBulkMaxGapBytes || (new_end - ch.file_start) > kBulkMaxChunkBytes) break;
                    strips_[i].w_buf_off = op_start - ch.file_start;
                    if (strips_[i].s_info) {
                        strips_[i].s_buf_off = s_off;
                        s_off += (size_t)strips_[i].rows * (strips_[i].cols >> 5) * sizeof(float);
                    }
                    ch_end = new_end;
                    ++i;
                }
            }

            ch.read_bytes        = ch.direct_bf16 ? (ch_end - ch.file_start) : strips_[ch.begin].w_bf16_bytes;
            ch.total_scale_bytes = s_off;
            ch.end               = i;
            max_w_bytes          = std::max(max_w_bytes, ch.read_bytes);
            max_s_bytes          = std::max(max_s_bytes, ch.total_scale_bytes);
            chunks.push_back(ch);
        }

        /* 3. Allocate reusable GPU scratch + pinned host ring (RAII cleaned) */
        struct QSlot {
            uint8_t*    w_buf = nullptr;
            uint8_t*    s_buf = nullptr;
            cudaEvent_t ev    = nullptr;
        };
        const size_t num_slots   = std::min<size_t>(6u, chunks.size());
        const size_t num_threads = std::min<size_t>(kBulkReaderThreads, chunks.size());
        const size_t w_slot_b    = std::max<size_t>(max_w_bytes, 4096u);
        const size_t s_slot_b    = max_s_bytes;

        uint8_t* d_bf16_scratch  = nullptr;
        uint8_t* d_scale_scratch = nullptr;
        std::vector<QSlot> slots(num_slots);

        struct QGuard {
            uint8_t*& d_w;
            uint8_t*& d_s;
            std::vector<QSlot>& sl;
            ~QGuard() {
                if (d_w) cudaFree(d_w);
                if (d_s) cudaFree(d_s);
                for (QSlot& x : sl) {
                    if (x.ev)    cudaEventDestroy(x.ev);
                    if (x.w_buf) cudaFreeHost(x.w_buf);
                    if (x.s_buf) cudaFreeHost(x.s_buf);
                }
            }
        } qguard{d_bf16_scratch, d_scale_scratch, slots};

        if (cudaMalloc(&d_bf16_scratch, w_slot_b) != cudaSuccess) {
            strips_.clear();
            return false;
        }
        if (s_slot_b > 0u && cudaMalloc(&d_scale_scratch, s_slot_b) != cudaSuccess) {
            strips_.clear();
            return false;
        }
        for (size_t s = 0u; s < num_slots; ++s) {
            if (cudaHostAlloc(&slots[s].w_buf, w_slot_b, cudaHostAllocDefault) != cudaSuccess ||
                (s_slot_b > 0u && cudaHostAlloc(&slots[s].s_buf, s_slot_b, cudaHostAllocDefault) != cudaSuccess) ||
                cudaEventCreateWithFlags(&slots[s].ev, cudaEventDisableTiming) != cudaSuccess) {
                strips_.clear();
                return false;
            }
        }

        /* 4. Multi-threaded pure-POSIX pread producer pool -> main-thread H2D + GPU quantize */
        std::mutex              mu;
        std::condition_variable cv_free;
        std::condition_variable cv_ready;
        std::deque<size_t>      free_slots;
        std::deque<std::pair<size_t, size_t>> ready_q;
        std::deque<size_t>      in_flight;
        std::atomic<size_t>     next_chunk{0u};
        std::atomic<bool>       stop{false};
        bool                    io_error = false;

        for (size_t s = 0u; s < num_slots; ++s) free_slots.push_back(s);

        auto load_strip_scales_f32 = [&](const QuantMxfp8Strip& st, float* dst_f32) -> bool {
            const StTensorInfo* si = st.s_info;
            const size_t scale_cols = st.cols >> 5;
            const size_t elem_off   = (size_t)st.src_row_off * scale_cols;
            const size_t elem_cnt   = (size_t)st.rows * scale_cols;
            if (si->dtype == StDtype::F32) {
                return r.pread_exact(si->shard_idx, si->data_off + elem_off * sizeof(float),
                                     dst_f32, elem_cnt * sizeof(float));
            }
            if (si->dtype == StDtype::U8) {
                std::vector<uint8_t> tmp(elem_cnt);
                if (!r.pread_exact(si->shard_idx, si->data_off + elem_off, tmp.data(), elem_cnt)) return false;
                for (size_t k = 0u; k < elem_cnt; ++k) {
                    const uint8_t b = tmp[k];
                    if (b == 0u)        dst_f32[k] = 5.877471754111438e-39f;
                    else if (b == 255u) dst_f32[k] = 0.0f;
                    else {
                        const uint32_t bits = static_cast<uint32_t>(b) << 23;
                        std::memcpy(&dst_f32[k], &bits, sizeof(float));
                    }
                }
                return true;
            }
            std::vector<float> tmp;
            if (!r.read_slice_as_f32(si, elem_off, elem_cnt, tmp)) return false;
            std::memcpy(dst_f32, tmp.data(), elem_cnt * sizeof(float));
            return true;
        };

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0u; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t s = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_free.wait(lk, [&]() { return !free_slots.empty() || stop.load(); });
                        if (stop.load()) return;
                        s = free_slots.front();
                        free_slots.pop_front();
                    }
                    const size_t ci = next_chunk.fetch_add(1u);
                    if (ci >= chunks.size()) {
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(s);
                        cv_free.notify_one();
                        return;
                    }
                    const QuantChunk& ch = chunks[ci];
                    bool ok = true;
                    if (ch.direct_bf16) {
                        ok = r.pread_exact(ch.shard_idx, ch.file_start, slots[s].w_buf, ch.read_bytes);
                    } else {
                        const QuantMxfp8Strip& st = strips_[ch.begin];
                        std::vector<uint16_t> h_bf;
                        ok = r.read_slice_as_bf16_u16(st.w_info, (size_t)st.src_row_off * st.cols,
                                                      (size_t)st.rows * st.cols, h_bf);
                        if (ok) std::memcpy(slots[s].w_buf, h_bf.data(), st.w_bf16_bytes);
                    }
                    if (ok && ch.total_scale_bytes > 0u) {
                        for (size_t k = ch.begin; k < ch.end; ++k) {
                            const QuantMxfp8Strip& st = strips_[k];
                            if (!st.s_info) continue;
                            float* dst_f32 = reinterpret_cast<float*>(slots[s].s_buf + st.s_buf_off);
                            if (!load_strip_scales_f32(st, dst_f32)) { ok = false; break; }
                        }
                    }
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(mu);
                        io_error = true;
                        stop.store(true);
                        cv_ready.notify_all();
                        cv_free.notify_all();
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ready_q.emplace_back(s, ci);
                    }
                    cv_ready.notify_one();
                }
            });
        }

        bool cuda_ok = true;
        size_t dispatched = 0u;
        while (dispatched < chunks.size()) {
            while (!in_flight.empty()) {
                const size_t s_done = in_flight.front();
                const cudaError_t q = cudaEventQuery(slots[s_done].ev);
                if (q == cudaSuccess) {
                    in_flight.pop_front();
                    std::lock_guard<std::mutex> lk(mu);
                    free_slots.push_back(s_done);
                    cv_free.notify_one();
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    cuda_ok = false;
                    break;
                }
            }
            if (!cuda_ok) break;

            size_t s = 0u, ci = 0u;
            bool got_ready = false;
            bool failed    = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                if (!ready_q.empty()) {
                    s  = ready_q.front().first;
                    ci = ready_q.front().second;
                    ready_q.pop_front();
                    got_ready = true;
                } else if (io_error) {
                    failed = true;
                } else if (in_flight.empty()) {
                    cv_ready.wait(lk, [&]() { return !ready_q.empty() || io_error; });
                    if (!ready_q.empty()) {
                        s  = ready_q.front().first;
                        ci = ready_q.front().second;
                        ready_q.pop_front();
                        got_ready = true;
                    } else {
                        failed = true;
                    }
                }
            }
            if (failed) break;
            if (!got_ready) {
                const size_t s_done = in_flight.front();
                in_flight.pop_front();
                if (cudaEventSynchronize(slots[s_done].ev) != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
                std::lock_guard<std::mutex> lk(mu);
                free_slots.push_back(s_done);
                cv_free.notify_one();
                continue;
            }

            const QuantChunk& ch = chunks[ci];
            if (cudaMemcpyAsync(d_bf16_scratch, slots[s].w_buf, ch.read_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                cuda_ok = false;
                break;
            }
            if (ch.total_scale_bytes > 0u) {
                if (cudaMemcpyAsync(d_scale_scratch, slots[s].s_buf, ch.total_scale_bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
            }
            /* Pinned host slot can be recycled as soon as H2D finishes; GPU kernels execute in-order on stream. */
            if (cudaEventRecord(slots[s].ev, stream) != cudaSuccess) {
                cuda_ok = false;
                break;
            }
            for (size_t k = ch.begin; k < ch.end; ++k) {
                const QuantMxfp8Strip& st = strips_[k];
                const __nv_bfloat16* d_w  = reinterpret_cast<const __nv_bfloat16*>(d_bf16_scratch + st.w_buf_off);
                if (st.s_info) {
                    const float* d_sc    = reinterpret_cast<const float*>(d_scale_scratch + st.s_buf_off);
                    const uint64_t total = (uint64_t)st.rows * st.cols;
                    k_quantize_bf16_to_mxfp8_with_scale<<<static_cast<uint32_t>((total + 255ull) / 256ull), 256u, 0, stream>>>(
                        d_w, d_sc, st.dst_e4m3, st.dst_ue8m0, st.rows, st.cols);
                } else {
                    const uint64_t total_blks = (uint64_t)st.rows * (st.cols >> 5);
                    k_quantize_bf16_to_mxfp8_auto<<<static_cast<uint32_t>((total_blks + 7ull) / 8ull), 256u, 0, stream>>>(
                        d_w, st.dst_e4m3, st.dst_ue8m0, st.rows, st.cols);
                }
            }
            in_flight.push_back(s);
            ++dispatched;
        }

        stop.store(true);
        cv_free.notify_all();
        for (std::thread& w : workers) {
            if (w.joinable()) w.join();
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        strips_.clear();
        return cuda_ok && !io_error && (sync_err == cudaSuccess);
    }

private:
    std::vector<QuantMxfp8Strip> strips_;
};

/* ============================================================================
 * Offset-Sorted Multi-Threaded NVFP4 Quantization Queue (Canonical R5 --dense-mode nvfp4)
 *
 * Streams native BF16/F16/F32 dense projections (including permuted Mistral-native
 * GDP in_proj strips) in sequential shard/file-offset order through a bounded pinned
 * host ring into a single reusable GPU staging buffer, then quantizes each matrix
 * once on GPU via launch_quantize_bf16_to_nvfp4() so global scale_2 is exact.
 * ============================================================================ */

struct QuantNvfp4Strip {
    const StTensorInfo* w_info       = nullptr;
    uint32_t            src_row_off  = 0u;
    uint32_t            dst_row_off  = 0u;
    uint32_t            nrows        = 0u;
    size_t              w_file_off   = 0u;
    size_t              w_bf16_bytes = 0u;
    size_t              buf_off      = 0u;
    size_t              dst_byte_off = 0u;
};

struct QuantNvfp4Matrix {
    uint32_t                     rows            = 0u;
    uint32_t                     cols            = 0u;
    uint8_t*                     dst_packed      = nullptr;
    uint8_t*                     dst_scale       = nullptr;
    float*                       dst_scale2_host = nullptr;
    bool                         wht16_rht       = false;
    uint32_t                     wht16_seed      = 0u;
    uint32_t                     sort_shard      = 0u;
    size_t                       sort_off        = 0u;
    std::vector<QuantNvfp4Strip> strips;
};

class Nvfp4QuantQueue {
public:
    size_t begin_matrix(uint32_t rows,
                        uint32_t cols,
                        uint8_t* dst_packed,
                        uint8_t* dst_scale,
                        float* dst_scale2_host,
                        bool wht16_rht = false,
                        uint32_t wht16_seed = 0u) {
        QuantNvfp4Matrix mat{};
        mat.rows            = rows;
        mat.cols            = cols;
        mat.dst_packed      = dst_packed;
        mat.dst_scale       = dst_scale;
        mat.dst_scale2_host = dst_scale2_host;
        mat.wht16_rht       = wht16_rht;
        mat.wht16_seed      = wht16_seed;
        matrices_.push_back(std::move(mat));
        return matrices_.size() - 1u;
    }

    void add_strip(size_t mat_id,
                   const StTensorInfo* w_info,
                   uint32_t src_row_off,
                   uint32_t dst_row_off,
                   uint32_t nrows) {
        if (mat_id >= matrices_.size() || !w_info || nrows == 0u) return;
        QuantNvfp4Matrix& mat = matrices_[mat_id];
        if (mat.cols == 0u || (mat.cols % 16u) != 0u) return;
        const size_t bf16_row_bytes = (size_t)mat.cols * sizeof(uint16_t);
        const size_t src_elem_b     = st_dtype_bytes(w_info->dtype);
        const uint32_t max_rows     = std::max<uint32_t>(1u, static_cast<uint32_t>(kBulkMaxChunkBytes / bf16_row_bytes));

        uint32_t off = 0u;
        while (off < nrows) {
            const uint32_t step = std::min(max_rows, nrows - off);
            QuantNvfp4Strip st{};
            st.w_info       = w_info;
            st.src_row_off  = src_row_off + off;
            st.dst_row_off  = dst_row_off + off;
            st.nrows        = step;
            st.w_file_off   = w_info->data_off + (size_t)st.src_row_off * mat.cols * src_elem_b;
            st.w_bf16_bytes = (size_t)step * bf16_row_bytes;
            st.dst_byte_off = (size_t)st.dst_row_off * bf16_row_bytes;
            mat.strips.push_back(st);
            off += step;
        }
    }

    void add_matrix(const StTensorInfo* w_info,
                    uint32_t rows,
                    uint32_t cols,
                    uint8_t* dst_packed,
                    uint8_t* dst_scale,
                    float* dst_scale2_host,
                    bool wht16_rht = false,
                    uint32_t wht16_seed = 0u) {
        if (!w_info || rows == 0u || cols == 0u || (cols % 16u) != 0u || !dst_packed || !dst_scale) return;
        const size_t mid = begin_matrix(rows, cols, dst_packed, dst_scale, dst_scale2_host, wht16_rht, wht16_seed);
        add_strip(mid, w_info, 0u, 0u, rows);
    }

    bool flush(const M5SafetensorsReader& r, cudaStream_t stream) {
        if (matrices_.empty()) return true;

        /* 1. Sort strips inside each matrix and sort matrices by (shard_idx, file_offset) */
        size_t max_mat_bf16_bytes = 0u;
        for (QuantNvfp4Matrix& mat : matrices_) {
            if (mat.strips.empty()) continue;
            std::sort(mat.strips.begin(), mat.strips.end(), [](const QuantNvfp4Strip& a, const QuantNvfp4Strip& b) {
                if (a.w_info->shard_idx != b.w_info->shard_idx) return a.w_info->shard_idx < b.w_info->shard_idx;
                return a.w_file_off < b.w_file_off;
            });
            mat.sort_shard = mat.strips.front().w_info->shard_idx;
            mat.sort_off   = mat.strips.front().w_file_off;
            max_mat_bf16_bytes = std::max(max_mat_bf16_bytes, (size_t)mat.rows * mat.cols * sizeof(uint16_t));
        }
        std::sort(matrices_.begin(), matrices_.end(), [](const QuantNvfp4Matrix& a, const QuantNvfp4Matrix& b) {
            if (a.sort_shard != b.sort_shard) return a.sort_shard < b.sort_shard;
            return a.sort_off < b.sort_off;
        });

        /* 2. Coalesce consecutive native-BF16 strips per matrix into <= 16 MiB read chunks */
        struct N4Chunk {
            size_t   mat_idx        = 0u;
            uint32_t shard_idx      = 0u;
            bool     direct_bf16    = false;
            size_t   file_start     = 0u;
            size_t   read_bytes     = 0u;
            size_t   strip_begin    = 0u;
            size_t   strip_end      = 0u;
            bool     finish_matrix  = false;
        };
        std::vector<N4Chunk> chunks;
        chunks.reserve(matrices_.size() * 4u);
        size_t max_chunk_bytes = 0u;

        for (size_t mi = 0u; mi < matrices_.size(); ++mi) {
            QuantNvfp4Matrix& mat = matrices_[mi];
            if (mat.strips.empty()) continue;
            for (size_t i = 0u; i < mat.strips.size(); ) {
                N4Chunk ch{};
                ch.mat_idx     = mi;
                ch.shard_idx   = mat.strips[i].w_info->shard_idx;
                ch.direct_bf16 = (mat.strips[i].w_info->dtype == StDtype::BF16);
                ch.file_start  = mat.strips[i].w_file_off;
                ch.strip_begin = i;

                size_t ch_end = mat.strips[i].w_file_off + mat.strips[i].w_bf16_bytes;
                mat.strips[i].buf_off = 0u;
                ++i;

                if (ch.direct_bf16) {
                    while (i < mat.strips.size() &&
                           mat.strips[i].w_info->dtype == StDtype::BF16 &&
                           mat.strips[i].w_info->shard_idx == ch.shard_idx) {
                        const size_t op_start = mat.strips[i].w_file_off;
                        const size_t op_end   = op_start + mat.strips[i].w_bf16_bytes;
                        const size_t gap      = (op_start > ch_end) ? (op_start - ch_end) : 0u;
                        const size_t new_end  = std::max(ch_end, op_end);
                        if (((op_start - ch.file_start) & 1u) != 0u) break;
                        if (gap > kBulkMaxGapBytes || (new_end - ch.file_start) > kBulkMaxChunkBytes) break;
                        mat.strips[i].buf_off = op_start - ch.file_start;
                        ch_end = new_end;
                        ++i;
                    }
                }

                ch.read_bytes    = ch.direct_bf16 ? (ch_end - ch.file_start) : mat.strips[ch.strip_begin].w_bf16_bytes;
                ch.strip_end     = i;
                ch.finish_matrix = (i == mat.strips.size());
                max_chunk_bytes  = std::max(max_chunk_bytes, ch.read_bytes);
                chunks.push_back(ch);
            }
        }
        if (chunks.empty()) {
            matrices_.clear();
            return true;
        }

        /* 3. Allocate reusable GPU staging + scale2 array + pinned host ring (RAII cleaned) */
        struct N4Slot {
            uint8_t*    buf = nullptr;
            cudaEvent_t ev  = nullptr;
        };
        const size_t slot_bytes  = std::max<size_t>(max_chunk_bytes, 4096u);
        const size_t num_slots   = std::min<size_t>(kBulkRingSlots, chunks.size());
        const size_t num_threads = std::min<size_t>(kBulkReaderThreads, chunks.size());

        uint8_t* d_bf16_stage = nullptr;
        float*   d_s2_arr     = nullptr;
        std::vector<N4Slot> slots(num_slots);

        struct N4Guard {
            uint8_t*& d_stage;
            float*&   d_s2;
            std::vector<N4Slot>& sl;
            ~N4Guard() {
                if (d_stage) cudaFree(d_stage);
                if (d_s2)    cudaFree(d_s2);
                for (N4Slot& x : sl) {
                    if (x.ev)  cudaEventDestroy(x.ev);
                    if (x.buf) cudaFreeHost(x.buf);
                }
            }
        } guard{d_bf16_stage, d_s2_arr, slots};

        if (cudaMalloc(&d_bf16_stage, std::max<size_t>(max_mat_bf16_bytes, 4096u)) != cudaSuccess ||
            cudaMalloc(&d_s2_arr, matrices_.size() * sizeof(float)) != cudaSuccess ||
            cudaMemsetAsync(d_s2_arr, 0, matrices_.size() * sizeof(float), stream) != cudaSuccess) {
            matrices_.clear();
            return false;
        }
        for (size_t s = 0u; s < num_slots; ++s) {
            if (cudaHostAlloc(&slots[s].buf, slot_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&slots[s].ev, cudaEventDisableTiming) != cudaSuccess) {
                matrices_.clear();
                return false;
            }
        }

        /* 4. Multi-threaded pure-POSIX pread -> strictly-ordered per-matrix GPU quantize */
        std::mutex              mu;
        std::condition_variable cv_free;
        std::condition_variable cv_ready;
        std::deque<size_t>      free_slots;
        std::map<size_t, size_t> ready_map; /* chunk_idx -> slot_idx */
        std::deque<size_t>      in_flight;
        std::atomic<size_t>     next_chunk{0u};
        std::atomic<bool>       stop{false};
        bool                    io_error = false;

        for (size_t s = 0u; s < num_slots; ++s) free_slots.push_back(s);

        std::vector<std::thread> workers;
        workers.reserve(num_threads);
        for (size_t t = 0u; t < num_threads; ++t) {
            workers.emplace_back([&]() {
                while (true) {
                    size_t s = 0u;
                    {
                        std::unique_lock<std::mutex> lk(mu);
                        cv_free.wait(lk, [&]() { return !free_slots.empty() || stop.load(); });
                        if (stop.load()) return;
                        s = free_slots.front();
                        free_slots.pop_front();
                    }
                    const size_t ci = next_chunk.fetch_add(1u);
                    if (ci >= chunks.size()) {
                        std::lock_guard<std::mutex> lk(mu);
                        free_slots.push_back(s);
                        cv_free.notify_one();
                        return;
                    }
                    const N4Chunk& ch = chunks[ci];
                    bool ok = true;
                    if (ch.direct_bf16) {
                        ok = r.pread_exact(ch.shard_idx, ch.file_start, slots[s].buf, ch.read_bytes);
                    } else {
                        const QuantNvfp4Matrix& mat = matrices_[ch.mat_idx];
                        const QuantNvfp4Strip& st   = mat.strips[ch.strip_begin];
                        std::vector<uint16_t> h_bf;
                        ok = r.read_slice_as_bf16_u16(st.w_info, (size_t)st.src_row_off * mat.cols,
                                                      (size_t)st.nrows * mat.cols, h_bf);
                        if (ok) std::memcpy(slots[s].buf, h_bf.data(), st.w_bf16_bytes);
                    }
                    if (!ok) {
                        std::lock_guard<std::mutex> lk(mu);
                        io_error = true;
                        stop.store(true);
                        cv_ready.notify_all();
                        cv_free.notify_all();
                        return;
                    }
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        ready_map[ci] = s;
                    }
                    cv_ready.notify_one();
                }
            });
        }

        bool cuda_ok = true;
        size_t next_dispatch = 0u;
        while (next_dispatch < chunks.size()) {
            while (!in_flight.empty()) {
                const size_t s_done = in_flight.front();
                const cudaError_t q = cudaEventQuery(slots[s_done].ev);
                if (q == cudaSuccess) {
                    in_flight.pop_front();
                    std::lock_guard<std::mutex> lk(mu);
                    free_slots.push_back(s_done);
                    cv_free.notify_one();
                } else if (q == cudaErrorNotReady) {
                    break;
                } else {
                    cuda_ok = false;
                    break;
                }
            }
            if (!cuda_ok) break;

            size_t s = 0u;
            bool got_ready = false;
            bool failed    = false;
            {
                std::unique_lock<std::mutex> lk(mu);
                auto it = ready_map.find(next_dispatch);
                if (it != ready_map.end()) {
                    s = it->second;
                    ready_map.erase(it);
                    got_ready = true;
                } else if (io_error) {
                    failed = true;
                } else if (in_flight.empty()) {
                    cv_ready.wait(lk, [&]() { return ready_map.find(next_dispatch) != ready_map.end() || io_error; });
                    auto it2 = ready_map.find(next_dispatch);
                    if (it2 != ready_map.end()) {
                        s = it2->second;
                        ready_map.erase(it2);
                        got_ready = true;
                    } else {
                        failed = true;
                    }
                }
            }
            if (failed) break;
            if (!got_ready) {
                const size_t s_done = in_flight.front();
                in_flight.pop_front();
                if (cudaEventSynchronize(slots[s_done].ev) != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
                std::lock_guard<std::mutex> lk(mu);
                free_slots.push_back(s_done);
                cv_free.notify_one();
                continue;
            }

            const N4Chunk& ch = chunks[next_dispatch];
            const QuantNvfp4Matrix& mat = matrices_[ch.mat_idx];
            /* Coalesce adjacent strips contiguous in both pinned host slot and d_bf16_stage */
            for (size_t k = ch.strip_begin; k < ch.strip_end; ) {
                const size_t src_off = mat.strips[k].buf_off;
                const size_t dst_off = mat.strips[k].dst_byte_off;
                size_t       len     = mat.strips[k].w_bf16_bytes;
                ++k;
                while (k < ch.strip_end &&
                       mat.strips[k].buf_off == src_off + len &&
                       mat.strips[k].dst_byte_off == dst_off + len) {
                    len += mat.strips[k].w_bf16_bytes;
                    ++k;
                }
                if (cudaMemcpyAsync(d_bf16_stage + dst_off, slots[s].buf + src_off,
                                    len, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
            }
            if (!cuda_ok || cudaEventRecord(slots[s].ev, stream) != cudaSuccess) {
                cuda_ok = false;
                break;
            }
            if (ch.finish_matrix) {
                launch_quantize_bf16_to_nvfp4(
                    reinterpret_cast<const __nv_bfloat16*>(d_bf16_stage),
                    mat.dst_packed, mat.dst_scale, d_s2_arr + ch.mat_idx,
                    mat.rows, mat.cols, stream, mat.wht16_rht, mat.wht16_seed);
            }
            in_flight.push_back(s);
            ++next_dispatch;
        }

        stop.store(true);
        cv_free.notify_all();
        for (std::thread& w : workers) {
            if (w.joinable()) w.join();
        }
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        bool ok = cuda_ok && !io_error && (sync_err == cudaSuccess);
        if (ok) {
            std::vector<float> h_s2(matrices_.size(), 1.0f);
            if (cudaMemcpy(h_s2.data(), d_s2_arr, matrices_.size() * sizeof(float),
                           cudaMemcpyDeviceToHost) != cudaSuccess) {
                ok = false;
            } else {
                for (size_t mi = 0u; mi < matrices_.size(); ++mi) {
                    if (!matrices_[mi].strips.empty() && matrices_[mi].dst_scale2_host) {
                        *matrices_[mi].dst_scale2_host = h_s2[mi];
                    }
                }
            }
        }
        matrices_.clear();
        return ok;
    }

private:
    std::vector<QuantNvfp4Matrix> matrices_;
};

thread_local BulkCopyQueue*   tl_copy_q      = nullptr;
thread_local Mxfp8QuantQueue* tl_quant_q     = nullptr;
thread_local Nvfp4QuantQueue* tl_nvfp4_q     = nullptr;
thread_local bool             tl_nvfp4_wht16 = false;

struct ScopedWht16 {
    bool prev;
    explicit ScopedWht16(bool enable) : prev(tl_nvfp4_wht16) { tl_nvfp4_wht16 = enable; }
    ~ScopedWht16() { tl_nvfp4_wht16 = prev; }
};

struct ScopedLoadBatch {
    BulkCopyQueue*   prev_copy;
    Mxfp8QuantQueue* prev_quant;
    Nvfp4QuantQueue* prev_nvfp4;
    ScopedLoadBatch(BulkCopyQueue* c, Mxfp8QuantQueue* q, Nvfp4QuantQueue* n4)
        : prev_copy(tl_copy_q), prev_quant(tl_quant_q), prev_nvfp4(tl_nvfp4_q) {
        tl_copy_q  = c;
        tl_quant_q = q;
        tl_nvfp4_q = n4;
    }
    ~ScopedLoadBatch() {
        tl_copy_q  = prev_copy;
        tl_quant_q = prev_quant;
        tl_nvfp4_q = prev_nvfp4;
    }
};

/* Wave 23A: Block-16 Randomized Hadamard Transform (WHT-16 / DENSEW4R1) toggle for NVFP4 dense weights.
 * SPARKLES_M5_DENSE_WHT16=0|1 (default 1); optional per-family bitmask SPARKLES_M5_DENSE_WHT16_MASK:
 *   bit 0 (1):  Dense MLP up_proj (mlp_up_proj)
 *   bit 1 (2):  gdp_out_proj
 *   bit 2 (4):  gdp_in_proj
 *   bit 3 (8):  Shared expert up_proj (shared_up_proj)
 *   bit 4 (16): Attention QKV/O (when SPARKLES_M5_NVFP4_ATTN=1)
 *   bit 5 (32): Dense MLP down_proj (mlp_down_proj)
 *   bit 6 (64): Shared expert down_proj (shared_down_proj)
 * Default mask = (32u | 64u) = 96u (all unnormalized Clamped-ReLU^2 down-projections: 36 shared_down_proj
 * + 4 mlp_down_proj), where WHT-16 smooths sparse squared activation spikes and strictly tightens both
 * Short NLL (-0.00133) and 32K NLL (-0.00218) at zero decode/prefill overhead and zero extra VRAM. */
bool m5_dense_wht16_enabled() {
    const char* env = std::getenv("SPARKLES_M5_DENSE_WHT16");
    if (!env || env[0] == '\0') return true;
    return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
           std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
}

uint32_t m5_dense_wht16_mask() {
    if (!m5_dense_wht16_enabled()) return 0u;
    const char* env = std::getenv("SPARKLES_M5_DENSE_WHT16_MASK");
    if (!env || env[0] == '\0') return (32u | 64u);
    return (uint32_t)std::strtoul(env, nullptr, 0);
}

/* Canonical R5 --dense-mode nvfp4 policy toggle for full-attention QKV/O projections:
 * default keeps attention QKV/O protected in Tier-1 MXFP8 unless SPARKLES_M5_NVFP4_ATTN=1.
 * Has zero effect on opt-in --dense-mode fp8 (attention always uses Tier-1 MXFP8). */
bool m5_nvfp4_quant_attn_enabled() {
    const char* env = std::getenv("SPARKLES_M5_NVFP4_ATTN");
    return (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0);
}

constexpr uint32_t kCheckpointMagic     = 0x4D35434Bu; /* "M5CK" */
constexpr uint32_t kCheckpointVersionV1 = 1u;
constexpr uint32_t kCheckpointVersion   = 2u;

uint64_t fnv1a_update(uint64_t h, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        h ^= (v >> (i * 8)) & 0xFFull;
        h *= 1099511628211ull;
    }
    return h;
}

size_t kv_page_data_bytes(const M5ModelConfig& cfg, bool kv_fp8) {
    return (size_t)M5_KV_PAGE_TOKENS * cfg.head_dim * (kv_fp8 ? 1u : 2u);
}

size_t kv_page_scale_bytes(const M5ModelConfig& cfg, bool kv_fp8) {
    return kv_fp8 ? (size_t)M5_KV_PAGE_TOKENS * (cfg.head_dim / 32u) * sizeof(float) : 0u;
}

size_t kv_page_idx_bytes(const M5ModelConfig& cfg, bool idx_fp8) {
    return (cfg.index_topk > 0u)
        ? (size_t)M5_KV_PAGE_TOKENS * cfg.index_head_dim * (idx_fp8 ? 1u : 2u)
        : 0u;
}

size_t kv_page_idx_scale_bytes(const M5ModelConfig& cfg, bool idx_fp8) {
    return (cfg.index_topk > 0u && idx_fp8)
        ? (size_t)M5_KV_PAGE_TOKENS * (cfg.index_head_dim / 32u) * sizeof(float)
        : 0u;
}

/* Bound d_sdsa_scores scratch to <= 256 MiB even at max_ctx = 1,048,576
 * (64 rows x 1,048,576 x 4 B = 256 MiB instead of 16.0 GiB!), while keeping
 * full max_T rows at max_ctx <= 16,384 (zero extra launches on 4K-16K ctx)
 * and at least max(64, max_batch) rows for batched decode/verify graphs. */
constexpr size_t kM5SdsaScoreBudgetBytes = 256ull * 1024ull * 1024ull;

size_t m5_sdsa_score_stride_for_ctx(uint32_t max_ctx) {
    return ((size_t)max_ctx + 3u) & ~size_t(3u);
}

uint32_t m5_sdsa_score_alloc_rows(uint32_t max_T, uint32_t max_batch, uint32_t max_ctx) {
    const size_t stride_elems = m5_sdsa_score_stride_for_ctx(max_ctx);
    const size_t row_bytes    = stride_elems * sizeof(float);
    const uint32_t budget_rows = (row_bytes > 0u)
        ? static_cast<uint32_t>(std::min<size_t>((size_t)max_T, kM5SdsaScoreBudgetBytes / row_bytes))
        : max_T;
    const uint32_t min_rows = std::max<uint32_t>(64u, max_batch);
    return std::min<uint32_t>(max_T, std::max<uint32_t>(min_rows, budget_rows));
}

/* ============================================================================
 * Zero-lcuda VMM Demand-Paged KV & Indexer Backing Store (m5_loader.cu-owned)
 *
 * Stored in a mutex-protected side-table keyed by M5Engine* so M5Engine's
 * struct layout in m5_engine_internal.h stays untouched. Each pool uses
 * sparkles::VmmSlab (cudaGetDriverEntryPointByVersion(..., 12000, ...) with
 * zero libcuda DT_NEEDED and transparent cudaMalloc fallback).
 * ============================================================================ */

struct M5VmmHolder {
    std::vector<std::unique_ptr<sparkles::VmmSlab>> slabs;
    std::vector<sparkles::VmmSlab*>                 kv_data_slabs;     /* k_pools + v_pools */
    std::vector<sparkles::VmmSlab*>                 kv_scale_slabs;    /* k_scale_pools + v_scale_pools */
    std::vector<sparkles::VmmSlab*>                 idx_k_slabs;       /* idx_k_pools */
    std::vector<sparkles::VmmSlab*>                 idx_k_scale_slabs; /* idx_k_scale_pools */
    size_t                                          pg_data_b      = 0u;
    size_t                                          pg_scale_b     = 0u;
    size_t                                          pg_idx_b       = 0u;
    size_t                                          pg_idx_scale_b = 0u;
    uint32_t                                        kv_pool_pages  = 0u;
    std::atomic<uint32_t>                           mapped_pages{0u};
    bool                                            active         = false;
    uint64_t                                        reserved_bytes = 0ull;
    std::atomic<uint64_t>                           mapped_bytes{0ull};
    mutable std::mutex                              op_mu;
};

/* Demand-paged VmmSlab KV backing is ON by default now that m5_engine.cu
 * invokes m5_vmm_ensure_kv_pages_mapped() / m5_vmm_ensure_session_kv_mapped()
 * across set_session_pages, copy_kv_page, prefill, decode, verify, eval_logits,
 * and warmup_serving_graphs. SPARKLES_M5_VMM_DEMAND=0 forces eager full-pool mapping. */
constexpr bool kM5VmmLazyDefault = true;

bool m5_vmm_demand_mode_enabled() {
    const char* env = std::getenv("SPARKLES_M5_VMM_DEMAND");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return kM5VmmLazyDefault;
}

size_t m5_kv_vmm_chunk_for_bytes(size_t bytes) {
    /* 2 MiB-aligned VMM chunk sizing matching GB10 hardware VMM granularity:
     *   - >= 256 MiB slabs: 4 MiB chunks (limits handle count at c32@128K-256K)
     *   - 2..256 MiB slabs: 2 MiB chunks (hardware minimum granularity)
     *   - < 2 MiB slabs: pass 4 MiB so VmmSlab falls back cleanly to cudaMalloc */
    if (bytes >= (256ULL << 20)) return (4ULL << 20);
    if (bytes >= (2ULL << 20))   return (2ULL << 20);
    return (4ULL << 20);
}

std::mutex g_m5_vmm_mu;
std::unordered_map<const M5Engine*, std::unique_ptr<M5VmmHolder>> g_m5_vmm_map;

M5VmmHolder* m5_vmm_lookup(const M5Engine* eng) {
    if (!eng) return nullptr;
    std::lock_guard<std::mutex> lk(g_m5_vmm_mu);
    auto it = g_m5_vmm_map.find(eng);
    return (it != g_m5_vmm_map.end()) ? it->second.get() : nullptr;
}

/* Convert positive power-of-2 (or general positive) FP32 scale to OCP UE8M0 byte:
 *   ue8m0_to_f32(b) = 2^(b - 127) for b in [1..254], 2^-127 for b==0, 0.0f for b==255.
 * Exact bit-for-bit for Mistral-native `qscale_weight` (UE8M0 values stored as F32). */
uint8_t host_f32_to_ue8m0(float v) {
    if (!(v > 0.0f) || !std::isfinite(v)) return 255u;
    uint32_t bits = 0u;
    std::memcpy(&bits, &v, sizeof(bits));
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t man = bits & 0x007FFFFFu;
    if (exp == 0u) return 0u;
    uint32_t e = exp + ((man >= 0x00400000u) ? 1u : 0u);
    if (e > 254u) e = 254u;
    return static_cast<uint8_t>(e);
}

bool read_mxfp8_scales_u8(const M5SafetensorsReader& r,
                          const StTensorInfo* s_info,
                          size_t elem_offset, size_t elem_count,
                          std::vector<uint8_t>& out) {
    if (!s_info || elem_offset + elem_count > s_info->numel()) return false;
    out.resize(elem_count);
    if (s_info->dtype == StDtype::U8) {
        std::memcpy(out.data(), r.data_ptr(s_info) + elem_offset, elem_count);
        return true;
    }
    std::vector<float> sf;
    if (!r.read_slice_as_f32(s_info, elem_offset, elem_count, sf)) return false;
    for (size_t i = 0u; i < elem_count; ++i) {
        out[i] = host_f32_to_ue8m0(sf[i]);
    }
    return true;
}

/* Classify an FP8 (F8_E4M3) scale tensor for a [rows, cols] matrix (or per-expert slice). */
bool classify_fp8_scale(const StTensorInfo* s_info, uint32_t rows, uint32_t cols,
                        uint32_t n_slices, M5WeightFormat& out_fmt) {
    if (!s_info || n_slices == 0u) return false;
    const size_t total = s_info->numel();
    if (total == 1u) {
        out_fmt = M5_WEIGHT_FP8_TENSOR;
        return true;
    }
    if (total % n_slices != 0u) return false;
    const size_t per = total / n_slices;
    const bool is_u8_mxfp8 = (s_info->dtype == StDtype::U8) &&
                             (cols % 32u == 0u) && per == (size_t)rows * (cols / 32u);
    const bool is_fp_mxfp8 = (cols >= 64u && (cols % 32u == 0u) &&
                              per == (size_t)rows * (cols / 32u));
    if (is_u8_mxfp8 || is_fp_mxfp8) {
        out_fmt = M5_WEIGHT_MXFP8;
        return true;
    }
    if (per == 1u) {
        out_fmt = M5_WEIGHT_FP8_TENSOR;
        return true;
    }
    if (per == (size_t)rows) {
        out_fmt = M5_WEIGHT_FP8_CHANNEL;
        return true;
    }
    const size_t b128 = (size_t)((rows + 127u) / 128u) * ((cols + 127u) / 128u);
    if (per == b128) {
        out_fmt = M5_WEIGHT_FP8_BLOCK128;
        return true;
    }
    return false;
}

const StTensorInfo* find_scale_tensor(const M5SafetensorsReader& r, const std::string& prefix,
                                      const char** out_matched_sfx = nullptr) {
    static const char* kSuffixes[] = {
        ".weight_scale", ".qscale_weight", ".weight_scale_inv", "_scale", ".scale"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) {
            if (out_matched_sfx) *out_matched_sfx = suf;
            return t;
        }
    }
    return nullptr;
}

const StTensorInfo* find_scale2_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale_2", "_scale_2", ".scale_2"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
    }
    return nullptr;
}

} /* anonymous namespace */

bool M5Engine::upload_f32(const M5SafetensorsReader& r,
                          const StTensorInfo* info,
                          const float*& dst_ptr) {
    if (!info) return false;
    if (info->dtype == StDtype::F32) {
        float* d = alloc_gpu<float>(info->numel());
        if (!d) return false;
        if (tl_copy_q) {
            tl_copy_q->add(info->shard_idx, info->data_off, info->nbytes, d, 0);
        } else if (cudaMemcpy(d, r.data_ptr(info), info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        dst_ptr = d;
        return true;
    }
    std::vector<float> h;
    if (!r.read_as_f32(info, h)) return false;
    float* d = alloc_gpu<float>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    dst_ptr = d;
    return true;
}

bool M5Engine::upload_bf16(const M5SafetensorsReader& r,
                           const StTensorInfo* info,
                           const __nv_bfloat16*& dst_ptr) {
    if (!info) return false;
    if (info->dtype == StDtype::BF16) {
        __nv_bfloat16* d = alloc_gpu<__nv_bfloat16>(info->numel());
        if (!d) return false;
        if (tl_copy_q) {
            tl_copy_q->add(info->shard_idx, info->data_off, info->nbytes, d, 0);
        } else if (cudaMemcpy(d, r.data_ptr(info), info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        dst_ptr = d;
        return true;
    }
    std::vector<uint16_t> h;
    if (!r.read_as_bf16_u16(info, h)) return false;
    __nv_bfloat16* d = alloc_gpu<__nv_bfloat16>(h.size());
    if (!d) return false;
    if (cudaMemcpy(d, h.data(), h.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    dst_ptr = d;
    return true;
}

bool M5Engine::load_linear(const M5SafetensorsReader& r,
                           const std::string& prefix,
                           uint32_t expected_rows, uint32_t expected_cols,
                           bool allow_nvfp4_quant,
                           M5LinearWeight& out,
                           bool allow_tier2_mxfp8,
                           bool dual_prefill_mxfp8) {
    const StTensorInfo* w_info = r.find_lm(prefix + ".weight");
    if (!w_info) return false;

    const StTensorInfo* s_info  = find_scale_tensor(r, prefix);
    const StTensorInfo* s2_info = find_scale2_tensor(r, prefix);

    out = M5LinearWeight{};
    out.rows = expected_rows;
    out.cols = expected_cols;

    /* 1. Packed FP4 checkpoint (NVFP4 or MXFP4) */
    if (w_info->dtype == StDtype::U8 && s_info != nullptr &&
        w_info->nbytes == (size_t)expected_rows * (expected_cols / 2u)) {
        uint8_t* d_w = alloc_gpu<uint8_t>(w_info->nbytes);
        uint8_t* d_s = alloc_gpu<uint8_t>(s_info->nbytes);
        if (!d_w || !d_s) return false;
        if (tl_copy_q) {
            tl_copy_q->add(w_info->shard_idx, w_info->data_off, w_info->nbytes, d_w, 0);
            tl_copy_q->add(s_info->shard_idx, s_info->data_off, s_info->nbytes, d_s, 0);
        } else if (cudaMemcpy(d_w, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess ||
                   cudaMemcpy(d_s, r.data_ptr(s_info), s_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.data  = d_w;
        out.scale = d_s;
        if (s2_info != nullptr || s_info->nbytes == (size_t)expected_rows * (expected_cols / 16u)) {
            out.format = M5_WEIGHT_NVFP4;
            if (s2_info != nullptr) {
                std::vector<float> s2;
                if (r.read_as_f32(s2_info, s2) && !s2.empty()) out.scale2 = s2[0];
            }
        } else {
            out.format = M5_WEIGHT_MXFP4;
        }
        return true;
    }

    /* 2. FP8 checkpoint: MXFP8 (UE8M0 block-32) or ModelOpt/vLLM FP8 (per-tensor / per-channel / block-128) */
    if (w_info->dtype == StDtype::F8_E4M3 &&
        w_info->nbytes == (size_t)expected_rows * expected_cols) {
        M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
        if (s_info != nullptr) {
            if (!classify_fp8_scale(s_info, expected_rows, expected_cols, 1u, fp8_fmt)) {
                return false;
            }
        }

        const bool want_nvfp4 = allow_nvfp4_quant && (expected_cols % 16u == 0u) &&
                                (opts.dense_mode == M5_DENSE_NVFP4);
        if (want_nvfp4) {
            uint8_t* d_e4 = nullptr;
            uint8_t* d_su = nullptr;
            float*   d_sf = nullptr;
            __nv_bfloat16* d_bf16 = nullptr;
            float*   d_s2 = nullptr;
            float s_tensor = 1.0f;
            bool ok = (cudaMalloc(&d_e4, w_info->nbytes) == cudaSuccess) &&
                      (cudaMalloc(&d_bf16, (size_t)expected_rows * expected_cols * sizeof(__nv_bfloat16)) == cudaSuccess) &&
                      (cudaMalloc(&d_s2, sizeof(float)) == cudaSuccess);
            if (ok) cudaMemcpy(d_e4, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice);
            if (ok && fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                std::vector<uint8_t> su_h;
                ok = read_mxfp8_scales_u8(r, s_info, 0u, s_info->numel(), su_h) &&
                     (cudaMalloc(&d_su, su_h.size()) == cudaSuccess);
                if (ok) cudaMemcpy(d_su, su_h.data(), su_h.size(), cudaMemcpyHostToDevice);
            } else if (ok && fp8_fmt == M5_WEIGHT_FP8_TENSOR && s_info) {
                std::vector<float> sf;
                if (r.read_as_f32(s_info, sf) && !sf.empty()) s_tensor = sf[0];
            } else if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && s_info) {
                std::vector<float> sf;
                ok = r.read_as_f32(s_info, sf) && (cudaMalloc(&d_sf, sf.size() * sizeof(float)) == cudaSuccess);
                if (ok) cudaMemcpy(d_sf, sf.data(), sf.size() * sizeof(float), cudaMemcpyHostToDevice);
            }

            uint8_t* d_pk = ok ? alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 2u)) : nullptr;
            uint8_t* d_sc = ok ? alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 16u)) : nullptr;
            ok = ok && d_pk && d_sc;
            const bool     use_wht16  = tl_nvfp4_wht16 && ((expected_cols % 16u) == 0u);
            const uint32_t wht16_seed = use_wht16 ? M5_WHT16_DEFAULT_SEED : 0u;
            float h_s2 = 1.0f;
            if (ok) {
                launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                           d_bf16, expected_rows, expected_cols, false, stream);
                launch_quantize_bf16_to_nvfp4(d_bf16, d_pk, d_sc, d_s2, expected_rows, expected_cols, stream,
                                              use_wht16, wht16_seed);
                cudaMemcpyAsync(&h_s2, d_s2, sizeof(float), cudaMemcpyDeviceToHost, stream);
                cudaStreamSynchronize(stream);
            }
            if (d_e4) cudaFree(d_e4);
            if (d_su) cudaFree(d_su);
            if (d_sf) cudaFree(d_sf);
            if (d_bf16) cudaFree(d_bf16);
            if (d_s2) cudaFree(d_s2);
            if (!ok) return false;
            out.format     = M5_WEIGHT_NVFP4;
            out.data       = d_pk;
            out.scale      = d_sc;
            out.scale2     = h_s2;
            out.wht16_rht  = use_wht16;
            out.wht16_seed = wht16_seed;
            return true;
        }

        uint8_t* d_w = alloc_gpu<uint8_t>(w_info->nbytes);
        if (!d_w) return false;
        if (tl_copy_q) {
            tl_copy_q->add(w_info->shard_idx, w_info->data_off, w_info->nbytes, d_w, 0);
        } else if (cudaMemcpy(d_w, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.format = fp8_fmt;
        out.data   = d_w;
        if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
            if (s_info->dtype == StDtype::U8) {
                uint8_t* d_s = alloc_gpu<uint8_t>(s_info->nbytes);
                if (!d_s) return false;
                if (tl_copy_q) {
                    tl_copy_q->add(s_info->shard_idx, s_info->data_off, s_info->nbytes, d_s, 0);
                } else if (cudaMemcpy(d_s, r.data_ptr(s_info), s_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    return false;
                }
                out.scale = d_s;
            } else {
                std::vector<uint8_t> su_h;
                if (!read_mxfp8_scales_u8(r, s_info, 0u, s_info->numel(), su_h)) return false;
                uint8_t* d_s = alloc_gpu<uint8_t>(su_h.size());
                if (!d_s) return false;
                if (cudaMemcpy(d_s, su_h.data(), su_h.size(), cudaMemcpyHostToDevice) != cudaSuccess) return false;
                out.scale = d_s;
            }
        } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR) {
            out.scale2 = 1.0f;
            if (s_info) {
                std::vector<float> sf;
                if (r.read_as_f32(s_info, sf) && !sf.empty()) out.scale2 = sf[0];
            }
        } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && s_info) {
            if (!upload_f32(r, s_info, out.scale_f32)) return false;
        }
        return true;
    }

    /* 3. BF16 / F32 / F16 checkpoint */
    const size_t expected_elems = (size_t)expected_rows * expected_cols;
    if (w_info->numel() != expected_elems) return false;

    /* 3a. Canonical R5 --dense-mode nvfp4 (M5_DENSE_NVFP4 -> M5_WEIGHT_NVFP4):
     *   - Quantizes large native BF16 dense projections (GDP in/out_proj, shared experts,
     *     dense MLP, and optionally attention QKV/O) on GPU to per-group MSE-optimal
     *     block-16 NVFP4 via the offset-sorted multi-threaded Nvfp4QuantQueue.
     *   - Protected projections (allow_nvfp4_quant == false: lm_head, indexer.wq_b,
     *     MTP qscale projections, and attention QKV/O when opted out) fall through to 3b
     *     so they stay in high-precision MXFP8 rather than bloating back to BF16!
     *   - Native packed MXFP4 routed experts are NEVER touched (handled in load_experts). */
    if (allow_nvfp4_quant && (expected_cols % 16u == 0u) && opts.dense_mode == M5_DENSE_NVFP4) {
        uint8_t* d_pk = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 2u));
        uint8_t* d_sc = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 16u));
        if (!d_pk || !d_sc) return false;
        const bool     use_wht16  = tl_nvfp4_wht16;
        const uint32_t wht16_seed = use_wht16 ? M5_WHT16_DEFAULT_SEED : 0u;
        out.format     = M5_WEIGHT_NVFP4;
        out.data       = d_pk;
        out.scale      = d_sc;
        out.scale2     = 1.0f;
        out.wht16_rht  = use_wht16;
        out.wht16_seed = wht16_seed;
        /* Wave 20.1: Dual-resident prefill-only MXFP8 companion (used strictly when T >= 64 & K % 128 == 0). */
        if (dual_prefill_mxfp8 && (expected_cols % 128u == 0u)) {
            const bool has_tier1_qscale = (s_info != nullptr &&
                                           s_info->numel() == (size_t)expected_rows * (expected_cols / 32u));
            uint8_t* d_e4_p = alloc_gpu<uint8_t>(expected_elems);
            uint8_t* d_sc_p = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 32u));
            if (!d_e4_p || !d_sc_p) return false;
            out.prefill_mxfp8_data  = d_e4_p;
            out.prefill_mxfp8_scale = d_sc_p;
            const StTensorInfo* use_s = has_tier1_qscale ? s_info : nullptr;
            if (tl_quant_q) {
                tl_quant_q->add(w_info, use_s, 0u, expected_rows, expected_cols, d_e4_p, d_sc_p);
            } else {
                Mxfp8QuantQueue local_q;
                local_q.add(w_info, use_s, 0u, expected_rows, expected_cols, d_e4_p, d_sc_p);
                if (!local_q.flush(r, stream)) return false;
            }
        }
        if (tl_nvfp4_q) {
            tl_nvfp4_q->add_matrix(w_info, expected_rows, expected_cols, d_pk, d_sc, &out.scale2,
                                   use_wht16, wht16_seed);
            return true;
        }
        Nvfp4QuantQueue local_n4;
        local_n4.add_matrix(w_info, expected_rows, expected_cols, d_pk, d_sc, &out.scale2,
                            use_wht16, wht16_seed);
        return local_n4.flush(r, stream);
    }

    /* 3b. Opt-in --dense-mode fp8 (M5_DENSE_FP8 -> M5_WEIGHT_MXFP8) and MXFP8 protection
     *     for sensitive projections (attention QKV/O, lm_head, indexer.wq_b, MTP qscale) in M5_DENSE_NVFP4:
     *   - Tier 1: shipped block-32 qscale_weight [rows, cols/32] (attn wq/wk/wv/wo,
     *     indexer.wq_b, dense MLP w1/w2, shared experts w1/w2, MTP qscale projections)
     *   - Tier 2: unscaled dense projections (GDP in/out_proj, output.weight LM head)
     *   - Sensitive projections without qscale (routed_expert_{down,up}_proj,
     *     indexer.{wk,weights_proj}) stay in BF16. */
    if ((opts.dense_mode == M5_DENSE_FP8 || opts.dense_mode == M5_DENSE_NVFP4) && (expected_cols % 32u == 0u)) {
        const bool has_tier1_qscale = (s_info != nullptr &&
                                       s_info->numel() == (size_t)expected_rows * (expected_cols / 32u));
        const bool allow_tier2_auto = allow_nvfp4_quant || allow_tier2_mxfp8 || (prefix == "lm_head");
        if (has_tier1_qscale || allow_tier2_auto) {
            uint8_t* d_e4 = alloc_gpu<uint8_t>(expected_elems);
            uint8_t* d_sc = alloc_gpu<uint8_t>((size_t)expected_rows * (expected_cols / 32u));
            if (!d_e4 || !d_sc) return false;
            out.format = M5_WEIGHT_MXFP8;
            out.data   = d_e4;
            out.scale  = d_sc;
            const StTensorInfo* use_s = has_tier1_qscale ? s_info : nullptr;
            if (tl_quant_q) {
                tl_quant_q->add(w_info, use_s, 0u, expected_rows, expected_cols, d_e4, d_sc);
                return true;
            }
            Mxfp8QuantQueue local_q;
            local_q.add(w_info, use_s, 0u, expected_rows, expected_cols, d_e4, d_sc);
            return local_q.flush(r, stream);
        }
    }

    /* 3c. Direct BF16 upload (zero std::vector double-copy when checkpoint is native BF16!) */
    __nv_bfloat16* d_w = alloc_gpu<__nv_bfloat16>(expected_elems);
    if (!d_w) return false;
    if (w_info->dtype == StDtype::BF16) {
        if (tl_copy_q) {
            tl_copy_q->add(w_info->shard_idx, w_info->data_off, w_info->nbytes, d_w, 0);
        } else if (cudaMemcpy(d_w, r.data_ptr(w_info), w_info->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    } else {
        std::vector<uint16_t> h_bf16;
        if (!r.read_as_bf16_u16(w_info, h_bf16) || h_bf16.size() != expected_elems) {
            return false;
        }
        if (cudaMemcpy(d_w, h_bf16.data(), expected_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    out.format = M5_WEIGHT_BF16;
    out.data   = d_w;
    return true;
}

bool M5Engine::load_experts(const M5SafetensorsReader& r,
                            const std::string& moe_prefix,
                            uint32_t n_exp, uint32_t latent_dim, uint32_t inter_dim,
                            M5ExpertWeights& out) {
    out = M5ExpertWeights{};
    out.n_experts  = n_exp;
    out.latent_dim = latent_dim;
    out.inter_dim  = inter_dim;

    const StTensorInfo* st_up   = r.find_lm(moe_prefix + ".experts.up_proj");
    if (!st_up) st_up = r.find_lm(moe_prefix + ".experts.up_proj.weight");
    const StTensorInfo* st_down = r.find_lm(moe_prefix + ".experts.down_proj");
    if (!st_down) st_down = r.find_lm(moe_prefix + ".experts.down_proj.weight");

    const StTensorInfo* pe0_hf  = (!st_up) ? r.find_lm(moe_prefix + ".experts.0.up_proj.weight") : nullptr;
    const StTensorInfo* pe0_mis = (!st_up && !pe0_hf) ? r.find_lm(moe_prefix + ".experts.0.w1.weight") : nullptr;
    const StTensorInfo* pe0_up  = pe0_hf ? pe0_hf : pe0_mis;
    const bool is_native_packed_fp4 =
        (st_up && st_down && st_up->dtype == StDtype::U8) ||
        (pe0_up && pe0_up->dtype == StDtype::U8 &&
         pe0_up->nbytes == (size_t)inter_dim * (latent_dim / 2u));

    const bool do_nvfp4_quant = !is_native_packed_fp4 && opts.quantize_experts_nvfp4 &&
                                (latent_dim % 16u == 0u) && (inter_dim % 16u == 0u);

    /* Reusable 1-expert GPU staging helper (< 16 MiB transient peak for Nano, < 42 MiB for Flash!) */
    const size_t exp_elems = (size_t)inter_dim * latent_dim;
    const size_t est_bytes = is_native_packed_fp4
        ? ((size_t)n_exp * (inter_dim * (latent_dim / 2u + latent_dim / 32u) +
                            latent_dim * (inter_dim / 2u + inter_dim / 32u)))
        : (do_nvfp4_quant
            ? ((size_t)n_exp * (inter_dim * (latent_dim / 2u + latent_dim / 16u) +
                                latent_dim * (inter_dim / 2u + inter_dim / 16u)) +
               2u * (size_t)n_exp * sizeof(float))
            : (2u * (size_t)n_exp * exp_elems * sizeof(__nv_bfloat16)));
    const int exp_dev = pick_expert_device(est_bytes);

    auto detect_transposed_3d = [](const StTensorInfo* info, uint32_t E, uint32_t out_d, uint32_t in_d) -> bool {
        if (!info || info->shape.size() != 3u || out_d == in_d) return false;
        return ((uint32_t)info->shape[0] == E &&
                (uint32_t)info->shape[1] == in_d &&
                (uint32_t)info->shape[2] == out_d);
    };
    auto detect_transposed_2d = [](const StTensorInfo* info, uint32_t out_d, uint32_t in_d) -> bool {
        if (!info || info->shape.size() != 2u || out_d == in_d) return false;
        return ((uint32_t)info->shape[0] == in_d && (uint32_t)info->shape[1] == out_d);
    };

    /* Stream ONE stacked projection [E, out_d, in_d] (or transposed [E, in_d, out_d]) into NVFP4
     * from BF16 / F16 / F32 / MXFP8 / FP8 (tensor/channel/block-128) with ~1-expert transient RAM! */
    auto stream_stacked_to_nvfp4 = [&](const StTensorInfo* w_info,
                                       const StTensorInfo* s_info,
                                       uint32_t E, uint32_t out_d, uint32_t in_d,
                                       bool transposed,
                                       const void*& dst_data,
                                       const uint8_t*& dst_scale,
                                       const float*& dst_scale2) -> bool {
        const uint32_t src_r = transposed ? in_d : out_d;
        const uint32_t src_c = transposed ? out_d : in_d;
        uint8_t* d_pk = alloc_gpu_on_device<uint8_t>((size_t)E * out_d * (in_d / 2u), exp_dev);
        uint8_t* d_sc = alloc_gpu_on_device<uint8_t>((size_t)E * out_d * (in_d / 16u), exp_dev);
        float*   d_s2 = alloc_gpu_on_device<float>(E, exp_dev);
        if (!d_pk || !d_sc || !d_s2) return false;

        __nv_bfloat16* d_bf16_a = nullptr;
        __nv_bfloat16* d_bf16_b = nullptr;
        uint8_t*       d_e4     = nullptr;
        uint8_t*       d_su     = nullptr;
        float*         d_sf     = nullptr;
        bool ok = (cudaMalloc(&d_bf16_a, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        if (ok && transposed && w_info->dtype != StDtype::F8_E4M3) {
            ok = (cudaMalloc(&d_bf16_b, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
        }

        M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
        size_t s_per_exp = 0u;
        std::vector<float> all_sf;
        if (ok && w_info->dtype == StDtype::F8_E4M3) {
            ok = (cudaMalloc(&d_e4, exp_elems) == cudaSuccess);
            if (ok && s_info) {
                ok = classify_fp8_scale(s_info, src_r, src_c, E, fp8_fmt);
                if (ok && fp8_fmt == M5_WEIGHT_MXFP8) {
                    s_per_exp = (size_t)src_r * (src_c / 32u);
                    ok = (cudaMalloc(&d_su, s_per_exp) == cudaSuccess);
                } else if (ok) {
                    ok = r.read_as_f32(s_info, all_sf);
                    s_per_exp = (all_sf.size() == 1u) ? 1u : (all_sf.size() / E);
                    if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128)) {
                        ok = (cudaMalloc(&d_sf, s_per_exp * sizeof(float)) == cudaSuccess);
                    }
                }
            }
        }

        std::vector<uint16_t> h_slice;
        for (uint32_t e = 0u; e < E && ok; ++e) {
            if (w_info->dtype == StDtype::F8_E4M3) {
                cudaMemcpyAsync(d_e4, r.data_ptr(w_info) + (size_t)e * exp_elems, exp_elems,
                                cudaMemcpyHostToDevice, stream);
                float s_tensor = 1.0f;
                if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                    std::vector<uint8_t> su_h;
                    if (!read_mxfp8_scales_u8(r, s_info, (size_t)e * s_per_exp, s_per_exp, su_h)) {
                        ok = false; break;
                    }
                    cudaMemcpy(d_su, su_h.data(), s_per_exp, cudaMemcpyHostToDevice);
                } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR && !all_sf.empty()) {
                    s_tensor = (all_sf.size() == 1u) ? all_sf[0] : all_sf[e];
                } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && !all_sf.empty()) {
                    cudaMemcpyAsync(d_sf, all_sf.data() + (size_t)e * s_per_exp, s_per_exp * sizeof(float),
                                    cudaMemcpyHostToDevice, stream);
                }
                launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                           d_bf16_a, src_r, src_c, transposed, stream);
            } else {
                if (!r.read_slice_as_bf16_u16(w_info, (size_t)e * exp_elems, exp_elems, h_slice)) {
                    ok = false; break;
                }
                if (transposed) {
                    cudaMemcpyAsync(d_bf16_b, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                    launch_transpose_bf16(d_bf16_b, d_bf16_a, src_r, src_c, stream);
                } else {
                    cudaMemcpyAsync(d_bf16_a, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                }
            }
            launch_quantize_bf16_to_nvfp4(
                d_bf16_a,
                d_pk + (size_t)e * out_d * (in_d / 2u),
                d_sc + (size_t)e * out_d * (in_d / 16u),
                d_s2 + e, out_d, in_d, stream);
            cudaStreamSynchronize(stream);
        }

        if (d_bf16_a) cudaFree(d_bf16_a);
        if (d_bf16_b) cudaFree(d_bf16_b);
        if (d_e4)     cudaFree(d_e4);
        if (d_su)     cudaFree(d_su);
        if (d_sf)     cudaFree(d_sf);
        if (!ok) return false;
        dst_data   = d_pk;
        dst_scale  = d_sc;
        dst_scale2 = d_s2;
        return true;
    };

    if (st_up && st_down) {
        const StTensorInfo* st_up_s    = find_scale_tensor(r, moe_prefix + ".experts.up_proj");
        const StTensorInfo* st_down_s  = find_scale_tensor(r, moe_prefix + ".experts.down_proj");
        const StTensorInfo* st_up_s2   = find_scale2_tensor(r, moe_prefix + ".experts.up_proj");
        const StTensorInfo* st_down_s2 = find_scale2_tensor(r, moe_prefix + ".experts.down_proj");

        const bool up_T   = detect_transposed_3d(st_up,   n_exp, inter_dim,  latent_dim);
        const bool down_T = detect_transposed_3d(st_down, n_exp, latent_dim, inter_dim);

        /* Case A: Pre-packed FP4 (NVFP4 / MXFP4) — keep native packed weights directly */
        if (st_up->dtype == StDtype::U8 && st_up_s && st_down_s) {
            uint8_t* d_u  = alloc_gpu_on_device<uint8_t>(st_up->nbytes, exp_dev);
            uint8_t* d_us = alloc_gpu_on_device<uint8_t>(st_up_s->nbytes, exp_dev);
            uint8_t* d_d  = alloc_gpu_on_device<uint8_t>(st_down->nbytes, exp_dev);
            uint8_t* d_ds = alloc_gpu_on_device<uint8_t>(st_down_s->nbytes, exp_dev);
            if (!d_u || !d_us || !d_d || !d_ds) return false;
            if (tl_copy_q) {
                tl_copy_q->add(st_up->shard_idx,     st_up->data_off,     st_up->nbytes,     d_u,  exp_dev);
                tl_copy_q->add(st_up_s->shard_idx,   st_up_s->data_off,   st_up_s->nbytes,   d_us, exp_dev);
                tl_copy_q->add(st_down->shard_idx,   st_down->data_off,   st_down->nbytes,   d_d,  exp_dev);
                tl_copy_q->add(st_down_s->shard_idx, st_down_s->data_off, st_down_s->nbytes, d_ds, exp_dev);
            } else {
                cudaMemcpy(d_u,  r.data_ptr(st_up),     st_up->nbytes,     cudaMemcpyDefault);
                cudaMemcpy(d_us, r.data_ptr(st_up_s),   st_up_s->nbytes,   cudaMemcpyDefault);
                cudaMemcpy(d_d,  r.data_ptr(st_down),   st_down->nbytes,   cudaMemcpyDefault);
                cudaMemcpy(d_ds, r.data_ptr(st_down_s), st_down_s->nbytes, cudaMemcpyDefault);
            }

            out.up_data = d_u; out.up_scale = d_us;
            out.down_data = d_d; out.down_scale = d_ds;
            if (st_up_s2 || st_up_s->nbytes == (size_t)n_exp * inter_dim * (latent_dim / 16u)) {
                out.format = M5_WEIGHT_NVFP4;
                if (st_up_s2)   upload_f32(r, st_up_s2, out.up_scale2);
                if (st_down_s2) upload_f32(r, st_down_s2, out.down_scale2);
            } else {
                out.format = M5_WEIGHT_MXFP4;
            }
            expert_format = out.format;
            return true;
        }

        /* Case B: Streaming NVFP4 quantization from ANY BF16/F16/F32/MXFP8/FP8 (normal or transposed) */
        if (do_nvfp4_quant) {
            bool ok = stream_stacked_to_nvfp4(st_up, st_up_s, n_exp, inter_dim, latent_dim, up_T,
                                              out.up_data, out.up_scale, out.up_scale2) &&
                      stream_stacked_to_nvfp4(st_down, st_down_s, n_exp, latent_dim, inter_dim, down_T,
                                              out.down_data, out.down_scale, out.down_scale2);
            out.format = M5_WEIGHT_NVFP4;
            expert_format = M5_WEIGHT_NVFP4;
            return ok;
        }

        /* Case C: Native FP8 / MXFP8 stacked experts (when not transposed) */
        if (st_up->dtype == StDtype::F8_E4M3 && st_down->dtype == StDtype::F8_E4M3 && !up_T && !down_T) {
            M5WeightFormat u_fmt = M5_WEIGHT_FP8_TENSOR;
            M5WeightFormat d_fmt = M5_WEIGHT_FP8_TENSOR;
            if (st_up_s && !classify_fp8_scale(st_up_s, inter_dim, latent_dim, n_exp, u_fmt)) return false;
            if (st_down_s && !classify_fp8_scale(st_down_s, latent_dim, inter_dim, n_exp, d_fmt)) return false;
            if (u_fmt == d_fmt) {
                uint8_t* d_u = alloc_gpu<uint8_t>(st_up->nbytes);
                uint8_t* d_d = alloc_gpu<uint8_t>(st_down->nbytes);
                if (!d_u || !d_d) return false;
                cudaMemcpy(d_u, r.data_ptr(st_up),   st_up->nbytes,   cudaMemcpyHostToDevice);
                cudaMemcpy(d_d, r.data_ptr(st_down), st_down->nbytes, cudaMemcpyHostToDevice);
                out.format    = u_fmt;
                out.up_data   = d_u;
                out.down_data = d_d;
                if (u_fmt == M5_WEIGHT_MXFP8 && st_up_s && st_down_s) {
                    std::vector<uint8_t> us_h, ds_h;
                    if (!read_mxfp8_scales_u8(r, st_up_s, 0u, st_up_s->numel(), us_h) ||
                        !read_mxfp8_scales_u8(r, st_down_s, 0u, st_down_s->numel(), ds_h)) return false;
                    uint8_t* d_us = alloc_gpu_on_device<uint8_t>(us_h.size(), exp_dev);
                    uint8_t* d_ds = alloc_gpu_on_device<uint8_t>(ds_h.size(), exp_dev);
                    if (!d_us || !d_ds) return false;
                    cudaMemcpy(d_us, us_h.data(), us_h.size(), cudaMemcpyDefault);
                    cudaMemcpy(d_ds, ds_h.data(), ds_h.size(), cudaMemcpyDefault);
                    out.up_scale = d_us; out.down_scale = d_ds;
                } else if (u_fmt == M5_WEIGHT_FP8_TENSOR) {
                    auto upload_per_exp_scalar = [&](const StTensorInfo* si, const float*& dst) -> bool {
                        std::vector<float> v(n_exp, 1.0f);
                        if (si) {
                            std::vector<float> raw_s;
                            if (!r.read_as_f32(si, raw_s)) return false;
                            if (raw_s.size() == 1u) std::fill(v.begin(), v.end(), raw_s[0]);
                            else if (raw_s.size() == n_exp) v = std::move(raw_s);
                            else return false;
                        }
                        float* dp = alloc_gpu<float>(n_exp);
                        if (!dp) return false;
                        cudaMemcpy(dp, v.data(), n_exp * sizeof(float), cudaMemcpyHostToDevice);
                        dst = dp;
                        return true;
                    };
                    if (!upload_per_exp_scalar(st_up_s, out.up_scale2) ||
                        !upload_per_exp_scalar(st_down_s, out.down_scale2)) return false;
                } else if ((u_fmt == M5_WEIGHT_FP8_CHANNEL || u_fmt == M5_WEIGHT_FP8_BLOCK128) && st_up_s && st_down_s) {
                    if (!upload_f32(r, st_up_s, out.up_scale_f32) ||
                        !upload_f32(r, st_down_s, out.down_scale_f32)) return false;
                }
                expert_format = out.format;
                return true;
            }
        }

        /* Case D: Streaming BF16 upload (handles normal/transposed BF16/F16/F32 and transposed FP8 fallback) */
        auto stream_stacked_to_bf16 = [&](const StTensorInfo* w_info, const StTensorInfo* s_info,
                                          uint32_t E, uint32_t out_d, uint32_t in_d, bool transposed,
                                          const void*& dst_data) -> bool {
            const uint32_t src_r = transposed ? in_d : out_d;
            const uint32_t src_c = transposed ? out_d : in_d;
            __nv_bfloat16* d_all = alloc_gpu_on_device<__nv_bfloat16>((size_t)E * exp_elems, exp_dev);
            if (!d_all) return false;

            if (w_info->dtype == StDtype::BF16 && !transposed) {
                /* Zero-host-copy bulk upload */
                if (tl_copy_q) {
                    tl_copy_q->add(w_info->shard_idx, w_info->data_off, (size_t)E * exp_elems * 2u, d_all, exp_dev);
                } else {
                    cudaMemcpy(d_all, r.data_ptr(w_info), (size_t)E * exp_elems * 2u, cudaMemcpyDefault);
                }
                dst_data = d_all;
                return true;
            }

            __nv_bfloat16* d_tmp = nullptr;
            uint8_t* d_e4 = nullptr;
            uint8_t* d_su = nullptr;
            float*   d_sf = nullptr;
            M5WeightFormat fp8_fmt = M5_WEIGHT_FP8_TENSOR;
            size_t s_per_exp = 0u;
            std::vector<float> all_sf;
            bool ok = true;
            if (w_info->dtype == StDtype::F8_E4M3) {
                ok = (cudaMalloc(&d_e4, exp_elems) == cudaSuccess);
                if (ok && s_info) {
                    ok = classify_fp8_scale(s_info, src_r, src_c, E, fp8_fmt);
                    if (ok && fp8_fmt == M5_WEIGHT_MXFP8) {
                        s_per_exp = (size_t)src_r * (src_c / 32u);
                        ok = (cudaMalloc(&d_su, s_per_exp) == cudaSuccess);
                    } else if (ok) {
                        ok = r.read_as_f32(s_info, all_sf);
                        s_per_exp = (all_sf.size() == 1u) ? 1u : (all_sf.size() / E);
                        if (ok && (fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128)) {
                            ok = (cudaMalloc(&d_sf, s_per_exp * sizeof(float)) == cudaSuccess);
                        }
                    }
                }
            } else if (transposed) {
                ok = (cudaMalloc(&d_tmp, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);
            }

            std::vector<uint16_t> h_slice;
            for (uint32_t e = 0u; e < E && ok; ++e) {
                __nv_bfloat16* dst_e = d_all + (size_t)e * exp_elems;
                if (w_info->dtype == StDtype::F8_E4M3) {
                    cudaMemcpyAsync(d_e4, r.data_ptr(w_info) + (size_t)e * exp_elems, exp_elems,
                                    cudaMemcpyHostToDevice, stream);
                    float s_tensor = 1.0f;
                    if (fp8_fmt == M5_WEIGHT_MXFP8 && s_info) {
                        std::vector<uint8_t> su_h;
                        if (!read_mxfp8_scales_u8(r, s_info, (size_t)e * s_per_exp, s_per_exp, su_h)) {
                            ok = false; break;
                        }
                        cudaMemcpy(d_su, su_h.data(), s_per_exp, cudaMemcpyHostToDevice);
                    } else if (fp8_fmt == M5_WEIGHT_FP8_TENSOR && !all_sf.empty()) {
                        s_tensor = (all_sf.size() == 1u) ? all_sf[0] : all_sf[e];
                    } else if ((fp8_fmt == M5_WEIGHT_FP8_CHANNEL || fp8_fmt == M5_WEIGHT_FP8_BLOCK128) && !all_sf.empty()) {
                        cudaMemcpyAsync(d_sf, all_sf.data() + (size_t)e * s_per_exp, s_per_exp * sizeof(float),
                                        cudaMemcpyHostToDevice, stream);
                    }
                    launch_dequant_fp8_to_bf16(d_e4, fp8_fmt, d_su, d_sf, s_tensor,
                                               dst_e, src_r, src_c, transposed, stream);
                } else {
                    if (!r.read_slice_as_bf16_u16(w_info, (size_t)e * exp_elems, exp_elems, h_slice)) {
                        ok = false; break;
                    }
                    if (transposed) {
                        cudaMemcpyAsync(d_tmp, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                        launch_transpose_bf16(d_tmp, dst_e, src_r, src_c, stream);
                    } else {
                        cudaMemcpyAsync(dst_e, h_slice.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                    }
                }
                cudaStreamSynchronize(stream);
            }
            if (d_tmp) cudaFree(d_tmp);
            if (d_e4)  cudaFree(d_e4);
            if (d_su)  cudaFree(d_su);
            if (d_sf)  cudaFree(d_sf);
            if (!ok) return false;
            dst_data = d_all;
            return true;
        };

        bool ok = stream_stacked_to_bf16(st_up, st_up_s, n_exp, inter_dim, latent_dim, up_T, out.up_data) &&
                  stream_stacked_to_bf16(st_down, st_down_s, n_exp, latent_dim, inter_dim, down_T, out.down_data);
        out.format = M5_WEIGHT_BF16;
        expert_format = M5_WEIGHT_BF16;
        return ok;
    }

    /* Per-expert layout fallback — streamed 1 expert at a time (< 16 MiB transient RAM!)
     * Supports BOTH HF (`experts.<e>.up_proj`/`down_proj`) AND Mistral-native (`experts.<e>.w1`/`w2`),
     * including native packed MXFP4/NVFP4 (`U8` weight + `U8` weight_scale). */
    const bool has_hf_exp  = (r.find_lm(moe_prefix + ".experts.0.up_proj.weight") != nullptr);
    const bool has_mis_exp = !has_hf_exp && (r.find_lm(moe_prefix + ".experts.0.w1.weight") != nullptr);
    if (!has_hf_exp && !has_mis_exp) return false;
    const char* up_sfx = has_mis_exp ? ".w1" : ".up_proj";
    const char* dn_sfx = has_mis_exp ? ".w2" : ".down_proj";

    /* Native zero-copy per-expert packed FP4 fast path (Mistral-native `PackMxfp4RoutedExperts`).
     * Enqueues all 4*n_exp direct-copy U8 weight/scale transfers into the offset-sorted
     * multi-threaded BulkCopyQueue (zero random seeks, zero per-64-expert sync barriers). */
    if (is_native_packed_fp4) {
        const std::string ep0 = moe_prefix + ".experts.0";
        const char* scale_sfx = nullptr;
        const StTensorInfo* s0_up  = find_scale_tensor(r, ep0 + up_sfx, &scale_sfx);
        const StTensorInfo* s2_up0 = find_scale2_tensor(r, ep0 + up_sfx);
        if (!s0_up || s0_up->dtype != StDtype::U8 || !scale_sfx) return false;
        const bool is_nvfp4 = (s2_up0 != nullptr) ||
                              (s0_up->nbytes == (size_t)inter_dim * (latent_dim / 16u));
        const uint32_t blk = is_nvfp4 ? 16u : 32u;
        const size_t up_w_bytes = (size_t)inter_dim  * (latent_dim / 2u);
        const size_t up_s_bytes = (size_t)inter_dim  * (latent_dim / blk);
        const size_t dn_w_bytes = (size_t)latent_dim * (inter_dim  / 2u);
        const size_t dn_s_bytes = (size_t)latent_dim * (inter_dim  / blk);

        uint8_t* d_up_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_w_bytes, exp_dev);
        uint8_t* d_up_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_s_bytes, exp_dev);
        uint8_t* d_dn_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_w_bytes, exp_dev);
        uint8_t* d_dn_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_s_bytes, exp_dev);
        if (!d_up_pk || !d_up_sc || !d_dn_pk || !d_dn_sc) return false;

        std::vector<float> h_up_s2, h_dn_s2;
        if (is_nvfp4) {
            h_up_s2.assign(n_exp, 1.0f);
            h_dn_s2.assign(n_exp, 1.0f);
        }

        BulkCopyQueue local_q;
        BulkCopyQueue* q = tl_copy_q ? tl_copy_q : &local_q;

        const std::string exp_base = moe_prefix + ".experts.";
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const std::string ep = exp_base + std::to_string(e);
            const StTensorInfo* uw = r.find_lm(ep + up_sfx + ".weight");
            const StTensorInfo* us = r.find_lm(ep + up_sfx + scale_sfx);
            if (!us) us = find_scale_tensor(r, ep + up_sfx);
            const StTensorInfo* dw = r.find_lm(ep + dn_sfx + ".weight");
            const StTensorInfo* ds = r.find_lm(ep + dn_sfx + scale_sfx);
            if (!ds) ds = find_scale_tensor(r, ep + dn_sfx);
            if (!uw || !us || !dw || !ds ||
                uw->dtype != StDtype::U8 || us->dtype != StDtype::U8 ||
                dw->dtype != StDtype::U8 || ds->dtype != StDtype::U8 ||
                uw->nbytes != up_w_bytes || us->nbytes != up_s_bytes ||
                dw->nbytes != dn_w_bytes || ds->nbytes != dn_s_bytes) {
                return false;
            }
            q->add(uw->shard_idx, uw->data_off, up_w_bytes, d_up_pk + (size_t)e * up_w_bytes, exp_dev, d_up_pk);
            q->add(us->shard_idx, us->data_off, up_s_bytes, d_up_sc + (size_t)e * up_s_bytes, exp_dev, d_up_sc);
            q->add(dw->shard_idx, dw->data_off, dn_w_bytes, d_dn_pk + (size_t)e * dn_w_bytes, exp_dev, d_dn_pk);
            q->add(ds->shard_idx, ds->data_off, dn_s_bytes, d_dn_sc + (size_t)e * dn_s_bytes, exp_dev, d_dn_sc);
            if (is_nvfp4) {
                std::vector<float> tmp;
                if (const StTensorInfo* s2 = find_scale2_tensor(r, ep + up_sfx)) {
                    if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_up_s2[e] = tmp[0];
                }
                if (const StTensorInfo* s2 = find_scale2_tensor(r, ep + dn_sfx)) {
                    if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_dn_s2[e] = tmp[0];
                }
            }
        }
        if (!tl_copy_q && !local_q.flush(r, stream)) {
            return false;
        }

        out.format    = is_nvfp4 ? M5_WEIGHT_NVFP4 : M5_WEIGHT_MXFP4;
        out.up_data   = d_up_pk;
        out.up_scale  = d_up_sc;
        out.down_data = d_dn_pk;
        out.down_scale = d_dn_sc;
        if (is_nvfp4) {
            float* d_us2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
            float* d_ds2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
            if (!d_us2 || !d_ds2) return false;
            cudaMemcpy(d_us2, h_up_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault);
            cudaMemcpy(d_ds2, h_dn_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault);
            out.up_scale2   = d_us2;
            out.down_scale2 = d_ds2;
        }
        expert_format = out.format;
        return true;
    }

    uint8_t*       d_up_pk = nullptr;
    uint8_t*       d_up_sc = nullptr;
    float*         d_up_s2 = nullptr;
    uint8_t*       d_dn_pk = nullptr;
    uint8_t*       d_dn_sc = nullptr;
    float*         d_dn_s2 = nullptr;
    __nv_bfloat16* d_up_bf = nullptr;
    __nv_bfloat16* d_dn_bf = nullptr;

    if (do_nvfp4_quant) {
        d_up_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * inter_dim * (latent_dim / 2u), exp_dev);
        d_up_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * inter_dim * (latent_dim / 16u), exp_dev);
        d_up_s2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
        d_dn_pk = alloc_gpu_on_device<uint8_t>((size_t)n_exp * latent_dim * (inter_dim / 2u), exp_dev);
        d_dn_sc = alloc_gpu_on_device<uint8_t>((size_t)n_exp * latent_dim * (inter_dim / 16u), exp_dev);
        d_dn_s2 = alloc_gpu_on_device<float>(n_exp, exp_dev);
        if (!d_up_pk || !d_up_sc || !d_up_s2 || !d_dn_pk || !d_dn_sc || !d_dn_s2) return false;
    } else {
        d_up_bf = alloc_gpu_on_device<__nv_bfloat16>((size_t)n_exp * exp_elems, exp_dev);
        d_dn_bf = alloc_gpu_on_device<__nv_bfloat16>((size_t)n_exp * exp_elems, exp_dev);
        if (!d_up_bf || !d_dn_bf) return false;
    }

    __nv_bfloat16* d_stage_a = nullptr;
    __nv_bfloat16* d_stage_b = nullptr;
    uint8_t*       d_e4      = nullptr;
    uint8_t*       d_su      = nullptr;
    float*         d_sf      = nullptr;
    size_t         d_su_cap  = 0u;
    size_t         d_sf_cap  = 0u;
    bool ok = (cudaMalloc(&d_stage_a, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess) &&
              (cudaMalloc(&d_stage_b, exp_elems * sizeof(__nv_bfloat16)) == cudaSuccess);

    auto load_one_expert_bf16 = [&](const std::string& pfx, uint32_t out_d, uint32_t in_d,
                                    __nv_bfloat16* dst_gpu) -> bool {
        const StTensorInfo* wi = r.find_lm(pfx + ".weight");
        if (!wi || wi->numel() != exp_elems) return false;
        const bool T = detect_transposed_2d(wi, out_d, in_d);
        const uint32_t src_r = T ? in_d : out_d;
        const uint32_t src_c = T ? out_d : in_d;
        if (wi->dtype == StDtype::F8_E4M3) {
            if (!d_e4 && cudaMalloc(&d_e4, exp_elems) != cudaSuccess) return false;
            cudaMemcpyAsync(d_e4, r.data_ptr(wi), exp_elems, cudaMemcpyHostToDevice, stream);
            const StTensorInfo* si = find_scale_tensor(r, pfx);
            M5WeightFormat fmt = M5_WEIGHT_FP8_TENSOR;
            float s_tensor = 1.0f;
            if (si) {
                if (!classify_fp8_scale(si, src_r, src_c, 1u, fmt)) return false;
                if (fmt == M5_WEIGHT_MXFP8) {
                    std::vector<uint8_t> su_h;
                    if (!read_mxfp8_scales_u8(r, si, 0u, si->numel(), su_h)) return false;
                    if (su_h.size() > d_su_cap) {
                        if (d_su) cudaFree(d_su);
                        if (cudaMalloc(&d_su, su_h.size()) != cudaSuccess) return false;
                        d_su_cap = su_h.size();
                    }
                    cudaMemcpy(d_su, su_h.data(), su_h.size(), cudaMemcpyHostToDevice);
                } else {
                    std::vector<float> sf;
                    if (!r.read_as_f32(si, sf) || sf.empty()) return false;
                    if (fmt == M5_WEIGHT_FP8_TENSOR) {
                        s_tensor = sf[0];
                    } else {
                        const size_t sb = sf.size() * sizeof(float);
                        if (sb > d_sf_cap) {
                            if (d_sf) cudaFree(d_sf);
                            if (cudaMalloc(&d_sf, sb) != cudaSuccess) return false;
                            d_sf_cap = sb;
                        }
                        cudaMemcpyAsync(d_sf, sf.data(), sb, cudaMemcpyHostToDevice, stream);
                    }
                }
            }
            launch_dequant_fp8_to_bf16(d_e4, fmt, d_su, d_sf, s_tensor, dst_gpu, src_r, src_c, T, stream);
            return true;
        }
        if (wi->dtype == StDtype::BF16) {
            /* Zero-host-copy direct mmap -> GPU staging */
            if (T) {
                cudaMemcpyAsync(d_stage_b, r.data_ptr(wi), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
                launch_transpose_bf16(d_stage_b, dst_gpu, src_r, src_c, stream);
            } else {
                cudaMemcpyAsync(dst_gpu, r.data_ptr(wi), exp_elems * 2u, cudaMemcpyDefault, stream);
            }
            return true;
        }
        std::vector<uint16_t> h_bf;
        if (!r.read_as_bf16_u16(wi, h_bf) || h_bf.size() != exp_elems) return false;
        if (T) {
            cudaMemcpyAsync(d_stage_b, h_bf.data(), exp_elems * 2u, cudaMemcpyHostToDevice, stream);
            launch_transpose_bf16(d_stage_b, dst_gpu, src_r, src_c, stream);
        } else {
            cudaMemcpyAsync(dst_gpu, h_bf.data(), exp_elems * 2u, cudaMemcpyDefault, stream);
        }
        return true;
    };

    for (uint32_t e = 0u; e < n_exp && ok; ++e) {
        const std::string ep = moe_prefix + ".experts." + std::to_string(e);
        if (do_nvfp4_quant) {
            ok = load_one_expert_bf16(ep + up_sfx, inter_dim, latent_dim, d_stage_a);
            if (ok) {
                launch_quantize_bf16_to_nvfp4(
                    d_stage_a, d_up_pk + (size_t)e * inter_dim * (latent_dim / 2u),
                    d_up_sc + (size_t)e * inter_dim * (latent_dim / 16u), d_up_s2 + e,
                    inter_dim, latent_dim, stream);
                ok = load_one_expert_bf16(ep + dn_sfx, latent_dim, inter_dim, d_stage_a);
            }
            if (ok) {
                launch_quantize_bf16_to_nvfp4(
                    d_stage_a, d_dn_pk + (size_t)e * latent_dim * (inter_dim / 2u),
                    d_dn_sc + (size_t)e * latent_dim * (inter_dim / 16u), d_dn_s2 + e,
                    latent_dim, inter_dim, stream);
            }
        } else {
            ok = load_one_expert_bf16(ep + up_sfx, inter_dim,  latent_dim, d_up_bf + (size_t)e * exp_elems) &&
                 load_one_expert_bf16(ep + dn_sfx, latent_dim, inter_dim,  d_dn_bf + (size_t)e * exp_elems);
        }
        if ((e & 31u) == 31u || e + 1u == n_exp) {
            cudaStreamSynchronize(stream);
        }
    }

    if (d_stage_a) cudaFree(d_stage_a);
    if (d_stage_b) cudaFree(d_stage_b);
    if (d_e4)      cudaFree(d_e4);
    if (d_su)      cudaFree(d_su);
    if (d_sf)      cudaFree(d_sf);
    if (!ok) return false;

    if (do_nvfp4_quant) {
        out.format = M5_WEIGHT_NVFP4;
        out.up_data = d_up_pk; out.up_scale = d_up_sc; out.up_scale2 = d_up_s2;
        out.down_data = d_dn_pk; out.down_scale = d_dn_sc; out.down_scale2 = d_dn_s2;
        expert_format = M5_WEIGHT_NVFP4;
    } else {
        out.format = M5_WEIGHT_BF16;
        out.up_data = d_up_bf; out.down_data = d_dn_bf;
        expert_format = M5_WEIGHT_BF16;
    }
    return true;
}

M5Engine* m5_engine_create(const char* model_dir,
                           const M5RuntimeOptions* opts_in,
                           double* out_load_s) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!model_dir || !model_dir[0]) return nullptr;

    M5Engine* eng = new M5Engine();
    eng->model_dir = model_dir;
    if (opts_in) eng->opts = *opts_in;

    std::string err;
    if (!m5_load_config_json(eng->model_dir, eng->cfg, err)) {
        std::fprintf(stderr, "[m5_engine] config error: %s\n", err.c_str());
        delete eng;
        return nullptr;
    }
    if (eng->opts.disable_sdsa) eng->cfg.index_topk = 0u;
    eng->kv_fp8 = (eng->opts.kv_fp8 < 0) ? eng->cfg.dsa_fp8_kv_cache
                                         : (eng->opts.kv_fp8 != 0);
    eng->idx_fp8 = eng->cfg.dsa_fp8_indexer && eng->kv_fp8 &&
                   (eng->cfg.index_topk > 0u) && ((eng->cfg.index_head_dim % 32u) == 0u);

    const cudaError_t st_err = cudaStreamCreateWithFlags(&eng->stream, cudaStreamNonBlocking);
    if (st_err != cudaSuccess) {
        std::fprintf(stderr, "[m5_engine] cudaStreamCreate failed: %s\n", cudaGetErrorString(st_err));
        delete eng;
        return nullptr;
    }

    /* Probe NVLink P2P peer GPUs (enables 2x B200 expert sharding for 422B M5 Flash). */
    eng->peer_gpus.push_back(0);
    int num_gpus = 0;
    if (cudaGetDeviceCount(&num_gpus) == cudaSuccess && num_gpus > 1) {
        for (int d = 1; d < num_gpus; ++d) {
            int can0d = 0, cand0 = 0;
            if (cudaDeviceCanAccessPeer(&can0d, 0, d) == cudaSuccess && can0d &&
                cudaDeviceCanAccessPeer(&cand0, d, 0) == cudaSuccess && cand0) {
                cudaSetDevice(0);
                const cudaError_t e0 = cudaDeviceEnablePeerAccess(d, 0);
                if (e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) {
                    cudaGetLastError();
                    cudaSetDevice(d);
                    const cudaError_t e1 = cudaDeviceEnablePeerAccess(0, 0);
                    if (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled) {
                        cudaGetLastError();
                        eng->peer_gpus.push_back(d);
                    }
                }
            }
        }
        cudaSetDevice(0);
    }

    M5SafetensorsReader reader;
    if (!reader.open(eng->model_dir, err)) {
        std::fprintf(stderr, "[m5_engine] safetensors error: %s\n", err.c_str());
        m5_engine_free(eng);
        return nullptr;
    }

    /* Canonical zero-flag auto-default for dense projection precision:
     *   - Checkpoints declaring quantization.qformat_weight == "fp8_e4m3"
     *     (or shipping Mistral-native *.qscale_weight tensors, e.g. Mistral 5 Nano)
     *     auto-resolve M5_DENSE_AUTO -> M5_DENSE_NVFP4 (certified R5: per-group
     *     MSE-optimal block-16 NVFP4 on GDP in/out_proj & shared experts while keeping
     *     Dense MLPs, attention QKV/O, router, lm_head, indexer, and MTP qscale
     *     protected in MXFP8/BF16). Opt-in --dense-mode fp8 / bf16 remain available.
     *   - Unquantized / synthetic BF16 test checkpoints stay M5_DENSE_BF16 so
     *     exact BF16 parity tests remain untouched. */
    if (eng->opts.dense_mode == M5_DENSE_AUTO) {
        const bool want_nvfp4_dense =
            (eng->cfg.has_quantization_config && eng->cfg.quant_qformat_weight == "fp8_e4m3") ||
            reader.has_tensor_suffix(".qscale_weight");
        eng->opts.dense_mode = want_nvfp4_dense ? M5_DENSE_NVFP4 : M5_DENSE_BF16;
    }

    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;

    uint32_t next_attn = 0u, next_gdp = 0u, next_moe = 0u;
    const bool attn_allow_nvfp4 = (eng->opts.dense_mode != M5_DENSE_NVFP4) || m5_nvfp4_quant_attn_enabled();
    /* Wave 20.1: Dual-Resident Prefill MXFP8 + Pure NVFP4 Decode/Verify (default protect_mask=0, prefill_mxfp8_mask=3):
     *   - Bandwidth-bound decode & verify (T < 64) run 100% MSE-optimal block-16 NVFP4 on all GDP in/out_proj,
     *     Dense MLPs, and shared experts (0.000 MB/step decode bandwidth tax -> full MASK=0 decode/concurrency speed).
     *   - Compute-bound prefill (T >= 64, K % 128 == 0) automatically uses a dual-resident MXFP8 companion on
     *     the 4 stem/tail Dense MLPs (L1, L3, L41, L43; 297 MiB) and 35 gdp_out_proj (433 MiB) (+730 MiB total UMA)
     *     via native SM121 TMA QMMA.SF.16832 (~213 TFLOP/s), delivering short Delta-NLL <= +0.009 and 32K Delta-NLL <= +0.007
     *     (lossy: null, 20.0/20.0 Fidelity) with zero decode or prefill throughput regression.
     *   Override decode/verify MXFP8 protection via SPARKLES_M5_NVFP4_PROTECT_MASK (0 = canonical default):
     *     bit 0 (1): Dense MLPs (mlp_up_proj + mlp_down_proj)
     *     bit 1 (2): All gdp_out_proj
     *     bit 2 (4): All gdp_in_proj
     *     bit 3 (8): All shared experts (shared_up_proj + shared_down_proj)
     *     bit 4 (16): Outer GDP layers (l < 5 || l >= num_layers - 4)
     *     bit 5 (32): Dense MLP down_proj only
     *     bit 6 (64): Edge layers (l < 2 || l >= num_layers - 2)
     *     bit 7 (128): All shared_down_proj only
     *     bit 8 (256): All shared_up_proj only
     *   Override prefill-only MXFP8 companion via SPARKLES_M5_PREFILL_MXFP8_MASK (3 = canonical default, 0 = off):
     *     bit 0 (1): Dense MLPs (mlp_up_proj + mlp_down_proj)
     *     bit 1 (2): All gdp_out_proj
     *     bit 3 (8): All shared experts (shared_up_proj + shared_down_proj) */
    uint32_t nvfp4_protect_mask = 0u;
    if (const char* penv = std::getenv("SPARKLES_M5_NVFP4_PROTECT_MASK")) {
        if (penv[0] != '\0') nvfp4_protect_mask = (uint32_t)std::strtoul(penv, nullptr, 0);
    }
    uint32_t prefill_mxfp8_mask = 3u;
    if (const char* fenv = std::getenv("SPARKLES_M5_PREFILL_MXFP8_MASK")) {
        if (fenv[0] != '\0') prefill_mxfp8_mask = (uint32_t)std::strtoul(fenv, nullptr, 0);
    }
    const uint32_t dense_wht16_mask = m5_dense_wht16_mask();
    const bool wht16_mlp_up   = (dense_wht16_mask & 1u) != 0u;
    const bool wht16_mlp_down = (dense_wht16_mask & 32u) != 0u;
    const bool wht16_gdp_out  = (dense_wht16_mask & 2u) != 0u;
    const bool wht16_gdp_in   = (dense_wht16_mask & 4u) != 0u;
    const bool wht16_sh_up    = (dense_wht16_mask & 8u) != 0u;
    const bool wht16_sh_down  = (dense_wht16_mask & 64u) != 0u;
    const bool wht16_attn     = (dense_wht16_mask & 16u) != 0u;
    BulkCopyQueue   copy_q;
    Mxfp8QuantQueue quant_q;
    Nvfp4QuantQueue nvfp4_q;
    {
    ScopedLoadBatch batch_guard(&copy_q, &quant_q, &nvfp4_q);

    if (!eng->upload_bf16(reader, reader.find_lm("embed_tokens.weight"), eng->embed_tokens)) {
        std::fprintf(stderr, "[m5_engine] failed loading embed_tokens.weight (cuda=%s)\n", cudaGetErrorString(cudaGetLastError()));
        m5_engine_free(eng); return nullptr;
    }
    if (const StTensorInfo* ro = reader.find_lm("residual_readout.logit")) {
        eng->upload_f32(reader, ro, eng->residual_readout_logit);
    } else {
        std::vector<float> z(R, 0.0f);
        float* d = eng->alloc_gpu<float>(R);
        cudaMemcpy(d, z.data(), R * sizeof(float), cudaMemcpyHostToDevice);
        eng->residual_readout_logit = d;
    }
    if (!eng->upload_bf16(reader, reader.find_lm("norm.weight"), eng->final_norm_w)) {
        std::fprintf(stderr, "[m5_engine] failed loading norm.weight\n");
        m5_engine_free(eng); return nullptr;
    }
    if (c.tie_word_embeddings || !reader.find_lm("lm_head.weight")) {
        eng->lm_head.format = M5_WEIGHT_BF16;
        eng->lm_head.rows = c.vocab_size; eng->lm_head.cols = H;
        eng->lm_head.data = eng->embed_tokens;
    } else if (!eng->load_linear(reader, "lm_head", c.vocab_size, H, false, eng->lm_head)) {
        std::fprintf(stderr, "[m5_engine] failed loading lm_head.weight\n");
        m5_engine_free(eng); return nullptr;
    }

    /* Helper: upload a host BF16 matrix into M5LinearWeight (with optional MXFP8 / NVFP4 quantization). */
    auto upload_packed_linear = [&](const std::vector<uint16_t>& h_bf16,
                                    uint32_t rows, uint32_t cols,
                                    bool allow_nvfp4, M5LinearWeight& out,
                                    bool allow_tier2_mxfp8 = false,
                                    bool use_wht16 = false) -> bool {
        out = M5LinearWeight{};
        out.rows = rows; out.cols = cols;
        if (h_bf16.size() != (size_t)rows * cols) return false;
        if ((cols % 32u == 0u) &&
            ((allow_nvfp4 && eng->opts.dense_mode == M5_DENSE_FP8) ||
             (!allow_nvfp4 && allow_tier2_mxfp8 && eng->opts.dense_mode == M5_DENSE_NVFP4))) {
            __nv_bfloat16* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, h_bf16.size() * sizeof(uint16_t)) != cudaSuccess) return false;
            cudaMemcpy(d_tmp, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            uint8_t* d_e4 = eng->alloc_gpu<uint8_t>((size_t)rows * cols);
            uint8_t* d_sc = eng->alloc_gpu<uint8_t>((size_t)rows * (cols / 32u));
            if (!d_e4 || !d_sc) {
                cudaFree(d_tmp);
                return false;
            }
            const uint64_t total_blks = (uint64_t)rows * (cols >> 5);
            k_quantize_bf16_to_mxfp8_auto<<<static_cast<uint32_t>((total_blks + 7ull) / 8ull), 256u, 0, eng->stream>>>(
                d_tmp, d_e4, d_sc, rows, cols);
            cudaStreamSynchronize(eng->stream);
            cudaFree(d_tmp);
            out.format = M5_WEIGHT_MXFP8;
            out.data   = d_e4;
            out.scale  = d_sc;
            return true;
        }
        if (allow_nvfp4 && (cols % 16u == 0u) && eng->opts.dense_mode == M5_DENSE_NVFP4) {
            __nv_bfloat16* d_tmp = nullptr;
            if (cudaMalloc(&d_tmp, h_bf16.size() * sizeof(uint16_t)) != cudaSuccess) return false;
            cudaMemcpy(d_tmp, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice);
            uint8_t* d_pk = eng->alloc_gpu<uint8_t>((size_t)rows * (cols / 2u));
            uint8_t* d_sc = eng->alloc_gpu<uint8_t>((size_t)rows * (cols / 16u));
            float*   d_s2 = nullptr;
            cudaMalloc(&d_s2, sizeof(float));
            if (!d_pk || !d_sc || !d_s2) {
                cudaFree(d_tmp);
                if (d_s2) cudaFree(d_s2);
                return false;
            }
            const uint32_t wht16_seed = use_wht16 ? M5_WHT16_DEFAULT_SEED : 0u;
            launch_quantize_bf16_to_nvfp4(d_tmp, d_pk, d_sc, d_s2, rows, cols, eng->stream,
                                          use_wht16, wht16_seed);
            float h_s2 = 1.0f;
            cudaMemcpyAsync(&h_s2, d_s2, sizeof(float), cudaMemcpyDeviceToHost, eng->stream);
            cudaStreamSynchronize(eng->stream);
            cudaFree(d_tmp);
            cudaFree(d_s2);
            out.format     = M5_WEIGHT_NVFP4;
            out.data       = d_pk;
            out.scale      = d_sc;
            out.scale2     = h_s2;
            out.wht16_rht  = use_wht16;
            out.wht16_seed = wht16_seed;
            return true;
        }
        __nv_bfloat16* d_w = eng->alloc_gpu<__nv_bfloat16>(h_bf16.size());
        if (!d_w) return false;
        if (cudaMemcpy(d_w, h_bf16.data(), h_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        out.format = M5_WEIGHT_BF16;
        out.data   = d_w;
        return true;
    };

    eng->layers.resize(c.num_hidden_layers);

    /* Detect Megatron unmerged layer numbering (layers.0..70 for 44 merged blocks) vs dense 0..N-1. */
    bool use_ckpt_ids = false;
    if (!c.layer_ckpt_ids.empty() && c.layer_ckpt_ids.back() >= c.num_hidden_layers) {
        const std::string last_lp = "layers." + std::to_string(c.layer_ckpt_ids.back());
        use_ckpt_ids = (reader.find_lm(last_lp + ".attention_norm.weight") != nullptr ||
                        reader.find_lm(last_lp + ".ffn_norm.weight") != nullptr ||
                        reader.find_lm(last_lp + ".input_layernorm.weight") != nullptr);
    }

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        M5LayerWeights& lw = eng->layers[l];
        lw.type = c.layer_types[l];
        const uint32_t ckpt_id = (use_ckpt_ids && l < c.layer_ckpt_ids.size()) ? c.layer_ckpt_ids[l] : l;
        const std::string lp = "layers." + std::to_string(ckpt_id);
        const bool is_mlp = (lw.type == M5_LAYER_MLP);

        const bool is_edge_layer = (l < 2u || (c.num_hidden_layers >= 2u && l >= c.num_hidden_layers - 2u));
        const bool is_outer_gdp  = (l < 5u || (c.num_hidden_layers >= 4u && l >= c.num_hidden_layers - 4u));
        const bool gdp_in_allow_nvfp4  = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 4u) || ((nvfp4_protect_mask & 16u) && is_outer_gdp) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool gdp_out_allow_nvfp4 = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 2u) || ((nvfp4_protect_mask & 16u) && is_outer_gdp) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool mlp_up_allow_nvfp4   = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 1u) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool mlp_down_allow_nvfp4 = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 1u) || (nvfp4_protect_mask & 32u) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool sh_up_allow_nvfp4    = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 8u) || (nvfp4_protect_mask & 256u) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool sh_down_allow_nvfp4  = (eng->opts.dense_mode != M5_DENSE_NVFP4) ||
            !((nvfp4_protect_mask & 8u) || (nvfp4_protect_mask & 128u) || ((nvfp4_protect_mask & 64u) && is_edge_layer));
        const bool mlp_dual_prefill_mxfp8 =
            (eng->opts.dense_mode == M5_DENSE_NVFP4) && ((prefill_mxfp8_mask & 1u) != 0u);
        const bool gdp_out_dual_prefill_mxfp8 =
            (eng->opts.dense_mode == M5_DENSE_NVFP4) && ((prefill_mxfp8_mask & 2u) != 0u);
        const bool sh_dual_prefill_mxfp8 =
            (eng->opts.dense_mode == M5_DENSE_NVFP4) && ((prefill_mxfp8_mask & 8u) != 0u);

        auto upload_or_zero_r = [&](const char* sfx1, const char* sfx2, const float*& dst) {
            const StTensorInfo* t = reader.find_lm(lp + "." + sfx1);
            if (!t && sfx2) t = reader.find_lm(lp + "." + sfx2);
            if (t) {
                eng->upload_f32(reader, t, dst);
            } else {
                std::vector<float> z(R, 0.0f);
                float* d = eng->alloc_gpu<float>(R);
                cudaMemcpy(d, z.data(), R * sizeof(float), cudaMemcpyHostToDevice);
                dst = d;
            }
        };
        upload_or_zero_r("residual_connection.read_logit",
                         is_mlp ? "ffn_connection.reader.read_logit" : "attention_connection.reader.read_logit",
                         lw.read_logit);
        upload_or_zero_r("residual_connection.write_logit",
                         is_mlp ? "ffn_connection.writer.write_logit" : "attention_connection.writer.write_logit",
                         lw.write_logit);
        const StTensorInfo* rt = reader.find_lm(lp + ".residual_connection.retention_logit");
        if (!rt) rt = reader.find_lm(lp + (is_mlp ? ".ffn_connection.writer.discount.retention_logit"
                                                  : ".attention_connection.writer.discount.retention_logit"));
        if (rt) eng->upload_f32(reader, rt, lw.retention_logit);

        const StTensorInfo* ln_t = reader.find_lm(lp + ".input_layernorm.weight");
        if (!ln_t) ln_t = reader.find_lm(lp + (is_mlp ? ".ffn_norm.weight" : ".attention_norm.weight"));
        if (!ln_t) ln_t = reader.find_lm(lp + ".norm.weight");
        if (!eng->upload_bf16(reader, ln_t, lw.input_ln_w)) {
            std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) missing input_layernorm\n", l, ckpt_id);
            m5_engine_free(eng); return nullptr;
        }

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            lw.gdp_idx = next_gdp++;
            const std::string ap = lp + ".attention";
            if (const StTensorInfo* i_gate = reader.find_lm(ap + ".wo_gate.weight")) {
                /* Mistral-native separate GDP projections — pack into kernel householder-major layout:
                 *   [wo_gate, permute_hu(wv), permute_hu(wk), wq, permute_hu(w_beta), w_decay]
                 * where Mistral stores wv/wk/w_beta/v_conv1d/k_conv1d as head-major [h, u, d]. */
                const uint32_t n_h   = c.gdp_num_heads;
                const uint32_t n_hh  = c.gdp_num_householder;
                const uint32_t dv    = c.gdp_head_dim;
                const uint32_t dk    = c.gdp_key_head_dim;
                const uint32_t v_dim = c.gdp_value_dim();
                const uint32_t k_dim = c.gdp_key_dim();
                const uint32_t conv_k = c.gdp_conv_kernel;
                const uint32_t in_dim = c.gdp_in_proj_dim();
                const uint32_t c_dim  = c.gdp_conv_dim();

                const StTensorInfo* i_v    = reader.find_lm(ap + ".wv.weight");
                const StTensorInfo* i_k    = reader.find_lm(ap + ".wk.weight");
                const StTensorInfo* i_q    = reader.find_lm(ap + ".wq.weight");
                const StTensorInfo* i_beta = reader.find_lm(ap + ".w_beta.weight");
                const StTensorInfo* i_dec  = reader.find_lm(ap + ".w_decay.weight");
                const StTensorInfo* i_cv   = reader.find_lm(ap + ".v_conv1d.weight");
                const StTensorInfo* i_ck   = reader.find_lm(ap + ".k_conv1d.weight");
                const StTensorInfo* i_cq   = reader.find_lm(ap + ".q_conv1d.weight");
                if (!i_v || !i_k || !i_q || !i_beta || !i_dec || !i_cv || !i_ck || !i_cq ||
                    i_gate->numel() != (size_t)v_dim * H ||
                    i_v->numel()    != (size_t)n_hh * n_h * dv * H ||
                    i_k->numel()    != (size_t)n_hh * n_h * dk * H ||
                    i_q->numel()    != (size_t)k_dim * H ||
                    i_beta->numel() != (size_t)n_hh * n_h * H ||
                    i_dec->numel()  != (size_t)n_h * H) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) missing/mismatched Mistral GDP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }

                /* Pack tiny conv1d weights [c_dim, conv_k] (~144 KiB/layer) */
                std::vector<uint16_t> c_v, c_k, c_q;
                if (!reader.read_as_bf16_u16(i_cv, c_v) ||
                    !reader.read_as_bf16_u16(i_ck, c_k) ||
                    !reader.read_as_bf16_u16(i_cq, c_q)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed reading Mistral GDP conv1d\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                std::vector<uint16_t> packed_conv((size_t)c_dim * conv_k);
                size_t conv_off = 0u;
                auto permute_hu_conv = [&](const std::vector<uint16_t>& src, uint32_t d_per_hu) {
                    for (uint32_t u = 0u; u < n_hh; ++u) {
                        for (uint32_t h = 0u; h < n_h; ++h) {
                            const size_t src_ch = (size_t)(h * n_hh + u) * d_per_hu;
                            const size_t dst_ch = conv_off + (size_t)(u * n_h + h) * d_per_hu;
                            std::memcpy(packed_conv.data() + dst_ch * conv_k,
                                        src.data() + src_ch * conv_k,
                                        (size_t)d_per_hu * conv_k * sizeof(uint16_t));
                        }
                    }
                    conv_off += (size_t)n_hh * n_h * d_per_hu;
                };
                permute_hu_conv(c_v, dv);
                permute_hu_conv(c_k, dk);
                std::memcpy(packed_conv.data() + conv_off * conv_k, c_q.data(), (size_t)k_dim * conv_k * sizeof(uint16_t));

                __nv_bfloat16* d_cw = eng->alloc_gpu<__nv_bfloat16>(packed_conv.size());
                if (!d_cw ||
                    cudaMemcpy(d_cw, packed_conv.data(), packed_conv.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed uploading Mistral GDP conv1d\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                lw.gdp_conv_w = d_cw;

                /* Pack gdp_in_proj [in_dim, H] without 108 MiB host double-copies:
                 *   - M5_DENSE_FP8: enqueue per-slice MXFP8 Tier-2 auto-quant jobs directly (row permute commutes with block-32 along H!)
                 *   - BF16 (native BF16 tensors): enqueue per-slice direct BulkCopyOps directly into GPU buffer
                 *   - NVFP4 / non-BF16 fallback: pack on host and call upload_packed_linear */
                bool gdp_in_ok = false;
                const bool all_bf16 = (i_gate->dtype == StDtype::BF16 && i_v->dtype == StDtype::BF16 &&
                                       i_k->dtype == StDtype::BF16 && i_q->dtype == StDtype::BF16 &&
                                       i_beta->dtype == StDtype::BF16 && i_dec->dtype == StDtype::BF16);
                const bool gdp_in_want_mxfp8 =
                    (eng->opts.dense_mode == M5_DENSE_FP8) ||
                    (eng->opts.dense_mode == M5_DENSE_NVFP4 && !gdp_in_allow_nvfp4);
                if (gdp_in_want_mxfp8 && (H % 32u == 0u)) {
                    uint8_t* d_e4 = eng->alloc_gpu<uint8_t>((size_t)in_dim * H);
                    uint8_t* d_sc = eng->alloc_gpu<uint8_t>((size_t)in_dim * (H / 32u));
                    if (d_e4 && d_sc) {
                        const uint32_t sc_cols = H >> 5;
                        size_t row_off = 0u;
                        auto q_rows = [&](const StTensorInfo* ti, uint32_t nrows) {
                            quant_q.add(ti, nullptr, 0u, nrows, H,
                                        d_e4 + row_off * H, d_sc + row_off * sc_cols);
                            row_off += nrows;
                        };
                        auto q_permute_hu = [&](const StTensorInfo* ti, uint32_t d_per_hu) {
                            for (uint32_t u = 0u; u < n_hh; ++u) {
                                for (uint32_t h = 0u; h < n_h; ++h) {
                                    const uint32_t src_row = (h * n_hh + u) * d_per_hu;
                                    const size_t   dst_row = row_off + (size_t)(u * n_h + h) * d_per_hu;
                                    quant_q.add(ti, nullptr, src_row, d_per_hu, H,
                                                d_e4 + dst_row * H, d_sc + dst_row * sc_cols);
                                }
                            }
                            row_off += (size_t)n_hh * n_h * d_per_hu;
                        };
                        q_rows(i_gate, v_dim);
                        q_permute_hu(i_v, dv);
                        q_permute_hu(i_k, dk);
                        q_rows(i_q, k_dim);
                        q_permute_hu(i_beta, 1u);
                        q_rows(i_dec, n_h);
                        lw.gdp_in_proj        = M5LinearWeight{};
                        lw.gdp_in_proj.format = M5_WEIGHT_MXFP8;
                        lw.gdp_in_proj.rows   = in_dim;
                        lw.gdp_in_proj.cols   = H;
                        lw.gdp_in_proj.data   = d_e4;
                        lw.gdp_in_proj.scale  = d_sc;
                        gdp_in_ok = true;
                    }
                } else if (eng->opts.dense_mode == M5_DENSE_NVFP4 && gdp_in_allow_nvfp4 && (H % 16u == 0u)) {
                    uint8_t* d_pk = eng->alloc_gpu<uint8_t>((size_t)in_dim * (H / 2u));
                    uint8_t* d_sc = eng->alloc_gpu<uint8_t>((size_t)in_dim * (H / 16u));
                    if (d_pk && d_sc) {
                        const uint32_t wht16_seed = wht16_gdp_in ? M5_WHT16_DEFAULT_SEED : 0u;
                        lw.gdp_in_proj            = M5LinearWeight{};
                        lw.gdp_in_proj.format     = M5_WEIGHT_NVFP4;
                        lw.gdp_in_proj.rows       = in_dim;
                        lw.gdp_in_proj.cols       = H;
                        lw.gdp_in_proj.data       = d_pk;
                        lw.gdp_in_proj.scale      = d_sc;
                        lw.gdp_in_proj.scale2     = 1.0f;
                        lw.gdp_in_proj.wht16_rht  = wht16_gdp_in;
                        lw.gdp_in_proj.wht16_seed = wht16_seed;
                        const size_t mid = nvfp4_q.begin_matrix(in_dim, H, d_pk, d_sc, &lw.gdp_in_proj.scale2,
                                                                wht16_gdp_in, wht16_seed);
                        uint32_t row_off = 0u;
                        auto n4_rows = [&](const StTensorInfo* ti, uint32_t nrows) {
                            nvfp4_q.add_strip(mid, ti, 0u, row_off, nrows);
                            row_off += nrows;
                        };
                        auto n4_permute_hu = [&](const StTensorInfo* ti, uint32_t d_per_hu) {
                            for (uint32_t u = 0u; u < n_hh; ++u) {
                                for (uint32_t h = 0u; h < n_h; ++h) {
                                    const uint32_t src_row = (h * n_hh + u) * d_per_hu;
                                    const uint32_t dst_row = row_off + (u * n_h + h) * d_per_hu;
                                    nvfp4_q.add_strip(mid, ti, src_row, dst_row, d_per_hu);
                                }
                            }
                            row_off += n_hh * n_h * d_per_hu;
                        };
                        n4_rows(i_gate, v_dim);
                        n4_permute_hu(i_v, dv);
                        n4_permute_hu(i_k, dk);
                        n4_rows(i_q, k_dim);
                        n4_permute_hu(i_beta, 1u);
                        n4_rows(i_dec, n_h);
                        gdp_in_ok = true;
                    }
                } else if (eng->opts.dense_mode != M5_DENSE_NVFP4 && all_bf16) {
                    __nv_bfloat16* d_in = eng->alloc_gpu<__nv_bfloat16>((size_t)in_dim * H);
                    if (d_in) {
                        const size_t row_bytes = (size_t)H * sizeof(uint16_t);
                        uint8_t* dst_base = reinterpret_cast<uint8_t*>(d_in);
                        size_t row_off = 0u;
                        auto cp_rows = [&](const StTensorInfo* ti, uint32_t nrows) {
                            copy_q.add(ti->shard_idx, ti->data_off, (size_t)nrows * row_bytes,
                                       dst_base + row_off * row_bytes, 0, d_in);
                            row_off += nrows;
                        };
                        auto cp_permute_hu = [&](const StTensorInfo* ti, uint32_t d_per_hu) {
                            for (uint32_t u = 0u; u < n_hh; ++u) {
                                for (uint32_t h = 0u; h < n_h; ++h) {
                                    const size_t src_row = (size_t)(h * n_hh + u) * d_per_hu;
                                    const size_t dst_row = row_off + (size_t)(u * n_h + h) * d_per_hu;
                                    copy_q.add(ti->shard_idx, ti->data_off + src_row * row_bytes,
                                               (size_t)d_per_hu * row_bytes,
                                               dst_base + dst_row * row_bytes, 0, d_in);
                                }
                            }
                            row_off += (size_t)n_hh * n_h * d_per_hu;
                        };
                        cp_rows(i_gate, v_dim);
                        cp_permute_hu(i_v, dv);
                        cp_permute_hu(i_k, dk);
                        cp_rows(i_q, k_dim);
                        cp_permute_hu(i_beta, 1u);
                        cp_rows(i_dec, n_h);
                        lw.gdp_in_proj        = M5LinearWeight{};
                        lw.gdp_in_proj.format = M5_WEIGHT_BF16;
                        lw.gdp_in_proj.rows   = in_dim;
                        lw.gdp_in_proj.cols   = H;
                        lw.gdp_in_proj.data   = d_in;
                        gdp_in_ok = true;
                    }
                } else {
                    std::vector<uint16_t> t_gate, t_v, t_k, t_q, t_beta, t_dec;
                    if (reader.read_as_bf16_u16(i_gate, t_gate) &&
                        reader.read_as_bf16_u16(i_v, t_v) &&
                        reader.read_as_bf16_u16(i_k, t_k) &&
                        reader.read_as_bf16_u16(i_q, t_q) &&
                        reader.read_as_bf16_u16(i_beta, t_beta) &&
                        reader.read_as_bf16_u16(i_dec, t_dec)) {
                        std::vector<uint16_t> packed_in((size_t)in_dim * H);
                        size_t row_off = 0u;
                        auto copy_rows = [&](const std::vector<uint16_t>& src, uint32_t nrows) {
                            std::memcpy(packed_in.data() + row_off * H, src.data(), (size_t)nrows * H * sizeof(uint16_t));
                            row_off += nrows;
                        };
                        auto permute_hu_rows = [&](const std::vector<uint16_t>& src, uint32_t d_per_hu) {
                            for (uint32_t u = 0u; u < n_hh; ++u) {
                                for (uint32_t h = 0u; h < n_h; ++h) {
                                    const size_t src_row = (size_t)(h * n_hh + u) * d_per_hu;
                                    const size_t dst_row = row_off + (size_t)(u * n_h + h) * d_per_hu;
                                    std::memcpy(packed_in.data() + dst_row * H,
                                                src.data() + src_row * H,
                                                (size_t)d_per_hu * H * sizeof(uint16_t));
                                }
                            }
                            row_off += (size_t)n_hh * n_h * d_per_hu;
                        };
                        copy_rows(t_gate, v_dim);
                        permute_hu_rows(t_v, dv);
                        permute_hu_rows(t_k, dk);
                        copy_rows(t_q, k_dim);
                        permute_hu_rows(t_beta, 1u);
                        copy_rows(t_dec, n_h);
                        gdp_in_ok = upload_packed_linear(packed_in, in_dim, H, gdp_in_allow_nvfp4, lw.gdp_in_proj, true, wht16_gdp_in);
                    }
                }

                bool gdp_out_ok = false;
                {
                    ScopedWht16 wht_guard(wht16_gdp_out);
                    gdp_out_ok = eng->load_linear(reader, ap + ".wo", H, v_dim, gdp_out_allow_nvfp4, lw.gdp_out_proj, true, gdp_out_dual_prefill_mxfp8);
                }
                if (!gdp_in_ok ||
                    !eng->upload_f32(reader, reader.find_lm(ap + ".decay.A_log"), lw.gdp_A_log) ||
                    !eng->upload_f32(reader, reader.find_lm(ap + ".decay.dt_bias"), lw.gdp_dt_bias) ||
                    !eng->upload_bf16(reader, reader.find_lm(ap + ".o_norm.weight"), lw.gdp_norm_w) ||
                    !gdp_out_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed uploading Mistral GDP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
            } else {
                const std::string mp = lp + ".mixer";
                bool gdp_in_ok = false, gdp_out_ok = false;
                {
                    ScopedWht16 wht_guard(wht16_gdp_in);
                    gdp_in_ok = eng->load_linear(reader, mp + ".in_proj", c.gdp_in_proj_dim(), H, gdp_in_allow_nvfp4, lw.gdp_in_proj, true);
                }
                {
                    ScopedWht16 wht_guard(wht16_gdp_out);
                    gdp_out_ok = eng->load_linear(reader, mp + ".out_proj", H, c.gdp_value_dim(), gdp_out_allow_nvfp4, lw.gdp_out_proj, true, gdp_out_dual_prefill_mxfp8);
                }
                if (!gdp_in_ok ||
                    !eng->upload_bf16(reader, reader.find_lm(mp + ".conv1d.weight"), lw.gdp_conv_w) ||
                    !eng->upload_f32(reader, reader.find_lm(mp + ".A_log"), lw.gdp_A_log) ||
                    !eng->upload_f32(reader, reader.find_lm(mp + ".dt_bias"), lw.gdp_dt_bias) ||
                    !eng->upload_bf16(reader, reader.find_lm(mp + ".norm.weight"), lw.gdp_norm_w) ||
                    !gdp_out_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading GDP weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
            }
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            lw.attn_idx = next_attn++;
            const uint32_t q_dim  = c.num_attention_heads * c.head_dim;
            const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;
            const std::string ap = lp + ".attention";
            if (reader.find_lm(ap + ".wq.weight")) {
                /* Mistral-native DSA attention */
                lw.fused_qkv = false;
                {
                    ScopedWht16 wht_guard(wht16_attn);
                    if (!eng->load_linear(reader, ap + ".wq", q_dim, H, attn_allow_nvfp4, lw.q_proj) ||
                        !eng->load_linear(reader, ap + ".wk", kv_dim, H, attn_allow_nvfp4, lw.k_proj) ||
                        !eng->load_linear(reader, ap + ".wv", kv_dim, H, attn_allow_nvfp4, lw.v_proj) ||
                        !eng->load_linear(reader, ap + ".wo", H, q_dim, attn_allow_nvfp4, lw.o_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral attention\n", l, ckpt_id);
                        m5_engine_free(eng); return nullptr;
                    }
                }
                const std::string ip = ap + ".indexer";
                if (c.index_topk > 0u && reader.find_lm(ip + ".wq_b.weight")) {
                    lw.has_indexer    = true;
                    lw.idx_multi_head = true;
                    lw.idx_n_heads    = c.index_num_heads;
                    if (!eng->upload_bf16(reader, reader.find_lm(ip + ".q_input_norm.weight"), lw.idx_q_norm_w) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".q_input_norm.bias"),   lw.idx_q_norm_b) ||
                        !eng->load_linear(reader, ip + ".wq_b", c.index_num_heads * c.index_head_dim, H, false, lw.idx_q_proj) ||
                        !eng->load_linear(reader, ip + ".wk", c.index_head_dim, H, false, lw.idx_k_proj) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".k_norm.weight"), lw.idx_k_norm_w) ||
                        !eng->upload_bf16(reader, reader.find_lm(ip + ".k_norm.bias"),   lw.idx_k_norm_b) ||
                        !eng->load_linear(reader, ip + ".weights_proj", c.index_num_heads, H, false, lw.idx_w_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral DSA indexer\n", l, ckpt_id);
                        m5_engine_free(eng); return nullptr;
                    }
                }
            } else {
                const std::string mp = reader.find_lm(lp + ".mixer.o_proj.weight") ? (lp + ".mixer") : (lp + ".self_attn");
                {
                    ScopedWht16 wht_guard(wht16_attn);
                    if (reader.find_lm(mp + ".qkv_proj.weight")) {
                        lw.fused_qkv = true;
                        if (!eng->load_linear(reader, mp + ".qkv_proj", q_dim + 2u * kv_dim, H, attn_allow_nvfp4, lw.qkv_proj)) {
                            std::fprintf(stderr, "[m5_engine] layer %u failed loading qkv_proj\n", l);
                            m5_engine_free(eng); return nullptr;
                        }
                    } else {
                        lw.fused_qkv = false;
                        if (!eng->load_linear(reader, mp + ".q_proj", q_dim, H, attn_allow_nvfp4, lw.q_proj) ||
                            !eng->load_linear(reader, mp + ".k_proj", kv_dim, H, attn_allow_nvfp4, lw.k_proj) ||
                            !eng->load_linear(reader, mp + ".v_proj", kv_dim, H, attn_allow_nvfp4, lw.v_proj)) {
                            std::fprintf(stderr, "[m5_engine] layer %u failed loading q/k/v_proj\n", l);
                            m5_engine_free(eng); return nullptr;
                        }
                    }
                    if (!eng->load_linear(reader, mp + ".o_proj", H, q_dim, attn_allow_nvfp4, lw.o_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u failed loading o_proj\n", l);
                        m5_engine_free(eng); return nullptr;
                    }
                }
                if (c.index_topk > 0u && reader.find_lm(mp + ".indexer.q_proj.weight")) {
                    lw.has_indexer    = true;
                    lw.idx_multi_head = false;
                    lw.idx_n_heads    = 1u;
                    if (!eng->load_linear(reader, mp + ".indexer.q_proj", c.index_head_dim, H, false, lw.idx_q_proj) ||
                        !eng->load_linear(reader, mp + ".indexer.k_proj", c.index_head_dim, H, false, lw.idx_k_proj)) {
                        std::fprintf(stderr, "[m5_engine] layer %u failed loading SDSA indexer\n", l);
                        m5_engine_free(eng); return nullptr;
                    }
                }
            }
        } else if (lw.type == M5_LAYER_MLP) {
            bool mlp_ok = false;
            if (reader.find_lm(lp + ".ffn.ffn.w1.weight")) {
                {
                    ScopedWht16 wht_guard(wht16_mlp_up);
                    mlp_ok = eng->load_linear(reader, lp + ".ffn.ffn.w1", c.intermediate_size, H, mlp_up_allow_nvfp4, lw.mlp_up_proj, true, mlp_dual_prefill_mxfp8);
                }
                if (mlp_ok) {
                    ScopedWht16 wht_guard(wht16_mlp_down);
                    mlp_ok = eng->load_linear(reader, lp + ".ffn.ffn.w2", H, c.intermediate_size, mlp_down_allow_nvfp4, lw.mlp_down_proj, true, mlp_dual_prefill_mxfp8);
                }
                if (!mlp_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral MLP weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
            } else {
                const std::string mp = reader.find_lm(lp + ".mixer.up_proj.weight") ? (lp + ".mixer") : (lp + ".mlp");
                {
                    ScopedWht16 wht_guard(wht16_mlp_up);
                    mlp_ok = eng->load_linear(reader, mp + ".up_proj", c.intermediate_size, H, mlp_up_allow_nvfp4, lw.mlp_up_proj, true, mlp_dual_prefill_mxfp8);
                }
                if (mlp_ok) {
                    ScopedWht16 wht_guard(wht16_mlp_down);
                    mlp_ok = eng->load_linear(reader, mp + ".down_proj", H, c.intermediate_size, mlp_down_allow_nvfp4, lw.mlp_down_proj, true, mlp_dual_prefill_mxfp8);
                }
                if (!mlp_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading MLP weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
            }
        }

        if (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            lw.moe_idx = next_moe++;
            const bool is_mistral_moe = (reader.find_lm(lp + ".routed_expert_down_proj.weight") != nullptr);
            if (is_mistral_moe) {
                upload_or_zero_r("shortcut_moe_reader.read_logit", nullptr, lw.shortcut_read_logit);
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".shortcut_moe_pre_norm.weight"),
                                      lw.shortcut_input_ln_w)) {
                    lw.shortcut_input_ln_w = lw.input_ln_w;
                }
                upload_or_zero_r("ffn_connection.reader.read_logit", nullptr, lw.moe_read_logit);
                upload_or_zero_r("ffn_connection.writer.write_logit", nullptr, lw.moe_write_logit);
                if (const StTensorInfo* mrt = reader.find_lm(lp + ".ffn_connection.writer.discount.retention_logit")) {
                    eng->upload_f32(reader, mrt, lw.moe_retention_logit);
                }
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".ffn_norm.weight"), lw.pre_moe_ln_w)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) missing ffn_norm.weight\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                const StTensorInfo* gw = reader.find_lm(lp + ".gate.weight");
                if (!gw) { m5_engine_free(eng); return nullptr; }
                if (gw->dtype == StDtype::F32) eng->upload_f32(reader, gw, lw.gate_w_fp32);
                else                           eng->upload_bf16(reader, gw, lw.gate_w_bf16);
                if (const StTensorInfo* eb = reader.find_lm(lp + ".router_biases")) {
                    eng->upload_f32(reader, eb, lw.e_score_bias);
                }
                bool sh_ok = false;
                if (!eng->load_linear(reader, lp + ".routed_expert_down_proj", c.moe_latent_size, H, false, lw.fc1_latent_proj) ||
                    !eng->load_experts(reader, lp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, lw.experts) ||
                    !eng->load_linear(reader, lp + ".routed_expert_up_proj", H, c.moe_latent_size, false, lw.fc2_latent_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral Shortcut MoE weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                {
                    ScopedWht16 wht_guard(wht16_sh_up);
                    sh_ok = eng->load_linear(reader, lp + ".shared_experts.w1", c.shared_intermediate_size, H, sh_up_allow_nvfp4, lw.shared_up_proj, true, sh_dual_prefill_mxfp8);
                }
                if (sh_ok) {
                    ScopedWht16 wht_guard(wht16_sh_down);
                    sh_ok = eng->load_linear(reader, lp + ".shared_experts.w2", H, c.shared_intermediate_size, sh_down_allow_nvfp4, lw.shared_down_proj, true, sh_dual_prefill_mxfp8);
                }
                if (!sh_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u (ckpt %u) failed loading Mistral Shortcut MoE weights\n", l, ckpt_id);
                    m5_engine_free(eng); return nullptr;
                }
                if (const StTensorInfo* f2n = reader.find_lm(lp + ".routed_expert_norm.weight")) {
                    eng->upload_bf16(reader, f2n, lw.fc2_norm_w);
                }
                if (const StTensorInfo* spn = reader.find_lm(lp + ".shortcut_post_norm.weight")) {
                    eng->upload_bf16(reader, spn, lw.shortcut_post_norm_w);
                }
            } else {
                const std::string mp = lp + ".moe";
                upload_or_zero_r("shortcut_read.logit", "shortcut_residual_connection.read_logit", lw.shortcut_read_logit);
                if (!eng->upload_bf16(reader, reader.find_lm(lp + ".shortcut_input_layernorm.weight"),
                                      lw.shortcut_input_ln_w)) {
                    lw.shortcut_input_ln_w = lw.input_ln_w;
                }
                upload_or_zero_r("moe_residual_connection.read_logit",  nullptr, lw.moe_read_logit);
                upload_or_zero_r("moe_residual_connection.write_logit", nullptr, lw.moe_write_logit);
                if (const StTensorInfo* mrt = reader.find_lm(lp + ".moe_residual_connection.retention_logit")) {
                    eng->upload_f32(reader, mrt, lw.moe_retention_logit);
                }
                const StTensorInfo* pmln = reader.find_lm(lp + ".pre_moe_layernorm.weight");
                if (!pmln) pmln = reader.find_lm(lp + ".post_attention_layernorm.weight");
                if (!eng->upload_bf16(reader, pmln, lw.pre_moe_ln_w)) { m5_engine_free(eng); return nullptr; }

                const StTensorInfo* gw = reader.find_lm(mp + ".gate.weight");
                if (!gw) { m5_engine_free(eng); return nullptr; }
                if (gw->dtype == StDtype::F32) eng->upload_f32(reader, gw, lw.gate_w_fp32);
                else                           eng->upload_bf16(reader, gw, lw.gate_w_bf16);
                if (const StTensorInfo* eb = reader.find_lm(mp + ".gate.e_score_correction_bias")) {
                    eng->upload_f32(reader, eb, lw.e_score_bias);
                }
                bool sh_ok = false;
                if (!eng->load_linear(reader, mp + ".fc1_latent_proj", c.moe_latent_size, H, false, lw.fc1_latent_proj) ||
                    !eng->load_experts(reader, mp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, lw.experts) ||
                    !eng->load_linear(reader, mp + ".fc2_latent_proj", H, c.moe_latent_size, false, lw.fc2_latent_proj)) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading Shortcut Latent MoE weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
                {
                    ScopedWht16 wht_guard(wht16_sh_up);
                    sh_ok = eng->load_linear(reader, mp + ".shared_experts.up_proj", c.shared_intermediate_size, H, sh_up_allow_nvfp4, lw.shared_up_proj, true, sh_dual_prefill_mxfp8);
                }
                if (sh_ok) {
                    ScopedWht16 wht_guard(wht16_sh_down);
                    sh_ok = eng->load_linear(reader, mp + ".shared_experts.down_proj", H, c.shared_intermediate_size, sh_down_allow_nvfp4, lw.shared_down_proj, true, sh_dual_prefill_mxfp8);
                }
                if (!sh_ok) {
                    std::fprintf(stderr, "[m5_engine] layer %u failed loading Shortcut Latent MoE weights\n", l);
                    m5_engine_free(eng); return nullptr;
                }
                if (const StTensorInfo* f2n = reader.find_lm(mp + ".fc2_norm.weight")) {
                    eng->upload_bf16(reader, f2n, lw.fc2_norm_w);
                }
                if (const StTensorInfo* spn = reader.find_lm(lp + ".shortcut_post_norm.weight")) {
                    eng->upload_bf16(reader, spn, lw.shortcut_post_norm_w);
                }
            }
        }
    }
    } /* End ScopedLoadBatch */

    /* Wave 18: Overlap dev-0 MXFP4 MoE FC2 (down_data/down_scale) in-place transpose with
     * BulkCopyQueue NVMe I/O using ONE rotating transient single-layer buffer (0 B permanent VRAM!). */
    auto find_alloc_dev = [&](const void* ptr) -> int {
        for (const M5Engine::GpuAlloc& a : eng->gpu_allocs) {
            if (a.ptr == ptr) return a.dev;
        }
        return 0;
    };
    auto replace_alloc_ptr = [&](const void* old_ptr, void* new_ptr) {
        for (M5Engine::GpuAlloc& a : eng->gpu_allocs) {
            if (a.ptr == old_ptr) {
                a.ptr = new_ptr;
                return;
            }
        }
    };

    struct PendingOverlapColTr {
        uint32_t layer_idx = 0u;
        const void* orig_w = nullptr;
        const void* orig_s = nullptr;
        size_t rem_w = 0u;
        size_t rem_s = 0u;
        bool done = false;
    };
    std::vector<PendingOverlapColTr> overlap_tr;
    uint32_t ov_n_exp = 0u, ov_d_lat = 0u, ov_h_exp = 0u;
    uint8_t* ov_cur_dst_w = nullptr;
    uint8_t* ov_cur_dst_s = nullptr;
    if (m5_sparse_fc2_enabled()) {
        for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
            const M5LayerWeights& lw = eng->layers[l];
            if (lw.moe_idx == UINT32_MAX) continue;
            const auto& ex = lw.experts;
            if (ex.format != M5_WEIGHT_MXFP4 || ex.down_col_major ||
                !ex.down_data || !ex.down_scale || ex.n_experts == 0u ||
                (ex.latent_dim & 63u) != 0u || (ex.inter_dim & 63u) != 0u ||
                ex.latent_dim == 0u || ex.inter_dim == 0u) {
                continue;
            }
            if (find_alloc_dev(ex.down_data) != 0 || find_alloc_dev(ex.down_scale) != 0) continue;
            if (ov_n_exp == 0u) {
                ov_n_exp = ex.n_experts;
                ov_d_lat = ex.latent_dim;
                ov_h_exp = ex.inter_dim;
            }
            if (ex.n_experts != ov_n_exp || ex.latent_dim != ov_d_lat || ex.inter_dim != ov_h_exp) continue;
            PendingOverlapColTr p{};
            p.layer_idx = l;
            p.orig_w    = ex.down_data;
            p.orig_s    = ex.down_scale;
            p.rem_w     = (size_t)ov_n_exp * (size_t)ov_d_lat * (size_t)(ov_h_exp >> 1);
            p.rem_s     = (size_t)ov_n_exp * (size_t)ov_d_lat * (size_t)(ov_h_exp >> 5);
            overlap_tr.push_back(p);
        }
        if (!overlap_tr.empty()) {
            const size_t w_bytes = overlap_tr[0].rem_w;
            const size_t s_bytes = overlap_tr[0].rem_s;
            if (cudaMalloc(&ov_cur_dst_w, w_bytes) != cudaSuccess ||
                cudaMalloc(&ov_cur_dst_s, s_bytes) != cudaSuccess) {
                if (ov_cur_dst_w) { cudaFree(ov_cur_dst_w); ov_cur_dst_w = nullptr; }
                if (ov_cur_dst_s) { cudaFree(ov_cur_dst_s); ov_cur_dst_s = nullptr; }
                overlap_tr.clear();
            }
        }
    }

    /* Execute all queued offset-sorted multi-threaded bulk transfers and GPU quantization jobs */
    const bool copy_ok = copy_q.flush(reader, eng->stream, [&](const void* alloc_base, size_t nbytes) {
        if (!ov_cur_dst_w || !ov_cur_dst_s) return;
        for (PendingOverlapColTr& p : overlap_tr) {
            if (p.done) continue;
            if (alloc_base == p.orig_w) {
                p.rem_w = (p.rem_w > nbytes) ? (p.rem_w - nbytes) : 0u;
            } else if (alloc_base == p.orig_s) {
                p.rem_s = (p.rem_s > nbytes) ? (p.rem_s - nbytes) : 0u;
            } else {
                continue;
            }
            if (p.rem_w == 0u && p.rem_s == 0u) {
                auto& ex = eng->layers[p.layer_idx].experts;
                uint8_t* src_w = const_cast<uint8_t*>(static_cast<const uint8_t*>(ex.down_data));
                uint8_t* src_s = const_cast<uint8_t*>(ex.down_scale);
                sparkles::m5::launch_m5_transpose_mxfp4_down_to_col(
                    src_w, src_s, ov_cur_dst_w, ov_cur_dst_s,
                    ov_n_exp, ov_d_lat, ov_h_exp, eng->stream);
                replace_alloc_ptr(src_w, ov_cur_dst_w);
                replace_alloc_ptr(src_s, ov_cur_dst_s);
                ex.down_data      = ov_cur_dst_w;
                ex.down_scale     = ov_cur_dst_s;
                ex.down_col_major = true;
                ov_cur_dst_w      = src_w;
                ov_cur_dst_s      = src_s;
                p.done            = true;
            }
            break;
        }
    });
    if (ov_cur_dst_w || ov_cur_dst_s) {
        cudaStreamSynchronize(eng->stream);
        if (ov_cur_dst_w) { cudaFree(ov_cur_dst_w); ov_cur_dst_w = nullptr; }
        if (ov_cur_dst_s) { cudaFree(ov_cur_dst_s); ov_cur_dst_s = nullptr; }
    }
    if (!copy_ok) {
        std::fprintf(stderr, "[m5_engine] bulk weight transfer failed (cuda=%s)\n", cudaGetErrorString(cudaGetLastError()));
        m5_engine_free(eng); return nullptr;
    }
    if (!quant_q.flush(reader, eng->stream)) {
        std::fprintf(stderr, "[m5_engine] MXFP8 dense quantization failed (cuda=%s)\n", cudaGetErrorString(cudaGetLastError()));
        m5_engine_free(eng); return nullptr;
    }
    if (!nvfp4_q.flush(reader, eng->stream)) {
        std::fprintf(stderr, "[m5_engine] NVFP4 dense quantization failed (cuda=%s)\n", cudaGetErrorString(cudaGetLastError()));
        m5_engine_free(eng); return nullptr;
    }

    /* Wave 18 fallback: transpose any remaining MXFP4 MoE layers not covered by dev-0 overlap
     * (e.g. multi-GPU dev != 0, non-BulkCopyQueue path, or OOM chunked 64-expert fallback). */
    if (m5_sparse_fc2_enabled()) {

        /* Group eligible MXFP4 MoE layers by (device, E, D_lat, H_exp) for zero-copy buffer rotation. */
        struct ColTransposeGroupKey {
            int      dev;
            uint32_t n_exp;
            uint32_t d_lat;
            uint32_t h_exp;
        };
        std::vector<ColTransposeGroupKey> grp_keys;
        std::vector<std::vector<uint32_t>> grp_layers;
        for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
            const M5LayerWeights& lw = eng->layers[l];
            if (lw.moe_idx == UINT32_MAX) continue;
            const auto& ex = lw.experts;
            if (ex.format != M5_WEIGHT_MXFP4 || ex.down_col_major ||
                !ex.down_data || !ex.down_scale || ex.n_experts == 0u ||
                (ex.latent_dim & 63u) != 0u || (ex.inter_dim & 63u) != 0u ||
                ex.latent_dim == 0u || ex.inter_dim == 0u) {
                continue;
            }
            const int dev = find_alloc_dev(ex.down_data);
            if (find_alloc_dev(ex.down_scale) != dev) continue;
            size_t gi = grp_keys.size();
            for (size_t i = 0u; i < grp_keys.size(); ++i) {
                if (grp_keys[i].dev == dev && grp_keys[i].n_exp == ex.n_experts &&
                    grp_keys[i].d_lat == ex.latent_dim && grp_keys[i].h_exp == ex.inter_dim) {
                    gi = i;
                    break;
                }
            }
            if (gi == grp_keys.size()) {
                grp_keys.push_back(ColTransposeGroupKey{dev, ex.n_experts, ex.latent_dim, ex.inter_dim});
                grp_layers.emplace_back();
            }
            grp_layers[gi].push_back(l);
        }

        for (size_t gi = 0u; gi < grp_keys.size(); ++gi) {
            const ColTransposeGroupKey& k = grp_keys[gi];
            const size_t w_bytes = (size_t)k.n_exp * (size_t)k.d_lat * (size_t)(k.h_exp >> 1);
            const size_t s_bytes = (size_t)k.n_exp * (size_t)k.d_lat * (size_t)(k.h_exp >> 5);

            if (k.dev != 0) cudaSetDevice(k.dev);
            cudaStream_t tr_stream = eng->stream;
            cudaStream_t peer_stream = nullptr;
            if (k.dev != 0) {
                if (cudaStreamCreateWithFlags(&peer_stream, cudaStreamNonBlocking) == cudaSuccess) {
                    tr_stream = peer_stream;
                } else {
                    cudaSetDevice(0);
                    continue;
                }
            }

            uint8_t* tmp_w_orig = nullptr;
            uint8_t* tmp_s_orig = nullptr;
            const bool full_alloc_ok =
                (cudaMalloc(&tmp_w_orig, w_bytes) == cudaSuccess) &&
                (cudaMalloc(&tmp_s_orig, s_bytes) == cudaSuccess);

            if (full_alloc_ok) {
                uint8_t* cur_dst_w = tmp_w_orig;
                uint8_t* cur_dst_s = tmp_s_orig;
                for (uint32_t l : grp_layers[gi]) {
                    auto& ex = eng->layers[l].experts;
                    uint8_t* src_w = const_cast<uint8_t*>(static_cast<const uint8_t*>(ex.down_data));
                    uint8_t* src_s = const_cast<uint8_t*>(ex.down_scale);
                    sparkles::m5::launch_m5_transpose_mxfp4_down_to_col(
                        src_w, src_s, cur_dst_w, cur_dst_s,
                        k.n_exp, k.d_lat, k.h_exp, tr_stream);
                    ex.down_data      = cur_dst_w;
                    ex.down_scale     = cur_dst_s;
                    ex.down_col_major = true;
                    cur_dst_w         = src_w;
                    cur_dst_s         = src_s;
                }
                cudaStreamSynchronize(tr_stream);
                /* Replace the last layer's original (now unused) pointer in gpu_allocs with tmp_*_orig, then free it. */
                replace_alloc_ptr(cur_dst_w, tmp_w_orig);
                replace_alloc_ptr(cur_dst_s, tmp_s_orig);
                cudaFree(cur_dst_w);
                cudaFree(cur_dst_s);
            } else {
                if (tmp_w_orig) cudaFree(tmp_w_orig);
                if (tmp_s_orig) cudaFree(tmp_s_orig);
                /* Low-VRAM fallback: chunked 64-expert in-place transpose (~106 MiB transient scratch). */
                const uint32_t chunk_e = std::min(k.n_exp, 64u);
                const size_t cw_bytes = (size_t)chunk_e * (size_t)k.d_lat * (size_t)(k.h_exp >> 1);
                const size_t cs_bytes = (size_t)chunk_e * (size_t)k.d_lat * (size_t)(k.h_exp >> 5);
                uint8_t* cw = nullptr;
                uint8_t* cs = nullptr;
                if (cudaMalloc(&cw, cw_bytes) == cudaSuccess && cudaMalloc(&cs, cs_bytes) == cudaSuccess) {
                    const size_t exp_w_b = (size_t)k.d_lat * (size_t)(k.h_exp >> 1);
                    const size_t exp_s_b = (size_t)k.d_lat * (size_t)(k.h_exp >> 5);
                    for (uint32_t l : grp_layers[gi]) {
                        auto& ex = eng->layers[l].experts;
                        uint8_t* bw = const_cast<uint8_t*>(static_cast<const uint8_t*>(ex.down_data));
                        uint8_t* bs = const_cast<uint8_t*>(ex.down_scale);
                        for (uint32_t e0 = 0u; e0 < k.n_exp; e0 += chunk_e) {
                            const uint32_t ne = std::min(chunk_e, k.n_exp - e0);
                            uint8_t* pw = bw + (size_t)e0 * exp_w_b;
                            uint8_t* ps = bs + (size_t)e0 * exp_s_b;
                            sparkles::m5::launch_m5_transpose_mxfp4_down_to_col(
                                pw, ps, cw, cs, ne, k.d_lat, k.h_exp, tr_stream);
                            cudaMemcpyAsync(pw, cw, (size_t)ne * exp_w_b, cudaMemcpyDeviceToDevice, tr_stream);
                            cudaMemcpyAsync(ps, cs, (size_t)ne * exp_s_b, cudaMemcpyDeviceToDevice, tr_stream);
                        }
                        ex.down_col_major = true;
                    }
                    cudaStreamSynchronize(tr_stream);
                }
                if (cw) cudaFree(cw);
                if (cs) cudaFree(cs);
            }

            if (peer_stream) cudaStreamDestroy(peer_stream);
            if (k.dev != 0) cudaSetDevice(0);
        }
    }

    eng->num_attn_layers = next_attn;
    eng->num_gdp_layers  = next_gdp;
    eng->num_moe_layers  = next_moe;

    /* Paged KV & DSA Indexer pools (zero-lcuda VmmSlab backing + exact committed accounting) */
    eng->max_pages_per_seq = (eng->opts.max_ctx + M5_KV_PAGE_TOKENS - 1u) / M5_KV_PAGE_TOKENS;
    const uint64_t default_pool_pages = (uint64_t)eng->opts.max_batch * eng->max_pages_per_seq;
    eng->kv_pool_pages     = (eng->opts.kv_pool_pages > 0u)
                                 ? eng->opts.kv_pool_pages
                                 : static_cast<uint32_t>(std::min<uint64_t>(default_pool_pages, (uint64_t)INT32_MAX));
    const size_t pg_data_b      = kv_page_data_bytes(c, eng->kv_fp8);
    const size_t pg_scale_b     = kv_page_scale_bytes(c, eng->kv_fp8);
    const size_t pg_idx_b       = kv_page_idx_bytes(c, eng->idx_fp8);
    const size_t pg_idx_scale_b = kv_page_idx_scale_bytes(c, eng->idx_fp8);

    eng->k_pools.resize(eng->num_attn_layers, nullptr);
    eng->v_pools.resize(eng->num_attn_layers, nullptr);
    eng->k_scale_pools.resize(eng->num_attn_layers, nullptr);
    eng->v_scale_pools.resize(eng->num_attn_layers, nullptr);
    eng->idx_k_pools.resize(eng->num_attn_layers, nullptr);
    eng->idx_k_scale_pools.resize(eng->num_attn_layers, nullptr);

    {
        auto holder = std::make_unique<M5VmmHolder>();
        holder->pg_data_b      = pg_data_b;
        holder->pg_scale_b     = pg_scale_b;
        holder->pg_idx_b       = pg_idx_b;
        holder->pg_idx_scale_b = pg_idx_scale_b;
        holder->kv_pool_pages  = eng->kv_pool_pages;

        const bool demand_lazy = m5_vmm_demand_mode_enabled();
        int cur_dev = 0;
        (void)cudaGetDevice(&cur_dev);

        auto alloc_kv_vmm = [&](void** out_ptr, size_t total_bytes,
                                std::vector<sparkles::VmmSlab*>& cat_vec) -> bool {
            if (total_bytes == 0u) {
                *out_ptr = nullptr;
                return true;
            }
            auto slab = std::make_unique<sparkles::VmmSlab>();
            const size_t chunk_b = m5_kv_vmm_chunk_for_bytes(total_bytes);
            const size_t init_b  = demand_lazy ? 0u : total_bytes;
            if (!slab->reserve(total_bytes, chunk_b, init_b, cur_dev)) {
                std::fprintf(stderr, "[m5_loader] VmmSlab::reserve(%zu B) failed\n", total_bytes);
                return false;
            }
            const size_t mapped_b = slab->mapped();
            eng->gpu_bytes += mapped_b;
            if (slab->using_vmm()) {
                holder->active = true;
                holder->reserved_bytes += (uint64_t)slab->reserved();
                holder->mapped_bytes.fetch_add((uint64_t)mapped_b, std::memory_order_relaxed);
                cat_vec.push_back(slab.get());
            }
            *out_ptr = slab->data();
            holder->slabs.push_back(std::move(slab));
            return true;
        };

        const size_t data_pool_b      = (size_t)eng->kv_pool_pages * pg_data_b;
        const size_t scale_pool_b     = (size_t)eng->kv_pool_pages * pg_scale_b;
        const size_t idx_pool_b       = (size_t)eng->kv_pool_pages * pg_idx_b;
        const size_t idx_scale_pool_b = (size_t)eng->kv_pool_pages * pg_idx_scale_b;

        bool kv_ok = true;
        for (uint32_t a = 0u; a < eng->num_attn_layers && kv_ok; ++a) {
            kv_ok = alloc_kv_vmm(&eng->k_pools[a], data_pool_b, holder->kv_data_slabs) &&
                    alloc_kv_vmm(&eng->v_pools[a], data_pool_b, holder->kv_data_slabs);
            if (kv_ok && eng->kv_fp8) {
                void* ks = nullptr;
                void* vs = nullptr;
                kv_ok = alloc_kv_vmm(&ks, scale_pool_b, holder->kv_scale_slabs) &&
                        alloc_kv_vmm(&vs, scale_pool_b, holder->kv_scale_slabs);
                eng->k_scale_pools[a] = static_cast<float*>(ks);
                eng->v_scale_pools[a] = static_cast<float*>(vs);
            }
            if (kv_ok && c.index_topk > 0u) {
                kv_ok = alloc_kv_vmm(&eng->idx_k_pools[a], idx_pool_b, holder->idx_k_slabs);
                if (kv_ok && eng->idx_fp8) {
                    void* iks = nullptr;
                    kv_ok = alloc_kv_vmm(&iks, idx_scale_pool_b, holder->idx_k_scale_slabs);
                    eng->idx_k_scale_pools[a] = static_cast<float*>(iks);
                }
            }
        }
        if (!kv_ok) {
            /* holder drops here cleanly releasing any already-reserved slabs */
            m5_engine_free(eng);
            return nullptr;
        }
        holder->mapped_pages.store(demand_lazy ? 0u : eng->kv_pool_pages, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(g_m5_vmm_mu);
            g_m5_vmm_map[eng] = std::move(holder);
        }
    }

    eng->d_page_tables = eng->alloc_gpu<int32_t>((size_t)eng->opts.max_batch * eng->max_pages_per_seq);
    if (!eng->d_page_tables) { m5_engine_free(eng); return nullptr; }
    eng->h_page_tables.assign((size_t)eng->opts.max_batch * eng->max_pages_per_seq, -1);
    for (uint32_t b = 0u; b < eng->opts.max_batch; ++b) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            const uint64_t pid = (uint64_t)b * eng->max_pages_per_seq + p;
            if (pid < (uint64_t)eng->kv_pool_pages) {
                eng->h_page_tables[(size_t)b * eng->max_pages_per_seq + p] = static_cast<int32_t>(pid);
            }
        }
    }
    cudaMemcpy(eng->d_page_tables, eng->h_page_tables.data(),
               eng->h_page_tables.size() * sizeof(int32_t), cudaMemcpyHostToDevice);

    /* GDP recurrent state pools */
    const size_t conv_elems = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_elems  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    eng->gdp_conv_states.resize(eng->num_gdp_layers, nullptr);
    eng->gdp_ssm_states.resize(eng->num_gdp_layers, nullptr);
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        eng->gdp_conv_states[g] = eng->alloc_gpu<__nv_bfloat16>((size_t)eng->opts.max_batch * conv_elems);
        eng->gdp_ssm_states[g]  = eng->alloc_gpu<float>((size_t)eng->opts.max_batch * ssm_elems);
        if (!eng->gdp_conv_states[g] || !eng->gdp_ssm_states[g]) { m5_engine_free(eng); return nullptr; }
        cudaMemset(eng->gdp_conv_states[g], 0, (size_t)eng->opts.max_batch * conv_elems * sizeof(__nv_bfloat16));
        cudaMemset(eng->gdp_ssm_states[g],  0, (size_t)eng->opts.max_batch * ssm_elems * sizeof(float));
    }

    eng->sess_pos.assign(eng->opts.max_batch, 0u);
    eng->slot_last_logits_stale.assign(eng->opts.max_batch, 0u);
    eng->h_vocab_mask_active.assign(eng->opts.max_batch, 0u);
    eng->suffix_indices.resize(eng->opts.max_batch);

    /* Scratch buffers: persistent cross-layer/cross-step buffers + 256B-aligned
     * mutually-exclusive phase workspace arena (d_phase_arena). */
    const uint32_t max_T = std::max(eng->opts.prefill_chunk, eng->opts.max_batch * 8u);
    eng->max_work_tokens = max_T;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const uint32_t qkv_d = q_dim + 2u * c.num_key_value_heads * c.head_dim;
    const uint32_t max_proj = std::max(c.gdp_in_proj_dim(), qkv_d);
    const uint32_t max_tmp  = std::max(c.gdp_value_dim(), q_dim);
    const uint32_t max_mid  = std::max({c.intermediate_size, c.shared_intermediate_size,
                                        c.num_experts_per_tok * c.moe_intermediate_size});

    /* Persistent buffers (live across layers or across forward calls):
     *   - d_streams:       wide residual streams live across entire layer stack
     *   - d_moe_routed_in: written pre-mixer and read post-mixer by run_shortcut_moe
     *   - d_slot_hidden / d_last_logits / d_seen_mask / control buffers */
    eng->d_streams_bytes  = (size_t)max_T * R * H * (c.residual_in_fp32 ? 4u : 2u);
    eng->d_streams        = eng->alloc_gpu<uint8_t>(eng->d_streams_bytes);
    eng->d_moe_routed_in  = eng->alloc_gpu<__nv_bfloat16>((size_t)max_T * H);
    eng->d_slot_hidden    = eng->alloc_gpu<__nv_bfloat16>((size_t)eng->opts.max_batch * H);
    eng->d_last_logits    = eng->alloc_gpu<float>((size_t)eng->opts.max_batch * c.vocab_size);
    eng->d_token_ids      = eng->alloc_gpu<int32_t>(max_T);
    eng->d_slot_ids       = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_positions      = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_seq_lens       = eng->alloc_gpu<uint32_t>(eng->opts.max_batch);
    eng->d_sampling       = eng->alloc_gpu<M5SamplingParams>((size_t)eng->opts.max_batch * 8u);
    eng->d_out_tokens     = eng->alloc_gpu<int32_t>(eng->opts.max_batch * 8u);
    eng->seen_mask_words  = (c.vocab_size + 31u) / 32u;
    eng->d_seen_mask      = eng->alloc_gpu<uint32_t>((size_t)eng->opts.max_batch * eng->seen_mask_words);
    if (!eng->d_streams || !eng->d_moe_routed_in || !eng->d_slot_hidden || !eng->d_last_logits ||
        !eng->d_token_ids || !eng->d_slot_ids || !eng->d_positions || !eng->d_seq_lens ||
        !eng->d_sampling || !eng->d_out_tokens || !eng->d_seen_mask) {
        m5_engine_free(eng);
        return nullptr;
    }
    cudaMemset(eng->d_seen_mask, 0, (size_t)eng->opts.max_batch * eng->seen_mask_words * sizeof(uint32_t));

    /* Mutually-exclusive 256B-aligned phase workspace arena (d_phase_arena).
     * Verified disjoint live ranges across ALL paths in m5_engine.cu (prefill,
     * multimodal vision scatter, Fork-Join CUDA Graph decode, eager decode,
     * MTP verify, eval_logits, and layer debug):
     *   - Track A (Mixer on eng->stream / cap_st: [0 .. mixer_end)):
     *       [0 .. attn_keep_end): d_q_buf, d_idx_q, d_idx_w, d_sdsa_topk, d_sdsa_counts
     *       Branch A1a (QKV/GDP): [attn_keep_end ..): d_x_norm, d_k_buf, d_v_buf, d_mixer_proj, d_mixer_tmp
     *       Branch A1b (Indexer): [after k/v ..):     d_idx_q_in, d_idx_k (d_mixer_proj already dead)
     *       Branch A2  (SDSA):    [attn_keep_end ..): d_sdsa_scores (x_norm/k/v/mixer_proj/idx_q_in/idx_k dead)
     *       Branch A3  (Out):     [0 .. b_mixer_out): d_mixer_out (strictly < off_mixer_tmp)
     *       Branch A4  (Shared):  [0 .. cur_a4): d_moe_shared_in, d_shared_mid, d_shared_out (written on
     *                             eng->stream after mixer wide_write finishes, concurrently with moe_stream
     *                             during Fork-Join; strictly < mixer_end)
     *   - Track B (Routed MoE on moe_stream: [mixer_end .. cur_b), STRICTLY DISJOINT from Track A):
     *       d_moe_out, d_topk_ids, d_topk_w, d_moe_latent_in, d_moe_latent_out, d_moe_acc, d_moe_mid
     *       (Also guarantees d_moe_mid is strictly disjoint from d_x_norm, d_mixer_out, d_moe_shared_in,
     *        d_shared_mid, and d_shared_out.)
     *   - Track C (Post-Layers — strictly after all layers + final Fork-Join finish: [0 .. cur_c)):
     *       d_final_hidden, d_logits */
    {
        auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
        auto bump = [&](size_t& cur, size_t bytes) -> size_t {
            const size_t off = align256(cur);
            cur = off + bytes;
            return off;
        };

        const bool has_sdsa = (c.index_topk > 0u);
        const size_t b_x_norm         = (size_t)max_T * H * sizeof(__nv_bfloat16);
        const size_t b_mixer_proj     = (size_t)max_T * max_proj * sizeof(__nv_bfloat16);
        const size_t b_mixer_tmp      = (size_t)max_T * max_tmp * sizeof(__nv_bfloat16);
        const size_t b_mixer_out      = (size_t)max_T * H * sizeof(__nv_bfloat16);
        const size_t b_q_buf          = (size_t)max_T * q_dim * sizeof(__nv_bfloat16);
        const size_t b_k_buf          = (size_t)max_T * c.head_dim * sizeof(__nv_bfloat16);
        const size_t b_v_buf          = (size_t)max_T * c.head_dim * sizeof(__nv_bfloat16);
        const size_t b_idx_q_in       = has_sdsa ? (size_t)max_T * H * sizeof(__nv_bfloat16) : 0u;
        const size_t b_idx_q          = has_sdsa ? (size_t)max_T * c.index_num_heads * c.index_head_dim * sizeof(__nv_bfloat16) : 0u;
        const size_t b_idx_k          = has_sdsa ? (size_t)max_T * c.index_head_dim * sizeof(__nv_bfloat16) : 0u;
        const size_t b_idx_w          = has_sdsa ? (size_t)max_T * c.index_num_heads * sizeof(__nv_bfloat16) : 0u;
        const size_t   sdsa_score_stride = m5_sdsa_score_stride_for_ctx(eng->opts.max_ctx);
        const uint32_t sdsa_score_rows   = has_sdsa
            ? m5_sdsa_score_alloc_rows(max_T, eng->opts.max_batch, eng->opts.max_ctx)
            : 0u;
        const size_t b_sdsa_scores    = has_sdsa ? (size_t)sdsa_score_rows * sdsa_score_stride * sizeof(float) : 0u;
        const size_t b_sdsa_topk      = has_sdsa ? (size_t)max_T * c.index_topk * sizeof(int32_t) : 0u;
        const size_t b_sdsa_counts    = has_sdsa ? (size_t)max_T * sizeof(int32_t) : 0u;
        const size_t b_moe_shared_in  = (size_t)max_T * H * sizeof(__nv_bfloat16);
        const size_t b_shared_mid     = (size_t)max_T * c.shared_intermediate_size * sizeof(__nv_bfloat16);
        const size_t b_shared_out_f32 = (c.shared_intermediate_size > 0u)
                                            ? ((size_t)max_T * H * sizeof(float))
                                            : 0u;
        const size_t b_moe_latent_in  = (size_t)max_T * c.moe_latent_size * sizeof(__nv_bfloat16);
        const size_t b_moe_latent_out = (size_t)max_T * c.moe_latent_size * sizeof(__nv_bfloat16);
        const size_t b_moe_mid        = (size_t)max_T * max_mid * sizeof(__nv_bfloat16);
        const size_t b_moe_acc        = (size_t)max_T * c.moe_latent_size * sizeof(float);
        const size_t b_moe_out        = (size_t)max_T * H * sizeof(__nv_bfloat16);
        const size_t b_topk_ids       = (size_t)max_T * c.num_experts_per_tok * sizeof(int32_t);
        const size_t b_topk_w         = (size_t)max_T * c.num_experts_per_tok * sizeof(float);
        const size_t b_final_hidden   = (size_t)max_T * H * sizeof(__nv_bfloat16);
        const size_t b_logits         = (size_t)eng->opts.max_batch * 8u * c.vocab_size * sizeof(float);

        /* Track A: Attention & GDP Mixer + post-mixer d_moe_shared_in (eng->stream live set) */
        size_t cur_a = 0u;
        const size_t off_q_buf       = bump(cur_a, b_q_buf);
        const size_t off_idx_q       = bump(cur_a, b_idx_q);
        const size_t off_idx_w       = bump(cur_a, b_idx_w);
        const size_t off_sdsa_topk   = bump(cur_a, b_sdsa_topk);
        const size_t off_sdsa_counts = bump(cur_a, b_sdsa_counts);
        const size_t attn_keep_end   = cur_a;

        size_t cur_a1 = attn_keep_end;
        const size_t off_x_norm = bump(cur_a1, b_x_norm);
        const size_t off_k_buf  = bump(cur_a1, b_k_buf);
        const size_t off_v_buf  = bump(cur_a1, b_v_buf);

        size_t cur_a1a = cur_a1;
        const size_t off_mixer_proj = bump(cur_a1a, b_mixer_proj);
        const size_t off_mixer_tmp  = bump(cur_a1a, b_mixer_tmp);

        size_t cur_a1b = cur_a1;
        const size_t off_idx_q_in = bump(cur_a1b, b_idx_q_in);
        const size_t off_idx_k    = bump(cur_a1b, b_idx_k);

        size_t cur_a2 = attn_keep_end;
        const size_t off_sdsa_scores = bump(cur_a2, b_sdsa_scores);

        size_t cur_a3 = 0u;
        const size_t off_mixer_out = bump(cur_a3, b_mixer_out);

        size_t cur_a4 = 0u;
        const size_t off_moe_shared_in = bump(cur_a4, b_moe_shared_in);
        const size_t off_shared_mid    = bump(cur_a4, b_shared_mid);
        const size_t off_shared_out    = bump(cur_a4, b_shared_out_f32);

        const size_t mixer_end = align256(std::max({cur_a1a, cur_a1b, cur_a2, cur_a3, cur_a4}));

        /* Track B: Routed MoE (moe_stream live set) — strictly disjoint from Track A [0 .. mixer_end) */
        size_t cur_b = mixer_end;
        const size_t off_moe_out        = bump(cur_b, b_moe_out);
        const size_t off_topk_ids       = bump(cur_b, b_topk_ids);
        const size_t off_topk_w         = bump(cur_b, b_topk_w);
        const size_t off_moe_latent_in  = bump(cur_b, b_moe_latent_in);
        const size_t off_moe_latent_out = bump(cur_b, b_moe_latent_out);
        const size_t off_moe_acc        = bump(cur_b, b_moe_acc);
        const size_t off_moe_mid        = bump(cur_b, b_moe_mid);

        /* Track C: Post-Layers (Final Norm + LM Head + Sampling — strictly after all layers finish) */
        size_t cur_c = 0u;
        const size_t off_final_hidden = bump(cur_c, b_final_hidden);
        const size_t off_logits       = bump(cur_c, b_logits);

        const size_t phase_arena_bytes = align256(std::max(cur_b, cur_c));
        uint8_t* d_phase_arena = eng->alloc_gpu<uint8_t>(phase_arena_bytes);
        if (!d_phase_arena) {
            m5_engine_free(eng);
            return nullptr;
        }
        cudaMemset(d_phase_arena, 0, phase_arena_bytes);

        auto arena_ptr = [&](size_t off, size_t bytes) -> uint8_t* {
            return (bytes > 0u) ? (d_phase_arena + off) : nullptr;
        };

        eng->d_x_norm         = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_x_norm, b_x_norm));
        eng->d_mixer_proj     = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_mixer_proj, b_mixer_proj));
        eng->d_mixer_tmp      = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_mixer_tmp, b_mixer_tmp));
        eng->d_mixer_out      = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_mixer_out, b_mixer_out));
        eng->d_q_buf          = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_q_buf, b_q_buf));
        eng->d_k_buf          = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_k_buf, b_k_buf));
        eng->d_v_buf          = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_v_buf, b_v_buf));
        if (has_sdsa) {
            eng->d_idx_q_in    = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_idx_q_in, b_idx_q_in));
            eng->d_idx_q       = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_idx_q, b_idx_q));
            eng->d_idx_k       = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_idx_k, b_idx_k));
            eng->d_idx_w       = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_idx_w, b_idx_w));
            eng->d_sdsa_scores = reinterpret_cast<float*>(arena_ptr(off_sdsa_scores, b_sdsa_scores));
            eng->d_sdsa_topk   = reinterpret_cast<int32_t*>(arena_ptr(off_sdsa_topk, b_sdsa_topk));
            eng->d_sdsa_counts = reinterpret_cast<int32_t*>(arena_ptr(off_sdsa_counts, b_sdsa_counts));
        }
        eng->d_moe_shared_in  = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_moe_shared_in, b_moe_shared_in));
        eng->d_shared_mid     = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_shared_mid, b_shared_mid));
        eng->d_shared_out_f32 = reinterpret_cast<float*>(arena_ptr(off_shared_out, b_shared_out_f32));
        eng->d_shared_out     = reinterpret_cast<__nv_bfloat16*>(eng->d_shared_out_f32);
        eng->d_moe_latent_in  = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_moe_latent_in, b_moe_latent_in));
        eng->d_moe_latent_out = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_moe_latent_out, b_moe_latent_out));
        eng->d_moe_mid        = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_moe_mid, b_moe_mid));
        eng->d_moe_acc        = reinterpret_cast<float*>(arena_ptr(off_moe_acc, b_moe_acc));
        eng->d_moe_out        = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_moe_out, b_moe_out));
        eng->d_topk_ids       = reinterpret_cast<int32_t*>(arena_ptr(off_topk_ids, b_topk_ids));
        eng->d_topk_w         = reinterpret_cast<float*>(arena_ptr(off_topk_w, b_topk_w));
        eng->d_final_hidden   = reinterpret_cast<__nv_bfloat16*>(arena_ptr(off_final_hidden, b_final_hidden));
        eng->d_logits         = reinterpret_cast<float*>(arena_ptr(off_logits, b_logits));
    }

    /* Wave 2 MTP & Wave 3 Vision */
    if (eng->opts.use_mtp && c.num_nextn_predict_layers > 0u) {
        eng->mtp = m5_mtp_create_from_engine(eng, eng->model_dir.c_str(),
                                             eng->opts.mtp_depth, eng->opts.mtp_adaptive);
    }
    if (eng->opts.enable_vision && c.has_vision_config) {
        eng->vision = m5_vision_create(eng->model_dir.c_str(), c, eng->opts.vision_fp8);
    }

    /* Runtime .svec activation steering slot state & optional preload (zero overhead when empty) */
    eng->steer_slot_cap = std::max<uint32_t>(eng->opts.max_batch, M5DecodeGraphCache::MAX_GRAPH_B);
    const M5SlotSteeringDev inactive_steer{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
    eng->h_slot_steer_decode.assign(eng->steer_slot_cap, inactive_steer);
    eng->h_slot_steer_prefill.assign(eng->steer_slot_cap, inactive_steer);
    if (!eng->opts.steering_vec_paths.empty()) {
        for (const std::string& sp : eng->opts.steering_vec_paths) {
            std::string serr;
            if (!m5_engine_load_steering_vec(eng, sp.c_str(), &serr)) {
                std::fprintf(stderr, "[m5_engine] Failed to load steering vector '%s': %s\n",
                             sp.c_str(), serr.c_str());
                m5_engine_free(eng);
                return nullptr;
            }
        }
    }

    /* Wave 16C: Shared Exact 2-Stage Q2 Greedy Target lm_head (default ON for MXFP8/BF16 lm_head;
     * overridable via --no-lm-head-q2 or SPARKLES_M5_LM_HEAD_Q2=0). */
    if (const char* env_q2 = std::getenv("SPARKLES_M5_LM_HEAD_Q2")) {
        if (env_q2[0] != '\0' && std::strcmp(env_q2, "0") == 0) {
            eng->opts.use_lm_head_q2 = false;
        }
    }
    if (eng->opts.use_lm_head_q2) {
        if (!m5_engine_init_lm_head_q2(eng)) {
            std::fprintf(stderr, "[m5_engine] Warning: Q2 greedy lm_head init failed; falling back to exact lm_head\n");
        }
    }

    if (out_load_s) {
        *out_load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    return eng;
}

bool m5_vmm_ensure_kv_pages_mapped(M5Engine* eng, uint32_t min_pages, cudaStream_t zero_stream) {
    if (!eng || min_pages == 0u) return true;
    M5VmmHolder* holder = m5_vmm_lookup(eng);
    if (!holder || !holder->active) return true;
    if (min_pages <= holder->mapped_pages.load(std::memory_order_acquire)) return true;
    if (min_pages > holder->kv_pool_pages) return false;

    std::lock_guard<std::mutex> lk(holder->op_mu);
    if (min_pages <= holder->mapped_pages.load(std::memory_order_relaxed)) return true;

    auto map_list = [&](const std::vector<sparkles::VmmSlab*>& slabs, size_t req_bytes) -> bool {
        if (req_bytes == 0u || slabs.empty()) return true;
        for (sparkles::VmmSlab* slab : slabs) {
            if (!slab) continue;
            const size_t before = slab->mapped();
            if (req_bytes <= before) continue;
            if (!slab->ensure_mapped(req_bytes, zero_stream)) {
                std::fprintf(stderr, "[m5_loader] VmmSlab::ensure_mapped(%zu B) failed\n", req_bytes);
                return false;
            }
            const size_t after = slab->mapped();
            if (after > before) {
                const size_t delta = after - before;
                holder->mapped_bytes.fetch_add((uint64_t)delta, std::memory_order_relaxed);
                eng->gpu_bytes += delta;
            }
        }
        return true;
    };

    const size_t data_req      = (size_t)min_pages * holder->pg_data_b;
    const size_t scale_req     = (size_t)min_pages * holder->pg_scale_b;
    const size_t idx_req       = (size_t)min_pages * holder->pg_idx_b;
    const size_t idx_scale_req = (size_t)min_pages * holder->pg_idx_scale_b;
    if (!map_list(holder->kv_data_slabs, data_req))         return false;
    if (!map_list(holder->kv_scale_slabs, scale_req))       return false;
    if (!map_list(holder->idx_k_slabs, idx_req))            return false;
    if (!map_list(holder->idx_k_scale_slabs, idx_scale_req)) return false;

    holder->mapped_pages.store(min_pages, std::memory_order_release);
    return true;
}

bool m5_vmm_ensure_session_kv_mapped(M5Engine* eng, uint32_t sess, uint32_t end_pos, cudaStream_t zero_stream) {
    if (!eng || sess >= eng->opts.max_batch || end_pos == 0u) return true;
    M5VmmHolder* holder = m5_vmm_lookup(eng);
    if (!holder || !holder->active) return true;
    const uint32_t clamped = std::min(end_pos, eng->opts.max_ctx);
    const uint32_t need_pages = (clamped + M5_KV_PAGE_TOKENS - 1u) / M5_KV_PAGE_TOKENS;
    if (need_pages == 0u) return true;
    if (!eng->opts.paged_kv) {
        const uint32_t max_phys = static_cast<uint32_t>(
            std::min<uint64_t>(eng->kv_pool_pages, (uint64_t)sess * eng->max_pages_per_seq + need_pages));
        return m5_vmm_ensure_kv_pages_mapped(eng, max_phys, zero_stream);
    }
    const int32_t* pt = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    const uint32_t limit = std::min(need_pages, eng->max_pages_per_seq);
    uint32_t max_phys_plus_1 = 0u;
    for (uint32_t p = 0u; p < limit; ++p) {
        const int32_t phys = pt[p];
        if (phys >= 0 && (uint32_t)phys < eng->kv_pool_pages) {
            const uint32_t end_p = (uint32_t)phys + 1u;
            if (end_p > max_phys_plus_1) max_phys_plus_1 = end_p;
        }
    }
    return (max_phys_plus_1 > 0u) ? m5_vmm_ensure_kv_pages_mapped(eng, max_phys_plus_1, zero_stream) : true;
}

bool m5_vmm_is_active(const M5Engine* eng) {
    const M5VmmHolder* holder = m5_vmm_lookup(eng);
    return holder && holder->active;
}

uint64_t m5_vmm_reserved_bytes(const M5Engine* eng) {
    const M5VmmHolder* holder = m5_vmm_lookup(eng);
    return holder ? holder->reserved_bytes : 0ull;
}

uint64_t m5_vmm_mapped_bytes(const M5Engine* eng) {
    const M5VmmHolder* holder = m5_vmm_lookup(eng);
    return holder ? holder->mapped_bytes.load(std::memory_order_acquire) : 0ull;
}

void m5_engine_free(M5Engine* eng) {
    if (!eng) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    for (M5StateSnapshot* snap : eng->live_snapshots) {
        if (snap) snap->owner_eng = nullptr;
    }
    eng->live_snapshots.clear();
    eng->decode_graphs.destroy();
    m5_engine_destroy_lm_head_q2(eng);
    if (eng->d_vocab_masks) {
        cudaFree(eng->d_vocab_masks);
        eng->d_vocab_masks = nullptr;
    }
    if (eng->d_vocab_mask_active) {
        cudaFree(eng->d_vocab_mask_active);
        eng->d_vocab_mask_active = nullptr;
    }
    if (eng->h_slot_steer_ring) {
        cudaFreeHost(eng->h_slot_steer_ring);
        eng->h_slot_steer_ring = nullptr;
    }
    if (eng->vision) { m5_vision_destroy(eng->vision); eng->vision = nullptr; }
    if (eng->mtp)    { m5_mtp_destroy(eng->mtp);       eng->mtp = nullptr; }
    {
        std::unique_ptr<M5VmmHolder> holder;
        {
            std::lock_guard<std::mutex> lk(g_m5_vmm_mu);
            auto it = g_m5_vmm_map.find(eng);
            if (it != g_m5_vmm_map.end()) {
                holder = std::move(it->second);
                g_m5_vmm_map.erase(it);
            }
        }
    }
    for (const M5Engine::GpuAlloc& a : eng->gpu_allocs) {
        if (!a.ptr) continue;
        if (a.dev != 0) cudaSetDevice(a.dev);
        cudaFree(a.ptr);
    }
    cudaSetDevice(0);
    eng->gpu_allocs.clear();
    if (eng->stream) { cudaStreamDestroy(eng->stream); eng->stream = nullptr; }
    delete eng;
}

/* ============================================================================
 * Snapshots & Persistent Disk Checkpointing (Wave 19C: 1-Launch GPU Gather/Scatter)
 * ============================================================================ */

namespace {

template <bool IS_SAVE>
__global__ void __launch_bounds__(256) k_m5_gdp_snapshot_copy(
    uint8_t* const* __restrict__ conv_ptrs,
    uint8_t* const* __restrict__ ssm_ptrs,
    uint8_t* __restrict__ snap_buf,
    uint32_t sess,
    size_t conv_b,
    size_t ssm_b)
{
    const uint32_t g = blockIdx.y;
    const size_t layer_stride = conv_b + ssm_b;
    uint8_t* snap_conv = snap_buf + (size_t)g * layer_stride;
    uint8_t* snap_ssm  = snap_conv + conv_b;
    uint8_t* slot_conv = conv_ptrs[g] + (size_t)sess * conv_b;
    uint8_t* slot_ssm  = ssm_ptrs[g]  + (size_t)sess * ssm_b;

    const size_t tid    = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        uint8_t*       dst    = (r == 0) ? (IS_SAVE ? snap_conv : slot_conv) : (IS_SAVE ? snap_ssm : slot_ssm);
        const uint8_t* src    = (r == 0) ? (IS_SAVE ? slot_conv : snap_conv) : (IS_SAVE ? slot_ssm : snap_ssm);
        const size_t   nbytes = (r == 0) ? conv_b : ssm_b;
        if (nbytes == 0u) continue;
        if ((((uintptr_t)dst | (uintptr_t)src | nbytes) & 15u) == 0u) {
            uint4*       d4 = reinterpret_cast<uint4*>(dst);
            const uint4* s4 = reinterpret_cast<const uint4*>(src);
            const size_t n4 = nbytes >> 4;
            for (size_t i = tid; i < n4; i += stride) {
                d4[i] = s4[i];
            }
        } else {
            for (size_t i = tid; i < nbytes; i += stride) {
                dst[i] = src[i];
            }
        }
    }
}

void free_step1_replay_buffers(M5Step1ReplayCache& s1) {
    if (s1.d_post_gdp_bytes) { cudaFree(s1.d_post_gdp_bytes); s1.d_post_gdp_bytes = nullptr; }
    if (s1.d_kv_slice)       { cudaFree(s1.d_kv_slice);       s1.d_kv_slice       = nullptr; }
    if (s1.d_final_hidden)   { cudaFree(s1.d_final_hidden);   s1.d_final_hidden   = nullptr; }
    s1.post_gdp_bytes = 0u;
    s1.kv_slice_bytes = 0u;
    s1.hidden_size    = 0u;
    s1.valid          = false;
    s1.has_greedy     = false;
}

} /* anonymous namespace */

bool m5_ensure_snapshot_ptr_tables(M5Engine* eng) {
    if (!eng) return false;
    if (eng->sess_last_saved_snap.size() < eng->opts.max_batch) {
        eng->sess_last_saved_snap.resize(eng->opts.max_batch);
    }
    if (eng->sess_restored_snap.size() < eng->opts.max_batch) {
        eng->sess_restored_snap.resize(eng->opts.max_batch);
    }
    if (eng->num_gdp_layers > 0u && !eng->d_gdp_conv_ptrs) {
        eng->d_gdp_conv_ptrs = eng->alloc_gpu<uint8_t*>(eng->num_gdp_layers);
        eng->d_gdp_ssm_ptrs  = eng->alloc_gpu<uint8_t*>(eng->num_gdp_layers);
        if (!eng->d_gdp_conv_ptrs || !eng->d_gdp_ssm_ptrs) return false;
        std::vector<uint8_t*> h_conv(eng->num_gdp_layers, nullptr);
        std::vector<uint8_t*> h_ssm(eng->num_gdp_layers, nullptr);
        for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
            h_conv[g] = reinterpret_cast<uint8_t*>(eng->gdp_conv_states[g]);
            h_ssm[g]  = reinterpret_cast<uint8_t*>(eng->gdp_ssm_states[g]);
        }
        if (cudaMemcpy(eng->d_gdp_conv_ptrs, h_conv.data(),
                       (size_t)eng->num_gdp_layers * sizeof(uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(eng->d_gdp_ssm_ptrs, h_ssm.data(),
                       (size_t)eng->num_gdp_layers * sizeof(uint8_t*), cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
    }
    if (eng->num_attn_layers > 0u && !eng->d_kv_k_ptrs) {
        auto upload_ptrs = [&](const std::vector<uint8_t*>& h_ptrs, uint8_t**& d_dst) -> bool {
            d_dst = eng->alloc_gpu<uint8_t*>(h_ptrs.size());
            if (!d_dst) return false;
            return cudaMemcpy(d_dst, h_ptrs.data(), h_ptrs.size() * sizeof(uint8_t*),
                              cudaMemcpyHostToDevice) == cudaSuccess;
        };
        std::vector<uint8_t*> hk(eng->num_attn_layers, nullptr);
        std::vector<uint8_t*> hv(eng->num_attn_layers, nullptr);
        std::vector<uint8_t*> hks(eng->num_attn_layers, nullptr);
        std::vector<uint8_t*> hvs(eng->num_attn_layers, nullptr);
        std::vector<uint8_t*> hidx(eng->num_attn_layers, nullptr);
        std::vector<uint8_t*> hidxs(eng->num_attn_layers, nullptr);
        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            hk[a]    = static_cast<uint8_t*>(eng->k_pools[a]);
            hv[a]    = static_cast<uint8_t*>(eng->v_pools[a]);
            hks[a]   = reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]);
            hvs[a]   = reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]);
            hidx[a]  = static_cast<uint8_t*>(eng->idx_k_pools[a]);
            hidxs[a] = reinterpret_cast<uint8_t*>(eng->idx_k_scale_pools[a]);
        }
        if (!upload_ptrs(hk, eng->d_kv_k_ptrs) || !upload_ptrs(hv, eng->d_kv_v_ptrs)) return false;
        if (eng->kv_fp8) {
            if (!upload_ptrs(hks, eng->d_kv_ks_ptrs) || !upload_ptrs(hvs, eng->d_kv_vs_ptrs)) return false;
        }
        if (eng->cfg.index_topk > 0u) {
            if (!upload_ptrs(hidx, eng->d_kv_idx_ptrs)) return false;
            if (eng->idx_fp8 && !upload_ptrs(hidxs, eng->d_kv_idxs_ptrs)) return false;
        }
    }
    return true;
}

void m5_launch_gdp_snapshot_gather(M5Engine* eng, uint32_t sess, uint8_t* d_dst_gdp,
                                   size_t conv_b, size_t ssm_b, cudaStream_t stream) {
    if (!eng || eng->num_gdp_layers == 0u || !d_dst_gdp || !eng->d_gdp_conv_ptrs || !eng->d_gdp_ssm_ptrs) {
        return;
    }
    const dim3 grid(4u, eng->num_gdp_layers, 1u);
    k_m5_gdp_snapshot_copy<true><<<grid, 256u, 0, stream>>>(
        eng->d_gdp_conv_ptrs, eng->d_gdp_ssm_ptrs, d_dst_gdp, sess, conv_b, ssm_b);
}

void m5_launch_gdp_snapshot_scatter(M5Engine* eng, uint32_t sess, const uint8_t* d_src_gdp,
                                    size_t conv_b, size_t ssm_b, cudaStream_t stream) {
    if (!eng || eng->num_gdp_layers == 0u || !d_src_gdp || !eng->d_gdp_conv_ptrs || !eng->d_gdp_ssm_ptrs) {
        return;
    }
    const dim3 grid(4u, eng->num_gdp_layers, 1u);
    k_m5_gdp_snapshot_copy<false><<<grid, 256u, 0, stream>>>(
        eng->d_gdp_conv_ptrs, eng->d_gdp_ssm_ptrs, const_cast<uint8_t*>(d_src_gdp), sess, conv_b, ssm_b);
}

size_t m5_engine_snapshot_bytes(const M5Engine* eng) {
    if (!eng) return 0u;
    const size_t conv_b = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    const size_t ssm_b  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    size_t total = (size_t)eng->num_gdp_layers * (conv_b + ssm_b);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) total += m5_mtp_snapshot_bytes(eng->mtp);
    return total;
}

M5StateSnapshot* m5_engine_alloc_snapshot(M5Engine* eng) {
    if (!eng) return nullptr;
    if (!m5_ensure_snapshot_ptr_tables(eng)) return nullptr;
    M5StateSnapshot* snap = new M5StateSnapshot();
    snap->owner_eng            = eng;
    snap->num_gdp_layers       = eng->num_gdp_layers;
    snap->conv_bytes_per_layer = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    snap->ssm_bytes_per_layer  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    snap->gdp_total_bytes      = (size_t)eng->num_gdp_layers * (snap->conv_bytes_per_layer + snap->ssm_bytes_per_layer);
    if (snap->gdp_total_bytes > 0u) {
        if (cudaMalloc(reinterpret_cast<void**>(&snap->d_gdp_bytes), snap->gdp_total_bytes) != cudaSuccess) {
            delete snap;
            return nullptr;
        }
    }
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        snap->has_mtp = true;
        snap->mtp_bytes.resize(m5_mtp_snapshot_bytes(eng->mtp));
    }
    eng->live_snapshots.push_back(snap);
    return snap;
}

void m5_engine_free_snapshot(M5StateSnapshot* snap) {
    if (!snap) return;
    if (snap->owner_eng) {
        M5Engine* eng = snap->owner_eng;
        eng->clear_snap_links_for(snap);
        auto it = std::find(eng->live_snapshots.begin(), eng->live_snapshots.end(), snap);
        if (it != eng->live_snapshots.end()) eng->live_snapshots.erase(it);
        snap->owner_eng = nullptr;
    }
    free_step1_replay_buffers(snap->step1);
    if (snap->d_gdp_bytes) {
        cudaFree(snap->d_gdp_bytes);
        snap->d_gdp_bytes = nullptr;
    }
    delete snap;
}
bool m5_snapshot_has_mtp(const M5StateSnapshot* snap) { return snap && snap->has_mtp; }

bool m5_engine_save_snapshot(M5Engine* eng, uint32_t sess, M5StateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    if (!m5_ensure_snapshot_ptr_tables(eng)) return false;

    /* Invalidate any prior step-1 cache or slot links targeting this recycled snapshot. */
    snap->step1.valid      = false;
    snap->step1.has_greedy = false;
    snap->content_gen      = eng->next_snap_content_gen++;
    eng->clear_snap_links_for(snap);
    eng->clear_slot_snap_links(sess);

    if (snap->gdp_total_bytes > 0u) {
        m5_launch_gdp_snapshot_gather(eng, sess, snap->d_gdp_bytes,
                                      snap->conv_bytes_per_layer, snap->ssm_bytes_per_layer,
                                      eng->stream);
    }
    if (snap->has_mtp && eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_save_slot_state(eng->mtp, sess, snap->mtp_bytes.data());
        m5_mtp_save_slot_kv_history(eng->mtp, sess,
                                    snap->mtp_kv_start, snap->mtp_kv_end, snap->mtp_kv_bytes);
    } else {
        snap->mtp_kv_start = UINT32_MAX;
        snap->mtp_kv_end   = 0u;
        snap->mtp_kv_bytes.clear();
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    }

    if (m5_exact_replay_enabled() && !eng->is_slot_steered(sess, /*for_prefill=*/true)) {
        eng->sess_last_saved_snap[sess] = M5Engine::M5SlotSnapLink{
            snap, snap->content_gen, eng->sess_pos[sess]
        };
    }
    return true;
}

bool m5_engine_restore_snapshot(M5Engine* eng, uint32_t sess,
                                const M5StateSnapshot* snap, uint32_t restored_pos) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    if (!m5_ensure_snapshot_ptr_tables(eng)) return false;
    eng->clear_slot_snap_links(sess);

    if (snap->gdp_total_bytes > 0u) {
        m5_launch_gdp_snapshot_scatter(eng, sess, snap->d_gdp_bytes,
                                       snap->conv_bytes_per_layer, snap->ssm_bytes_per_layer,
                                       eng->stream);
    }
    eng->sess_pos[sess] = restored_pos;
    if (snap->has_mtp && eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_restore_slot_state(eng->mtp, sess, snap->mtp_bytes.data(), restored_pos);
        m5_mtp_restore_slot_kv_history(eng->mtp, sess,
                                       snap->mtp_kv_start, snap->mtp_kv_end,
                                       snap->mtp_kv_bytes.data(), snap->mtp_kv_bytes.size(),
                                       restored_pos);
    }
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;

    if (m5_exact_replay_enabled() && !eng->is_slot_steered(sess, /*for_prefill=*/true)) {
        eng->sess_restored_snap[sess] = M5Engine::M5SlotSnapLink{
            const_cast<M5StateSnapshot*>(snap), snap->content_gen, restored_pos
        };
    }
    return true;
}

uint64_t m5_engine_snapshot_fingerprint(const M5Engine* eng) {
    if (!eng) return 0ull;
    uint64_t h = 14695981039346656037ull;
    h = fnv1a_update(h, eng->cfg.hidden_size);
    h = fnv1a_update(h, eng->cfg.num_hidden_layers);
    h = fnv1a_update(h, eng->cfg.gdp_num_heads);
    h = fnv1a_update(h, eng->cfg.num_attention_heads);
    h = fnv1a_update(h, eng->cfg.index_topk);
    h = fnv1a_update(h, eng->kv_fp8 ? 1ull : 0ull);
    h = fnv1a_update(h, eng->idx_fp8 ? 1ull : 0ull);
    h = fnv1a_update(h, m5_engine_has_mtp(eng) ? 1ull : 0ull);
    return h;
}

bool m5_engine_serialize_checkpoint(M5Engine* eng,
                                    const M5StateSnapshot* snap,
                                    const int32_t* pages,
                                    uint32_t num_pages,
                                    uint32_t token_len,
                                    std::vector<uint8_t>& out_payload) {
    if (!eng || !snap) return false;
    if (eng->stream && cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    const size_t data_b      = kv_page_data_bytes(eng->cfg, eng->kv_fp8);
    const size_t scale_b     = kv_page_scale_bytes(eng->cfg, eng->kv_fp8);
    const size_t idx_b       = kv_page_idx_bytes(eng->cfg, eng->idx_fp8);
    const size_t idx_scale_b = kv_page_idx_scale_bytes(eng->cfg, eng->idx_fp8);
    const size_t per_pg      = (2u * data_b + 2u * scale_b + idx_b + idx_scale_b) * eng->num_attn_layers;
    const size_t hdr_b       = 9u * sizeof(uint32_t);
    const size_t mtp_kv_b    = snap->mtp_kv_bytes.size();
    if (mtp_kv_b > (size_t)UINT32_MAX) return false;
    out_payload.resize(hdr_b + snap->gdp_total_bytes + snap->mtp_bytes.size() + mtp_kv_b + (size_t)num_pages * per_pg);

    uint32_t hdr[9] = {
        kCheckpointMagic, kCheckpointVersion, token_len, num_pages,
        (uint32_t)snap->gdp_total_bytes, (uint32_t)snap->mtp_bytes.size(),
        snap->mtp_kv_start, snap->mtp_kv_end, (uint32_t)mtp_kv_b
    };
    uint8_t* p = out_payload.data();
    std::memcpy(p, hdr, sizeof(hdr)); p += sizeof(hdr);
    if (snap->gdp_total_bytes > 0u) {
        if (!snap->d_gdp_bytes ||
            cudaMemcpy(p, snap->d_gdp_bytes, snap->gdp_total_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            return false;
        }
        p += snap->gdp_total_bytes;
    }
    if (!snap->mtp_bytes.empty()) { std::memcpy(p, snap->mtp_bytes.data(), snap->mtp_bytes.size()); p += snap->mtp_bytes.size(); }
    if (mtp_kv_b > 0u) { std::memcpy(p, snap->mtp_kv_bytes.data(), mtp_kv_b); p += mtp_kv_b; }

    if (num_pages > 0u) {
        if (!pages) return false;
        uint32_t max_pid = 0u;
        for (uint32_t i = 0u; i < num_pages; ++i) {
            const int32_t pid = pages[i];
            if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
            if ((uint32_t)pid > max_pid) max_pid = (uint32_t)pid;
        }
        if (!m5_vmm_ensure_kv_pages_mapped(eng, max_pid + 1u, nullptr)) return false;
    }

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const int32_t pid = pages[i];
        if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            cudaMemcpy(p, static_cast<const uint8_t*>(eng->k_pools[a]) + (size_t)pid * data_b, data_b, cudaMemcpyDeviceToHost); p += data_b;
            cudaMemcpy(p, static_cast<const uint8_t*>(eng->v_pools[a]) + (size_t)pid * data_b, data_b, cudaMemcpyDeviceToHost); p += data_b;
            if (scale_b > 0u) {
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->k_scale_pools[a]) + (size_t)pid * scale_b, scale_b, cudaMemcpyDeviceToHost); p += scale_b;
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->v_scale_pools[a]) + (size_t)pid * scale_b, scale_b, cudaMemcpyDeviceToHost); p += scale_b;
            }
            if (idx_b > 0u) {
                cudaMemcpy(p, static_cast<const uint8_t*>(eng->idx_k_pools[a]) + (size_t)pid * idx_b, idx_b, cudaMemcpyDeviceToHost); p += idx_b;
            }
            if (idx_scale_b > 0u) {
                cudaMemcpy(p, reinterpret_cast<const uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)pid * idx_scale_b, idx_scale_b, cudaMemcpyDeviceToHost); p += idx_scale_b;
            }
        }
    }
    return true;
}

bool m5_engine_deserialize_checkpoint(M5Engine* eng,
                                      const uint8_t* payload,
                                      size_t payload_bytes,
                                      M5StateSnapshot* dst_snap,
                                      const int32_t* dst_pages,
                                      uint32_t num_pages,
                                      uint32_t expected_token_len) {
    if (!eng || !payload || !dst_snap || payload_bytes < 6u * sizeof(uint32_t)) return false;
    uint32_t hdr[6]{};
    std::memcpy(hdr, payload, sizeof(hdr));
    if (hdr[0] != kCheckpointMagic ||
        (hdr[1] != kCheckpointVersionV1 && hdr[1] != kCheckpointVersion) ||
        hdr[2] != expected_token_len || hdr[3] != num_pages ||
        hdr[4] != dst_snap->gdp_total_bytes || hdr[5] != dst_snap->mtp_bytes.size()) {
        return false;
    }
    const bool   is_v2       = (hdr[1] == kCheckpointVersion);
    const size_t hdr_bytes   = is_v2 ? (9u * sizeof(uint32_t)) : (6u * sizeof(uint32_t));
    if (payload_bytes < hdr_bytes) return false;
    uint32_t mtp_kv_start = UINT32_MAX;
    uint32_t mtp_kv_end   = 0u;
    uint32_t mtp_kv_b     = 0u;
    if (is_v2) {
        uint32_t ext[3]{};
        std::memcpy(ext, payload + 6u * sizeof(uint32_t), sizeof(ext));
        mtp_kv_start = ext[0];
        mtp_kv_end   = ext[1];
        mtp_kv_b     = ext[2];
    }
    const size_t data_b      = kv_page_data_bytes(eng->cfg, eng->kv_fp8);
    const size_t scale_b     = kv_page_scale_bytes(eng->cfg, eng->kv_fp8);
    const size_t idx_b       = kv_page_idx_bytes(eng->cfg, eng->idx_fp8);
    const size_t idx_scale_b = kv_page_idx_scale_bytes(eng->cfg, eng->idx_fp8);
    const size_t per_pg      = (2u * data_b + 2u * scale_b + idx_b + idx_scale_b) * eng->num_attn_layers;
    if (payload_bytes != hdr_bytes + hdr[4] + hdr[5] + mtp_kv_b + (size_t)num_pages * per_pg) return false;

    if (num_pages > 0u) {
        if (!dst_pages) return false;
        uint32_t max_pid = 0u;
        for (uint32_t i = 0u; i < num_pages; ++i) {
            const int32_t pid = dst_pages[i];
            if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
            if ((uint32_t)pid > max_pid) max_pid = (uint32_t)pid;
        }
        if (!m5_vmm_ensure_kv_pages_mapped(eng, max_pid + 1u, nullptr)) return false;
    }

    dst_snap->step1.valid      = false;
    dst_snap->step1.has_greedy = false;
    dst_snap->content_gen      = eng->next_snap_content_gen++;
    eng->clear_snap_links_for(dst_snap);

    const uint8_t* p = payload + hdr_bytes;
    if (hdr[4] > 0u) {
        if (!dst_snap->d_gdp_bytes ||
            cudaMemcpy(dst_snap->d_gdp_bytes, p, hdr[4], cudaMemcpyHostToDevice) != cudaSuccess) {
            return false;
        }
        p += hdr[4];
    }
    if (hdr[5] > 0u) { std::memcpy(dst_snap->mtp_bytes.data(), p, hdr[5]); p += hdr[5]; }
    dst_snap->mtp_kv_start = mtp_kv_start;
    dst_snap->mtp_kv_end   = mtp_kv_end;
    if (mtp_kv_b > 0u) {
        dst_snap->mtp_kv_bytes.assign(p, p + mtp_kv_b);
        p += mtp_kv_b;
    } else {
        dst_snap->mtp_kv_bytes.clear();
    }

    for (uint32_t i = 0u; i < num_pages; ++i) {
        const int32_t pid = dst_pages[i];
        if (pid < 0 || (uint32_t)pid >= eng->kv_pool_pages) return false;
        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            cudaMemcpy(static_cast<uint8_t*>(eng->k_pools[a]) + (size_t)pid * data_b, p, data_b, cudaMemcpyHostToDevice); p += data_b;
            cudaMemcpy(static_cast<uint8_t*>(eng->v_pools[a]) + (size_t)pid * data_b, p, data_b, cudaMemcpyHostToDevice); p += data_b;
            if (scale_b > 0u) {
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]) + (size_t)pid * scale_b, p, scale_b, cudaMemcpyHostToDevice); p += scale_b;
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]) + (size_t)pid * scale_b, p, scale_b, cudaMemcpyHostToDevice); p += scale_b;
            }
            if (idx_b > 0u) {
                cudaMemcpy(static_cast<uint8_t*>(eng->idx_k_pools[a]) + (size_t)pid * idx_b, p, idx_b, cudaMemcpyHostToDevice); p += idx_b;
            }
            if (idx_scale_b > 0u) {
                cudaMemcpy(reinterpret_cast<uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)pid * idx_scale_b, p, idx_scale_b, cudaMemcpyHostToDevice); p += idx_scale_b;
            }
        }
    }
    return true;
}
