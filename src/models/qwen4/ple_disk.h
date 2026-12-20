#pragma once
/*
 * Opt-in demand-paged FP8 PLE reader (--ple-disk) for Qwen4-35B-A3B on NVIDIA GB10.
 *
 * Keeps only the ~320 MB FP16 per-row scales resident on GPU while streaming the
 * 20.48 GB FP8 E4M3 embedding payload from qwen4_ple_fp8.bin on demand via:
 *   - Persistent 16-thread pread() worker pool (zero pthread_create per batch/step)
 *   - Bit-exact CPU PLE n-gram hash matching GPU ple_hash_gather_* kernels
 *   - Row-ID sorting & deduplication (ascending file offsets, read each unique row once)
 *   - Double-buffered pinned host staging (ping-pong slots 0/1) for multi-chunk prefill
 *     prefetch and Layer-0 GPU/IO overlap
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <errno.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <vector>

#include "q4gb10_format.h"

namespace qwen4 {

/* Bit-exact CPU counterpart of GPU ple_hash_gather_* (kernels_gdn_ple.cu).
 * Computes n_heads row indices for `tok` given `ple_prev[0..ngram_size-1]`,
 * and advances `ple_prev` in-place. */
static inline void ple_disk_hash_token(
    int32_t tok,
    int32_t* ple_prev,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocabs,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    int32_t ple_eos_id,
    uint64_t* out_row_ids)
{
    int32_t ctx[8];
    bool cut = false;
    ctx[0] = tok;
    for (uint32_t s = 1u; s < ngram_size; ++s) {
        const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
        cut = cut || (t == ple_eos_id);
        ctx[s] = cut ? ple_eos_id : t;
    }
    for (uint32_t n = 2u; n <= ngram_size; ++n) {
        uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)multipliers[0];
        for (uint32_t j = 1u; j < n; ++j) {
            mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)multipliers[j];
        }
        for (uint32_t g = 0u; g < heads_per_ngram; ++g) {
            const uint32_t h = (n - 2u) * heads_per_ngram + g;
            out_row_ids[h] = (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
        }
    }
    for (int s = (int)ngram_size - 1; s > 0; --s) {
        ple_prev[s] = ple_prev[s - 1];
    }
    ple_prev[0] = tok;
}

static inline void ple_disk_hash_sequence(
    const int32_t* tokens,
    uint32_t T,
    int32_t* ple_prev,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocabs,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    int32_t ple_eos_id,
    uint64_t* out_row_ids)
{
    const uint32_t n_heads = (ngram_size > 1u) ? ((ngram_size - 1u) * heads_per_ngram) : 0u;
    for (uint32_t t = 0u; t < T; ++t) {
        ple_disk_hash_token(
            tokens[t], ple_prev, multipliers, head_offsets, head_vocabs,
            ngram_size, heads_per_ngram, ple_eos_id,
            out_row_ids + (uint64_t)t * n_heads);
    }
}

class PleDiskReader {
public:
    static constexpr uint32_t NUM_WORKERS = 16u;
    static constexpr uint32_t NUM_SLOTS   = 2u;

    PleDiskReader() = default;
    ~PleDiskReader() { close(); }

    PleDiskReader(const PleDiskReader&) = delete;
    PleDiskReader& operator=(const PleDiskReader&) = delete;

    bool is_open() const { return fd_ >= 0; }
    int  fd() const { return fd_; }
    uint64_t total_rows() const { return total_rows_; }
    uint32_t row_dim() const { return row_dim_; }
    uint64_t data_offset() const { return data_offset_; }
    uint64_t data_length() const { return data_length_; }
    uint64_t scales_offset() const { return scales_offset_; }
    uint64_t scales_length() const { return scales_length_; }
    uint32_t num_shards() const { return num_shards_; }
    uint32_t max_rows_per_slot() const { return max_rows_per_slot_; }

    uint8_t*  host_fp8_buf(uint32_t slot) const { return h_fp8_buf_[slot & 1u]; }
    uint64_t* host_row_ids(uint32_t slot) const { return h_row_ids_[slot & 1u]; }
    uint64_t* dev_row_ids_mapped(uint32_t slot) const { return d_row_ids_mapped_[slot & 1u]; }

    bool open(const char* ple_fp8_path, uint32_t expect_row_dim, ple_fp8_header_t* out_hdr = nullptr) {
        close();
        if (!ple_fp8_path || !ple_fp8_path[0]) {
            fprintf(stderr, "ple_disk: --ple-disk requires --ple-fp8-file <path>\n");
            return false;
        }
        int pfd = ::open(ple_fp8_path, O_RDONLY);
        if (pfd < 0) {
            fprintf(stderr, "ple_disk: cannot open %s (%s)\n", ple_fp8_path, strerror(errno));
            return false;
        }

        ple_fp8_header_t phdr{};
        if (!pread_all(pfd, &phdr, sizeof(phdr), 0ull)) {
            fprintf(stderr, "ple_disk: truncated PLEFP8 header in %s\n", ple_fp8_path);
            ::close(pfd);
            return false;
        }
        const uint32_t expect_hcrc = q4gb10_crc32(&phdr, offsetof(ple_fp8_header_t, header_crc32));
        if (memcmp(phdr.magic, PLEFP8_MAGIC, 8) != 0 ||
            phdr.version != PLEFP8_VERSION ||
            phdr.header_size != PLEFP8_HEADER_SIZE ||
            phdr.data_dtype != PLEFP8_DATA_FP8_E4M3 ||
            phdr.scale_dtype != PLEFP8_SCALE_FP16 ||
            phdr.header_crc32 != expect_hcrc) {
            fprintf(stderr, "ple_disk: invalid PLEFP8 header/CRC in %s\n", ple_fp8_path);
            ::close(pfd);
            return false;
        }
        if (!phdr.total_rows || !phdr.row_dim || phdr.row_dim != expect_row_dim ||
            phdr.total_rows > UINT64_MAX / phdr.row_dim ||
            phdr.total_rows > UINT64_MAX / sizeof(__half) ||
            phdr.data_offset < PLEFP8_HEADER_SIZE || phdr.data_offset % PLEFP8_ALIGN ||
            phdr.scales_offset % PLEFP8_ALIGN || phdr.scales_offset > phdr.file_size ||
            phdr.data_offset > phdr.scales_offset ||
            phdr.data_length > phdr.scales_offset - phdr.data_offset ||
            phdr.scales_length > phdr.file_size - phdr.scales_offset ||
            phdr.data_length != phdr.total_rows * (uint64_t)phdr.row_dim ||
            phdr.scales_length != phdr.total_rows * sizeof(__half)) {
            fprintf(stderr, "ple_disk: PLEFP8 dimensions mismatch in %s (row_dim=%u vs %u)\n",
                    ple_fp8_path, phdr.row_dim, expect_row_dim);
            ::close(pfd);
            return false;
        }
        struct stat st{};
        if (fstat(pfd, &st) != 0 || (uint64_t)st.st_size != phdr.file_size) {
            fprintf(stderr, "ple_disk: PLEFP8 file size mismatch in %s (got %lld, expected %llu)\n",
                    ple_fp8_path, (long long)st.st_size, (unsigned long long)phdr.file_size);
            ::close(pfd);
            return false;
        }

        /* Disable kernel sequential readahead on the 20.48 GB random-access FP8 data region
         * so each 128-byte pread pulls a single 4 KiB page rather than 128 KiB (32x less I/O).
         * Keep the 320 MB scales region sequential for fast startup load. */
        (void)posix_fadvise(pfd, (off_t)phdr.data_offset, (off_t)phdr.data_length, POSIX_FADV_RANDOM);
        (void)posix_fadvise(pfd, (off_t)phdr.scales_offset, (off_t)phdr.scales_length, POSIX_FADV_SEQUENTIAL);

        opened_        = st;
        fd_            = pfd;
        total_rows_    = phdr.total_rows;
        row_dim_       = phdr.row_dim;
        data_offset_   = phdr.data_offset;
        data_length_   = phdr.data_length;
        scales_offset_ = phdr.scales_offset;
        scales_length_ = phdr.scales_length;
        num_shards_    = phdr.num_shards;

        if (out_hdr) *out_hdr = phdr;
        start_pool();
        return true;
    }

    // Separate descriptors, workers, callbacks and staging. A path match alone
    // cannot establish that the owner's resident scales describe our file.
    bool open_peer(const char* path, const PleDiskReader& owner) {
        if (this == &owner || is_open() || !owner.is_open()) return false;
        if (!open(path, owner.row_dim())) return false;
        const auto& a = owner.opened_;
        const auto& b = opened_;
        if (a.st_dev != b.st_dev || a.st_ino != b.st_ino || a.st_size != b.st_size ||
            a.st_mtim.tv_sec != b.st_mtim.tv_sec || a.st_mtim.tv_nsec != b.st_mtim.tv_nsec ||
            total_rows_ != owner.total_rows_ || num_shards_ != owner.num_shards_ ||
            data_offset_ != owner.data_offset_ || data_length_ != owner.data_length_ ||
            scales_offset_ != owner.scales_offset_ || scales_length_ != owner.scales_length_) {
            close();
            return false;
        }
        return true;
    }

    bool alloc_staging(uint32_t max_rows_per_slot) {
        if (!is_open() || max_rows_per_slot == 0u || row_dim_ == 0u) return false;
        free_staging();
        max_rows_per_slot_ = max_rows_per_slot;
        const size_t fp8_bytes = (size_t)max_rows_per_slot_ * (size_t)row_dim_;
        const size_t rid_bytes = (size_t)max_rows_per_slot_ * sizeof(uint64_t);
        for (uint32_t s = 0u; s < NUM_SLOTS; ++s) {
            if (cudaHostAlloc(&h_fp8_buf_[s], fp8_bytes, cudaHostAllocDefault) != cudaSuccess ||
                cudaHostAlloc(&h_row_ids_[s], rid_bytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostGetDevicePointer(&d_row_ids_mapped_[s], h_row_ids_[s], 0) != cudaSuccess) {
                fprintf(stderr, "ple_disk: pinned staging allocation failed (fp8=%zu, rid=%zu)\n",
                        fp8_bytes, rid_bytes);
                free_staging();
                return false;
            }
            memset(h_fp8_buf_[s], 0, fp8_bytes);
            memset(h_row_ids_[s], 0, rid_bytes);
            reqs_[s].resize(max_rows_per_slot_);
            runs_[s].resize(max_rows_per_slot_);
        }
        return true;
    }

    void close() {
        stop_pool();
        free_staging();
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        total_rows_ = 0ull;
        row_dim_ = 0u;
        data_offset_ = 0ull;
        data_length_ = 0ull;
        scales_offset_ = 0ull;
        scales_length_ = 0ull;
        num_shards_ = 0u;
    }

    /* Non-blocking submit: returns immediately (< 2 us) while Worker 0 sorts/deduplicates
     * h_row_ids_[slot][0..n_rows-1] and fans out parallel pread() across up to 16 workers
     * directly into h_fp8_buf_[slot]. Call wait_slot(slot) before consuming h_fp8_buf_[slot]. */
    void submit_async(uint32_t slot, uint32_t n_rows) {
        const uint32_t s = slot & 1u;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !job_busy_; });
        if (n_rows == 0u) {
            slot_in_flight_[s] = false;
            slot_ok_[s] = true;
            return;
        }
        job_busy_          = true;
        prep_done_         = false;
        job_ok_            = true;
        done_workers_      = 0u;
        active_slot_       = (int)s;
        active_n_rows_     = n_rows;
        active_n_unique_   = 0u;
        active_workers_    = 0u;
        slot_in_flight_[s] = true;
        slot_ok_[s]        = true;
        async_gen_        += 1ull;
        lk.unlock();
        cv_work_.notify_one();
    }

    /* Wait for an async submission on `slot` to finish. Returns false on I/O or bounds error. */
    bool wait_slot(uint32_t slot) {
        const uint32_t s = slot & 1u;
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !slot_in_flight_[s]; });
        return slot_ok_[s];
    }

    /* Wait for any in-flight background job across all slots. */
    void wait_all() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [&]() { return !job_busy_; });
    }

    /* Synchronous low-latency parallel read (used by cudaLaunchHostFunc inside decode/verify graphs).
     * Runs sort/dedup + partition 0 on the calling thread and fans out partitions 1..W-1 to the
     * persistent background workers with a single wake-up hop. */
    bool read_sync(uint32_t slot, uint32_t n_rows) {
        if (n_rows == 0u) return true;
        const uint32_t s = slot & 1u;
        if (!is_open() || n_rows > max_rows_per_slot_) return false;

        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_done_.wait(lk, [&]() { return !job_busy_; });
            job_busy_          = true;
            prep_done_         = false;
            job_ok_            = true;
            done_workers_      = 0u;
            active_slot_       = (int)s;
            active_n_rows_     = n_rows;
            active_n_unique_   = 0u;
            active_workers_    = 0u;
            slot_in_flight_[s] = true;
            slot_ok_[s]        = true;
        }

        uint32_t n_unique = 0u;
        const bool prep_ok = prepare_sorted_runs((int)s, n_rows, n_unique);
        const uint32_t n_workers = prep_ok ? std::min<uint32_t>(NUM_WORKERS, std::max<uint32_t>(1u, n_unique)) : 1u;

        if (!prep_ok || n_workers == 1u) {
            const bool ok0 = prep_ok ? execute_pread_partition((int)s, 0u, 1u, n_unique) : false;
            std::lock_guard<std::mutex> lk(mu_);
            slot_ok_[s]        = ok0;
            slot_in_flight_[s] = false;
            job_busy_          = false;
            prep_done_         = false;
            cv_done_.notify_all();
            return ok0;
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            active_n_unique_ = n_unique;
            active_workers_  = n_workers;
            pread_gen_      += 1ull;
            prep_done_       = true;
        }
        cv_pread_.notify_all();

        const bool ok0 = execute_pread_partition((int)s, 0u, n_workers, n_unique);

        std::unique_lock<std::mutex> lk(mu_);
        if (!ok0) job_ok_ = false;
        done_workers_ += 1u;
        if (done_workers_ == n_workers) {
            slot_ok_[s]        = job_ok_;
            slot_in_flight_[s] = false;
            job_busy_          = false;
            prep_done_         = false;
            cv_done_.notify_all();
        } else {
            cv_done_.wait(lk, [&]() { return !slot_in_flight_[s]; });
        }
        return slot_ok_[s];
    }

    /* Track last async host-callback error so engine can detect disk I/O errors cleanly. */
    void clear_last_error() { last_cb_ok_.store(true, std::memory_order_release); }
    bool last_error_ok() const { return last_cb_ok_.load(std::memory_order_acquire); }
    void record_cb_result(bool ok) {
        if (!ok) last_cb_ok_.store(false, std::memory_order_release);
    }

private:
    struct RowReq {
        uint64_t row_id;
        uint32_t out_idx;
    };
    struct UniqueRun {
        uint64_t row_id;
        uint32_t first_req;
        uint32_t count;
    };

    static bool pread_all(int fd, void* buf, size_t nbytes, uint64_t off) {
        uint8_t* p = (uint8_t*)buf;
        size_t done = 0u;
        while (done < nbytes) {
            ssize_t r = ::pread(fd, p + done, nbytes - done, (off_t)(off + done));
            if (r < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (r == 0) return false;
            done += (size_t)r;
        }
        return true;
    }

    bool prepare_sorted_runs(int slot, uint32_t n_rows, uint32_t& out_unique) {
        out_unique = 0u;
        if (slot < 0 || (uint32_t)slot >= NUM_SLOTS || n_rows > max_rows_per_slot_) return false;
        const uint64_t* rids = h_row_ids_[slot];
        RowReq* reqs = reqs_[slot].data();
        for (uint32_t i = 0u; i < n_rows; ++i) {
            const uint64_t r = rids[i];
            if (r >= total_rows_) return false;
            reqs[i].row_id  = r;
            reqs[i].out_idx = i;
        }
        if (n_rows <= 32u) {
            for (uint32_t i = 1u; i < n_rows; ++i) {
                const RowReq key = reqs[i];
                uint32_t j = i;
                while (j > 0u && reqs[j - 1u].row_id > key.row_id) {
                    reqs[j] = reqs[j - 1u];
                    --j;
                }
                reqs[j] = key;
            }
        } else {
            std::sort(reqs, reqs + n_rows, [](const RowReq& a, const RowReq& b) {
                return a.row_id < b.row_id;
            });
        }

        UniqueRun* runs = runs_[slot].data();
        uint32_t u = 0u;
        uint32_t i = 0u;
        while (i < n_rows) {
            const uint64_t r = reqs[i].row_id;
            uint32_t j = i + 1u;
            while (j < n_rows && reqs[j].row_id == r) ++j;
            runs[u].row_id    = r;
            runs[u].first_req = i;
            runs[u].count     = j - i;
            ++u;
            i = j;
        }
        out_unique = u;
        return true;
    }

    bool execute_pread_partition(int slot, uint32_t part, uint32_t n_parts, uint32_t n_unique) {
        const uint32_t begin = (uint32_t)(((uint64_t)n_unique * part) / n_parts);
        const uint32_t end   = (uint32_t)(((uint64_t)n_unique * (part + 1u)) / n_parts);
        const UniqueRun* runs = runs_[slot].data();
        const RowReq*    reqs = reqs_[slot].data();
        uint8_t*         out  = h_fp8_buf_[slot];
        const uint64_t   rdim = (uint64_t)row_dim_;

        for (uint32_t u = begin; u < end; ++u) {
            const UniqueRun& run = runs[u];
            uint8_t* dst0 = out + (uint64_t)reqs[run.first_req].out_idx * rdim;
            if (!pread_all(fd_, dst0, (size_t)rdim, data_offset_ + run.row_id * rdim)) {
                return false;
            }
            for (uint32_t k = 1u; k < run.count; ++k) {
                uint8_t* dstk = out + (uint64_t)reqs[run.first_req + k].out_idx * rdim;
                memcpy(dstk, dst0, (size_t)rdim);
            }
        }
        return true;
    }

    void worker_loop(uint32_t wid) {
        uint64_t seen_async = 0ull;
        uint64_t seen_pread = 0ull;
        while (true) {
            int slot = -1;
            uint32_t n_rows = 0u;
            uint32_t n_unique = 0u;
            uint32_t n_workers = 0u;

            if (wid == 0u) {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_work_.wait(lk, [&]() { return stop_ || async_gen_ != seen_async; });
                    if (stop_) return;
                    seen_async = async_gen_;
                    slot       = active_slot_;
                    n_rows     = active_n_rows_;
                }
                const bool prep_ok = prepare_sorted_runs(slot, n_rows, n_unique);
                n_workers = prep_ok ? std::min<uint32_t>(NUM_WORKERS, std::max<uint32_t>(1u, n_unique)) : 1u;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    active_n_unique_ = n_unique;
                    active_workers_  = n_workers;
                    if (!prep_ok) job_ok_ = false;
                    if (n_workers > 1u) {
                        pread_gen_ += 1ull;
                        prep_done_  = true;
                    }
                }
                if (n_workers > 1u) {
                    cv_pread_.notify_all();
                }
                const bool ok0 = prep_ok ? execute_pread_partition(slot, 0u, n_workers, n_unique) : false;
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!ok0) job_ok_ = false;
                    done_workers_ += 1u;
                    if (done_workers_ == n_workers) {
                        slot_ok_[slot]        = job_ok_;
                        slot_in_flight_[slot] = false;
                        job_busy_             = false;
                        prep_done_            = false;
                        cv_done_.notify_all();
                    }
                }
            } else {
                {
                    std::unique_lock<std::mutex> lk(mu_);
                    cv_pread_.wait(lk, [&]() { return stop_ || (prep_done_ && pread_gen_ != seen_pread); });
                    if (stop_) return;
                    seen_pread = pread_gen_;
                    slot       = active_slot_;
                    n_unique   = active_n_unique_;
                    n_workers  = active_workers_;
                }
                if (wid < n_workers) {
                    const bool okw = execute_pread_partition(slot, wid, n_workers, n_unique);
                    std::lock_guard<std::mutex> lk(mu_);
                    if (!okw) job_ok_ = false;
                    done_workers_ += 1u;
                    if (done_workers_ == n_workers) {
                        slot_ok_[slot]        = job_ok_;
                        slot_in_flight_[slot] = false;
                        job_busy_             = false;
                        prep_done_            = false;
                        cv_done_.notify_all();
                    }
                }
            }
        }
    }

    void start_pool() {
        stop_pool();
        stop_ = false;
        async_gen_ = 0ull;
        pread_gen_ = 0ull;
        job_busy_ = false;
        prep_done_ = false;
        slot_in_flight_[0] = slot_in_flight_[1] = false;
        slot_ok_[0] = slot_ok_[1] = true;
        workers_.reserve(NUM_WORKERS);
        for (uint32_t w = 0u; w < NUM_WORKERS; ++w) {
            workers_.emplace_back(&PleDiskReader::worker_loop, this, w);
        }
    }

    void stop_pool() {
        if (workers_.empty()) return;
        wait_all();
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
        }
        cv_work_.notify_all();
        cv_pread_.notify_all();
        for (auto& th : workers_) {
            if (th.joinable()) th.join();
        }
        workers_.clear();
    }

    void free_staging() {
        for (uint32_t s = 0u; s < NUM_SLOTS; ++s) {
            if (h_fp8_buf_[s]) { cudaFreeHost(h_fp8_buf_[s]); h_fp8_buf_[s] = nullptr; }
            if (h_row_ids_[s]) { cudaFreeHost(h_row_ids_[s]); h_row_ids_[s] = nullptr; }
            d_row_ids_mapped_[s] = nullptr;
            reqs_[s].clear();
            runs_[s].clear();
        }
        max_rows_per_slot_ = 0u;
    }

    struct stat opened_{};
    int      fd_            = -1;
    uint64_t total_rows_    = 0ull;
    uint32_t row_dim_       = 0u;
    uint64_t data_offset_   = 0ull;
    uint64_t data_length_   = 0ull;
    uint64_t scales_offset_ = 0ull;
    uint64_t scales_length_ = 0ull;
    uint32_t num_shards_    = 0u;
    uint32_t max_rows_per_slot_ = 0u;

    uint8_t*  h_fp8_buf_[NUM_SLOTS]        = {nullptr, nullptr};
    uint64_t* h_row_ids_[NUM_SLOTS]        = {nullptr, nullptr};
    uint64_t* d_row_ids_mapped_[NUM_SLOTS] = {nullptr, nullptr};
    std::vector<RowReq>    reqs_[NUM_SLOTS];
    std::vector<UniqueRun> runs_[NUM_SLOTS];

    std::mutex              mu_;
    std::condition_variable cv_work_;
    std::condition_variable cv_pread_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;

    bool     stop_            = false;
    bool     job_busy_        = false;
    bool     prep_done_       = false;
    bool     job_ok_          = true;
    uint64_t async_gen_       = 0ull;
    uint64_t pread_gen_       = 0ull;
    int      active_slot_     = -1;
    uint32_t active_n_rows_   = 0u;
    uint32_t active_n_unique_ = 0u;
    uint32_t active_workers_  = 0u;
    uint32_t done_workers_    = 0u;
    bool     slot_in_flight_[NUM_SLOTS] = {false, false};
    bool     slot_ok_[NUM_SLOTS]        = {true, true};
    std::atomic<bool> last_cb_ok_{true};
};

} /* namespace qwen4 */
