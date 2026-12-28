#pragma once
/*
 * CUDA Virtual Memory Management (VMM) Demand-Paged GPU Slab.
 *
 * Reserves a fixed virtual address (VA) range upfront so CUDA Graphs can bake
 * stable device pointers at startup, while physically backing and zeroing only
 * the 2 MiB-aligned chunks actually touched at runtime.
 *
 * Key properties:
 *   - Header-only C++17, ZERO -lcuda link dependency: all Driver API symbols
 *     are resolved once via cudaGetDriverEntryPointByVersion(..., 12000, ...).
 *     Hardcoded version 12000 works on both native Driver 13000 and compat
 *     Driver 13050 (whereas passing CUDA_VERSION=13050 fails on native 13000).
 *   - Lock-free O(1) fast path in ensure_mapped(): single atomic load + branch
 *     in steady state.
 *   - Clean rollback on OOM / mapping errors; zero uninitialized reads (newly
 *     mapped chunks are zeroed via cudaMemsetAsync / cudaMemset).
 *   - Transparent fallback to cudaMalloc + cudaMemset when SPARKLES_DISABLE_VMM
 *     is set, when VMM is unsupported, or when max_bytes < chunk_bytes.
 */

#include <cuda.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

namespace sparkles {

namespace detail {

/* Hardcoded Driver API version 12000 (NOT CUDA_VERSION) for native+compat portability. */
static constexpr unsigned int kVmmDriverApiVersion = 12000u;

struct VmmDriverApi {
    using FnCuDeviceGet                    = CUresult(CUDAAPI*)(CUdevice*, int);
    using FnCuDeviceGetAttribute           = CUresult(CUDAAPI*)(int*, CUdevice_attribute, CUdevice);
    using FnCuMemGetAllocationGranularity  = CUresult(CUDAAPI*)(size_t*, const CUmemAllocationProp*, CUmemAllocationGranularity_flags);
    using FnCuMemAddressReserve            = CUresult(CUDAAPI*)(CUdeviceptr*, size_t, size_t, CUdeviceptr, unsigned long long);
    using FnCuMemAddressFree               = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnCuMemCreate                    = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle*, size_t, const CUmemAllocationProp*, unsigned long long);
    using FnCuMemRelease                   = CUresult(CUDAAPI*)(CUmemGenericAllocationHandle);
    using FnCuMemMap                       = CUresult(CUDAAPI*)(CUdeviceptr, size_t, size_t, CUmemGenericAllocationHandle, unsigned long long);
    using FnCuMemUnmap                     = CUresult(CUDAAPI*)(CUdeviceptr, size_t);
    using FnCuMemSetAccess                 = CUresult(CUDAAPI*)(CUdeviceptr, size_t, const CUmemAccessDesc*, size_t);

    FnCuDeviceGet                   cuDeviceGet                   = nullptr;
    FnCuDeviceGetAttribute          cuDeviceGetAttribute          = nullptr;
    FnCuMemGetAllocationGranularity cuMemGetAllocationGranularity = nullptr;
    FnCuMemAddressReserve           cuMemAddressReserve           = nullptr;
    FnCuMemAddressFree              cuMemAddressFree              = nullptr;
    FnCuMemCreate                   cuMemCreate                   = nullptr;
    FnCuMemRelease                  cuMemRelease                  = nullptr;
    FnCuMemMap                      cuMemMap                      = nullptr;
    FnCuMemUnmap                    cuMemUnmap                    = nullptr;
    FnCuMemSetAccess                cuMemSetAccess                = nullptr;
    bool                            loaded                        = false;

    template <typename FnPtr>
    static bool load_sym(const char* name, FnPtr& out) {
        void* fn = nullptr;
        cudaDriverEntryPointQueryResult status = cudaDriverEntryPointSymbolNotFound;
        const cudaError_t err = cudaGetDriverEntryPointByVersion(
            name, &fn, kVmmDriverApiVersion, cudaEnableDefault, &status);
        if (err != cudaSuccess || status != cudaDriverEntryPointSuccess || fn == nullptr) {
            out = nullptr;
            return false;
        }
        out = reinterpret_cast<FnPtr>(fn);
        return true;
    }

    static const VmmDriverApi& instance() {
        static VmmDriverApi api{};
        static std::once_flag once;
        std::call_once(once, []() {
            const bool ok =
                load_sym("cuDeviceGet",                   api.cuDeviceGet) &&
                load_sym("cuDeviceGetAttribute",          api.cuDeviceGetAttribute) &&
                load_sym("cuMemGetAllocationGranularity", api.cuMemGetAllocationGranularity) &&
                load_sym("cuMemAddressReserve",           api.cuMemAddressReserve) &&
                load_sym("cuMemAddressFree",              api.cuMemAddressFree) &&
                load_sym("cuMemCreate",                   api.cuMemCreate) &&
                load_sym("cuMemRelease",                  api.cuMemRelease) &&
                load_sym("cuMemMap",                      api.cuMemMap) &&
                load_sym("cuMemUnmap",                    api.cuMemUnmap) &&
                load_sym("cuMemSetAccess",                api.cuMemSetAccess);
            api.loaded = ok;
        });
        return api;
    }
};

static inline bool vmm_disabled_by_env() {
    const char* env = std::getenv("SPARKLES_DISABLE_VMM");
    return env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0;
}

static inline size_t vmm_align_up(size_t value, size_t alignment) {
    if (alignment <= 1u) return value;
    const size_t rem = value % alignment;
    if (rem == 0u) return value;
    return value + (alignment - rem);
}

static inline bool vmm_ensure_device_ctx(int device) {
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess || cur != device) {
        if (cudaSetDevice(device) != cudaSuccess) return false;
    }
    /* Ensure the primary context is initialized before Driver API calls. */
    (void)cudaFree(nullptr);
    return true;
}

} /* namespace detail */

struct VmmSlab {
    VmmSlab() = default;
    ~VmmSlab() { release(); }

    VmmSlab(const VmmSlab&) = delete;
    VmmSlab& operator=(const VmmSlab&) = delete;

    VmmSlab(VmmSlab&& other) noexcept {
        move_from(other);
    }

    VmmSlab& operator=(VmmSlab&& other) noexcept {
        if (this != &other) {
            release();
            move_from(other);
        }
        return *this;
    }

    bool reserve(size_t max_bytes,
                 size_t chunk_bytes = (64ULL << 20),
                 size_t initial_map_bytes = 0u,
                 int device = 0)
    {
        release();
        if (max_bytes == 0u) return true;
        if (!detail::vmm_ensure_device_ctx(device)) return false;

        device_ = device;
        logical_bytes_ = max_bytes;

        bool can_vmm = !detail::vmm_disabled_by_env();
        size_t gran = 0u;
        const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();

        if (can_vmm && !api.loaded) {
            can_vmm = false;
        }
        if (can_vmm) {
            CUdevice cu_dev = 0;
            int supported = 0;
            if (api.cuDeviceGet(&cu_dev, device) != CUDA_SUCCESS ||
                api.cuDeviceGetAttribute(
                    &supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) != CUDA_SUCCESS ||
                supported == 0) {
                can_vmm = false;
            }
        }
        if (can_vmm) {
            CUmemAllocationProp prop{};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            if (api.cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) != CUDA_SUCCESS ||
                gran == 0u) {
                can_vmm = false;
            }
        }

        const size_t req_chunk = (chunk_bytes > 0u) ? chunk_bytes : (64ULL << 20);
        const size_t eff_chunk = (can_vmm && gran > 0u)
            ? detail::vmm_align_up(std::max(req_chunk, gran), gran)
            : req_chunk;

        if (!can_vmm || max_bytes < eff_chunk) {
            return fallback_cuda_malloc(max_bytes);
        }

        const size_t aligned_reserved = detail::vmm_align_up(max_bytes, gran);
        CUdeviceptr va = 0;
        if (api.cuMemAddressReserve(&va, aligned_reserved, gran, 0, 0) != CUDA_SUCCESS || va == 0) {
            return fallback_cuda_malloc(max_bytes);
        }

        const size_t n_chunks = (aligned_reserved + eff_chunk - 1u) / eff_chunk;
        va_             = va;
        ptr_            = reinterpret_cast<void*>(va);
        reserved_bytes_ = aligned_reserved;
        logical_bytes_  = max_bytes;
        granularity_    = gran;
        chunk_bytes_    = eff_chunk;
        is_vmm_         = true;
        chunk_mapped_.assign(n_chunks, 0u);
        contiguous_mapped_bytes_.store(0u, std::memory_order_release);
        mapped_bytes_.store(0u, std::memory_order_release);

        if (initial_map_bytes > 0u) {
            const size_t init_req = std::min(initial_map_bytes, reserved_bytes_);
            if (!ensure_mapped(init_req, nullptr)) {
                release();
                return false;
            }
        }
        return true;
    }

    bool ensure_mapped(size_t required_bytes, cudaStream_t zero_stream = nullptr) {
        /* Lock-free O(1) fast path: single atomic acquire load + branch in steady state. */
        if (required_bytes <= contiguous_mapped_bytes_.load(std::memory_order_acquire)) {
            return true;
        }
        return ensure_range_mapped(0u, required_bytes, zero_stream);
    }

    bool ensure_range_mapped(size_t byte_offset, size_t byte_len, cudaStream_t zero_stream = nullptr) {
        if (byte_len == 0u) return true;
        if (ptr_ == nullptr || byte_offset > reserved_bytes_ || byte_len > reserved_bytes_ - byte_offset) {
            return false;
        }
        if (!is_vmm_) {
            return true;
        }
        if (byte_offset + byte_len <= contiguous_mapped_bytes_.load(std::memory_order_acquire)) {
            return true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        if (byte_offset + byte_len <= contiguous_mapped_bytes_.load(std::memory_order_relaxed)) {
            return true;
        }
        if (chunk_bytes_ == 0u || chunk_mapped_.empty()) {
            return false;
        }

        const size_t first_chunk = byte_offset / chunk_bytes_;
        const size_t last_chunk  = (byte_offset + byte_len - 1u) / chunk_bytes_;
        if (last_chunk >= chunk_mapped_.size()) {
            return false;
        }

        size_t missing = 0u;
        for (size_t ci = first_chunk; ci <= last_chunk; ++ci) {
            if (chunk_mapped_[ci] == 0u) ++missing;
        }
        if (missing == 0u) {
            return true;
        }

        const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
        if (!api.loaded) return false;
        if (!detail::vmm_ensure_device_ctx(device_)) return false;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        struct MappedChunk {
            size_t                       chunk_idx;
            CUmemGenericAllocationHandle handle;
            size_t                       offset;
            size_t                       size;
        };
        std::vector<MappedChunk> new_chunks;
        new_chunks.reserve(missing);

        auto rollback = [&]() {
            for (auto it = new_chunks.rbegin(); it != new_chunks.rend(); ++it) {
                (void)api.cuMemUnmap(va_ + it->offset, it->size);
                (void)api.cuMemRelease(it->handle);
            }
        };

        for (size_t ci = first_chunk; ci <= last_chunk; ++ci) {
            if (chunk_mapped_[ci] != 0u) continue;
            const size_t off  = ci * chunk_bytes_;
            const size_t step = std::min(chunk_bytes_, reserved_bytes_ - off);
            CUmemGenericAllocationHandle handle = 0;
            if (api.cuMemCreate(&handle, step, &prop, 0) != CUDA_SUCCESS) {
                rollback();
                return false;
            }
            if (api.cuMemMap(va_ + off, step, 0, handle, 0) != CUDA_SUCCESS) {
                (void)api.cuMemRelease(handle);
                rollback();
                return false;
            }
            if (api.cuMemSetAccess(va_ + off, step, &access, 1u) != CUDA_SUCCESS) {
                (void)api.cuMemUnmap(va_ + off, step);
                (void)api.cuMemRelease(handle);
                rollback();
                return false;
            }
            new_chunks.push_back(MappedChunk{ci, handle, off, step});
        }

        /* Zero newly mapped ranges (coalescing contiguous spans) so initcheck sees zero uninitialized reads. */
        size_t i = 0u;
        while (i < new_chunks.size()) {
            const size_t run_off = new_chunks[i].offset;
            size_t run_len = new_chunks[i].size;
            ++i;
            while (i < new_chunks.size() && new_chunks[i].offset == run_off + run_len) {
                run_len += new_chunks[i].size;
                ++i;
            }
            uint8_t* dst = static_cast<uint8_t*>(ptr_) + run_off;
            const cudaError_t zerr = (zero_stream != nullptr)
                ? cudaMemsetAsync(dst, 0, run_len, zero_stream)
                : cudaMemset(dst, 0, run_len);
            if (zerr != cudaSuccess) {
                rollback();
                return false;
            }
        }

        handles_.reserve(handles_.size() + new_chunks.size());
        chunk_spans_.reserve(chunk_spans_.size() + new_chunks.size());
        size_t added_bytes = 0u;
        for (const MappedChunk& c : new_chunks) {
            handles_.push_back(c.handle);
            chunk_spans_.push_back(ChunkSpan{c.offset, c.size});
            chunk_mapped_[c.chunk_idx] = 1u;
            added_bytes += c.size;
        }
        mapped_bytes_.fetch_add(added_bytes, std::memory_order_release);

        size_t contig = contiguous_mapped_bytes_.load(std::memory_order_relaxed);
        size_t ci = contig / chunk_bytes_;
        while (ci < chunk_mapped_.size() && chunk_mapped_[ci] != 0u) {
            const size_t off  = ci * chunk_bytes_;
            const size_t step = std::min(chunk_bytes_, reserved_bytes_ - off);
            contig = off + step;
            ++ci;
        }
        contiguous_mapped_bytes_.store(contig, std::memory_order_release);
        return true;
    }

    /* Unmap and physically release every mapped VMM chunk whose byte offset lies
     * strictly at or above `align_up(used_bytes, granularity_)`, while preserving
     * the reserved VA range `va_` so CUDA Graph device pointers remain stable.
     *
     * Caller MUST synchronize any in-flight GPU work referencing bytes >= used_bytes
     * before calling trim_above(). Clean no-op when not VMM-backed or when no mapped
     * chunks lie at/above keep_bytes. Returns physical bytes freed. */
    size_t trim_above(size_t used_bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!is_vmm_ || ptr_ == nullptr || va_ == 0 ||
            granularity_ == 0u || chunk_bytes_ == 0u || chunk_spans_.empty()) {
            return 0u;
        }

        const size_t keep_bytes = (used_bytes == 0u)
            ? 0u
            : detail::vmm_align_up(used_bytes, granularity_);
        if (keep_bytes >= reserved_bytes_) {
            return 0u;
        }

        bool any_above = false;
        for (const ChunkSpan& sp : chunk_spans_) {
            if (sp.offset >= keep_bytes) {
                any_above = true;
                break;
            }
        }
        if (!any_above) {
            return 0u;
        }

        const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
        if (!api.loaded) return 0u;
        if (!detail::vmm_ensure_device_ctx(device_)) return 0u;

        /* Synchronize device work before cuMemUnmap so no in-flight async cudaMemset
         * or GPU kernel can fault on unmapped trailing chunks. */
        (void)cudaDeviceSynchronize();

        /* Lower the lock-free fast-path watermark BEFORE unmapping so concurrent
         * ensure_mapped() callers targeting >= keep_bytes serialize on mu_. */
        const size_t cur_contig = contiguous_mapped_bytes_.load(std::memory_order_relaxed);
        if (cur_contig > keep_bytes) {
            const size_t safe_contig = (keep_bytes / chunk_bytes_) * chunk_bytes_;
            contiguous_mapped_bytes_.store(safe_contig, std::memory_order_release);
        }

        std::vector<CUmemGenericAllocationHandle> kept_handles;
        std::vector<ChunkSpan>                    kept_spans;
        kept_handles.reserve(handles_.size());
        kept_spans.reserve(chunk_spans_.size());

        size_t freed_bytes = 0u;
        size_t rem_mapped  = 0u;
        const size_t n = std::min(handles_.size(), chunk_spans_.size());
        for (size_t i = 0u; i < n; ++i) {
            const ChunkSpan& sp = chunk_spans_[i];
            const CUmemGenericAllocationHandle h = handles_[i];
            if (sp.offset >= keep_bytes) {
                if (api.cuMemUnmap(va_ + sp.offset, sp.size) == CUDA_SUCCESS) {
                    (void)api.cuMemRelease(h);
                    const size_t ci = sp.offset / chunk_bytes_;
                    if (ci < chunk_mapped_.size()) {
                        chunk_mapped_[ci] = 0u;
                    }
                    freed_bytes += sp.size;
                    continue;
                }
            }
            kept_handles.push_back(h);
            kept_spans.push_back(sp);
            rem_mapped += sp.size;
        }

        handles_.swap(kept_handles);
        chunk_spans_.swap(kept_spans);
        mapped_bytes_.store(rem_mapped, std::memory_order_release);

        size_t contig = 0u;
        for (size_t ci = 0u; ci < chunk_mapped_.size() && chunk_mapped_[ci] != 0u; ++ci) {
            const size_t off  = ci * chunk_bytes_;
            const size_t step = std::min(chunk_bytes_, reserved_bytes_ - off);
            contig = off + step;
        }
        contiguous_mapped_bytes_.store(contig, std::memory_order_release);
        return freed_bytes;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (ptr_ == nullptr) return;
        if (is_vmm_) {
            (void)cudaDeviceSynchronize();
            const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
            if (api.loaded) {
                for (size_t i = chunk_spans_.size(); i > 0u; --i) {
                    const ChunkSpan& sp = chunk_spans_[i - 1u];
                    (void)api.cuMemUnmap(va_ + sp.offset, sp.size);
                }
                for (size_t i = handles_.size(); i > 0u; --i) {
                    (void)api.cuMemRelease(handles_[i - 1u]);
                }
                if (va_ != 0 && reserved_bytes_ > 0u) {
                    (void)api.cuMemAddressFree(va_, reserved_bytes_);
                }
            }
        } else {
            (void)cudaFree(ptr_);
        }
        handles_.clear();
        chunk_spans_.clear();
        chunk_mapped_.clear();
        va_             = 0;
        ptr_            = nullptr;
        reserved_bytes_ = 0u;
        logical_bytes_  = 0u;
        chunk_bytes_    = 0u;
        granularity_    = 0u;
        is_vmm_         = false;
        contiguous_mapped_bytes_.store(0u, std::memory_order_release);
        mapped_bytes_.store(0u, std::memory_order_release);
    }

    void*  data() const        { return ptr_; }
    size_t reserved() const    { return reserved_bytes_; }
    size_t logical() const     { return logical_bytes_; }
    size_t mapped() const      { return mapped_bytes_.load(std::memory_order_acquire); }
    size_t chunk_size() const  { return chunk_bytes_; }
    size_t granularity() const { return granularity_; }
    bool   using_vmm() const   { return is_vmm_; }

private:
    struct ChunkSpan {
        size_t offset;
        size_t size;
    };

    bool fallback_cuda_malloc(size_t max_bytes) {
        void* p = nullptr;
        if (cudaMalloc(&p, max_bytes) != cudaSuccess || p == nullptr) {
            return false;
        }
        if (cudaMemset(p, 0, max_bytes) != cudaSuccess) {
            (void)cudaFree(p);
            return false;
        }
        va_             = 0;
        ptr_            = p;
        reserved_bytes_ = max_bytes;
        logical_bytes_  = max_bytes;
        chunk_bytes_    = 0u;
        granularity_    = 0u;
        is_vmm_         = false;
        chunk_mapped_.clear();
        contiguous_mapped_bytes_.store(max_bytes, std::memory_order_release);
        mapped_bytes_.store(max_bytes, std::memory_order_release);
        return true;
    }

    void move_from(VmmSlab& other) noexcept {
        std::lock_guard<std::mutex> lk(other.mu_);
        va_             = other.va_;
        ptr_            = other.ptr_;
        reserved_bytes_ = other.reserved_bytes_;
        logical_bytes_  = other.logical_bytes_;
        chunk_bytes_    = other.chunk_bytes_;
        granularity_    = other.granularity_;
        device_         = other.device_;
        is_vmm_         = other.is_vmm_;
        handles_        = std::move(other.handles_);
        chunk_spans_    = std::move(other.chunk_spans_);
        chunk_mapped_   = std::move(other.chunk_mapped_);
        contiguous_mapped_bytes_.store(other.contiguous_mapped_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);
        mapped_bytes_.store(other.mapped_bytes_.load(std::memory_order_relaxed), std::memory_order_relaxed);

        other.va_             = 0;
        other.ptr_            = nullptr;
        other.reserved_bytes_ = 0u;
        other.logical_bytes_  = 0u;
        other.chunk_bytes_    = 0u;
        other.granularity_    = 0u;
        other.is_vmm_         = false;
        other.handles_.clear();
        other.chunk_spans_.clear();
        other.chunk_mapped_.clear();
        other.contiguous_mapped_bytes_.store(0u, std::memory_order_relaxed);
        other.mapped_bytes_.store(0u, std::memory_order_relaxed);
    }

    mutable std::mutex                        mu_;
    CUdeviceptr                               va_             = 0;
    void*                                     ptr_            = nullptr;
    size_t                                    reserved_bytes_ = 0u;
    size_t                                    logical_bytes_  = 0u;
    size_t                                    chunk_bytes_    = 0u;
    size_t                                    granularity_    = 0u;
    std::atomic<size_t>                       contiguous_mapped_bytes_{0u};
    std::atomic<size_t>                       mapped_bytes_{0u};
    int                                       device_         = 0;
    bool                                      is_vmm_         = false;
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<ChunkSpan>                    chunk_spans_;
    std::vector<uint8_t>                      chunk_mapped_;
};

} /* namespace sparkles */
