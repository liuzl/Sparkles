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

        va_             = va;
        ptr_            = reinterpret_cast<void*>(va);
        reserved_bytes_ = aligned_reserved;
        granularity_    = gran;
        chunk_bytes_    = eff_chunk;
        is_vmm_         = true;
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
        if (required_bytes <= mapped_bytes_.load(std::memory_order_acquire)) {
            return true;
        }
        if (ptr_ == nullptr || required_bytes > reserved_bytes_) {
            return false;
        }
        if (!is_vmm_) {
            return true;
        }

        std::lock_guard<std::mutex> lk(mu_);
        const size_t cur = mapped_bytes_.load(std::memory_order_relaxed);
        if (required_bytes <= cur) {
            return true;
        }

        const detail::VmmDriverApi& api = detail::VmmDriverApi::instance();
        if (!api.loaded) return false;
        if (!detail::vmm_ensure_device_ctx(device_)) return false;

        const size_t aligned_req = detail::vmm_align_up(required_bytes, chunk_bytes_);
        const size_t target = std::min(aligned_req, reserved_bytes_);
        if (target <= cur) return true;

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device_;

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        struct MappedChunk {
            CUmemGenericAllocationHandle handle;
            size_t                       offset;
            size_t                       size;
        };
        std::vector<MappedChunk> new_chunks;
        const size_t delta = target - cur;
        new_chunks.reserve((delta + chunk_bytes_ - 1u) / chunk_bytes_);

        auto rollback = [&]() {
            for (auto it = new_chunks.rbegin(); it != new_chunks.rend(); ++it) {
                (void)api.cuMemUnmap(va_ + it->offset, it->size);
                (void)api.cuMemRelease(it->handle);
            }
        };

        size_t off = cur;
        while (off < target) {
            const size_t step = std::min(chunk_bytes_, target - off);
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
            new_chunks.push_back(MappedChunk{handle, off, step});
            off += step;
        }

        /* Zero newly mapped range so initcheck sees zero uninitialized reads. */
        uint8_t* dst = static_cast<uint8_t*>(ptr_) + cur;
        const cudaError_t zerr = (zero_stream != nullptr)
            ? cudaMemsetAsync(dst, 0, delta, zero_stream)
            : cudaMemset(dst, 0, delta);
        if (zerr != cudaSuccess) {
            rollback();
            return false;
        }

        handles_.reserve(handles_.size() + new_chunks.size());
        chunk_spans_.reserve(chunk_spans_.size() + new_chunks.size());
        for (const MappedChunk& c : new_chunks) {
            handles_.push_back(c.handle);
            chunk_spans_.push_back(ChunkSpan{c.offset, c.size});
        }
        mapped_bytes_.store(target, std::memory_order_release);
        return true;
    }

    void release() {
        std::lock_guard<std::mutex> lk(mu_);
        if (ptr_ == nullptr) return;
        if (is_vmm_) {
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
        va_             = 0;
        ptr_            = nullptr;
        reserved_bytes_ = 0u;
        logical_bytes_  = 0u;
        chunk_bytes_    = 0u;
        granularity_    = 0u;
        is_vmm_         = false;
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
        other.mapped_bytes_.store(0u, std::memory_order_relaxed);
    }

    mutable std::mutex                        mu_;
    CUdeviceptr                               va_             = 0;
    void*                                     ptr_            = nullptr;
    size_t                                    reserved_bytes_ = 0u;
    size_t                                    logical_bytes_  = 0u;
    size_t                                    chunk_bytes_    = 0u;
    size_t                                    granularity_    = 0u;
    std::atomic<size_t>                       mapped_bytes_{0u};
    int                                       device_         = 0;
    bool                                      is_vmm_         = false;
    std::vector<CUmemGenericAllocationHandle> handles_;
    std::vector<ChunkSpan>                    chunk_spans_;
};

} /* namespace sparkles */
