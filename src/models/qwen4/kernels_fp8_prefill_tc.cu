/*
 * Clean-Room MIT SM121 (NVIDIA Blackwell GB10, sm_121a) TMA + QMMA.16832
 * FP8 E4M3 Dense Prefill GEMM Suite for Qwen4-35B-A3B.
 *
 * Key Architectural Features:
 *   - Hardware 2D TMA (cp.async.bulk.tensor.2d) with SWIZZLE_64B / SWIZZLE_128B
 *     resolved lazily via cudaGetDriverEntryPointByVersion (ZERO -lcuda dependency).
 *   - Multi-stage (2/3/4-stage) mbarrier ring buffer with ZERO WAR/WAW/RAW hazards.
 *   - Software-pipelined bank-conflict-free ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16
 *     overlapping A/B fragment reloads across k-substeps with mma.sync.aligned.m16n8k32.
 *   - L2-coherent serpentine CTA swizzle + matched L2::cache_hint (evict_last on pinned
 *     stationary operand, evict_first on streaming operand) tuned for 48-SM GB10 (24 MiB L2).
 *   - Inline FP32 register epilogue applying a_scale[m] * b_scale[n] * extra_scale
 *     with 128-bit coalesced BF16/FP16/FP32 stores (streaming st.cs for large >20 MiB outputs).
 *   - Single-kernel fused AND Split-K HC Down (GEMM + scale/hc + SiLU + per-token E4M3 quantize).
 *   - Single-kernel fused MoE Shared Gate+Up+SwiGLU+FP8 Quantize (reads X_fp8 1.00x, zero
 *     intermediate BF16 writes!).
 *   - 100% STACK:0 LOCAL:0, CALL.REL == 0 (inline PTX ex2/rcp fast_silu, 2D grid dividers).
 */

#include "kernels_fp8_prefill_tc.h"
#include "core/sm121_primitives.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <mutex>

namespace qwen4 {

using sparkles::sm121::bf16x2_hi_f32;
using sparkles::sm121::bf16x2_lo_f32;
using sparkles::sm121::dev_float4_to_e4m3x4_rn;
using sparkles::sm121::fp8x2_to_f32x2;
using sparkles::sm121::l2_discard_128b;
using sparkles::sm121::l2_evict_first_policy;
using sparkles::sm121::mma_m16n8k32_e4m3_f32;

namespace {

/* ============================================================================
 * 1. Device PTX Primitives (Zero CALL.REL, Zero Spills)
 * ============================================================================ */

__device__ __forceinline__ void fp8_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ uint64_t fp8_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

/* Overflow-safe inline PTX fast SiLU (ZERO CALL.REL, < 1e-6 rel error vs IEEE expf). */
__device__ __forceinline__ float fp8_fast_silu_f32(float x) {
    constexpr float kNegLog2E = -1.4426950408889634f;
    const float ax = fabsf(x);
    float e;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(ax * kNegLog2E));
    float inv;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(inv) : "f"(1.0f + e));
    const float sig = (x >= 0.0f) ? inv : (e * inv);
    return x * sig;
}

__device__ __forceinline__ float fp8_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fp8_fast_sigmoid_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
}

__device__ __forceinline__ float4 fp8_ld_cg_f4(const float* ptr) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void fp8_ld_cg_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w) : "l"(ptr) : "memory");
    asm volatile("ld.global.cg.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(reinterpret_cast<const uint8_t*>(ptr) + 16u) : "memory");
}

__device__ __forceinline__ void fp8_st_ef_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    fp8_st_cs_u4(ptr, v);
#endif
}

__device__ __forceinline__ void fp8_st_ef_256b_u8(void* ptr, uint64_t pol, uint4 lo, uint4 hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(pol) : "memory");
#else
    (void)pol;
    fp8_st_cs_u4(ptr, lo);
    fp8_st_cs_u4(reinterpret_cast<uint8_t*>(ptr) + 16u, hi);
#endif
}

/* Lazy CUDA-Graph-safe self-resetting barrier/meta pool for Sprint 38B single-kernel fused HC Down/Up.
 * All counters are zeroed once at allocation and atomically reset to 0 by the last-arriving CTA before
 * kernel completion -> ZERO cudaMemset nodes in captured graphs, 100% deterministic, deadlock-free! */
struct HcTmaSyncPool {
    std::mutex mu;
    int        dev          = -1;
    uint32_t*  d_down_done  = nullptr; /* [256] uint32 (supports M <= 16384 @ BM=64) */
    uint32_t*  d_up_done    = nullptr; /* [256] uint32 */
    float*     d_up_meta_mx = nullptr; /* [8192 * 16] float (512 KiB) */
    float*     d_up_meta_sh = nullptr; /* [8192 * 16] float (512 KiB) */

    static HcTmaSyncPool& instance() {
        static HcTmaSyncPool p;
        return p;
    }

    bool ensure(int cur_dev, cudaStream_t stream) {
        std::lock_guard<std::mutex> lk(mu);
        if (dev == cur_dev && d_down_done && d_up_done && d_up_meta_mx && d_up_meta_sh) return true;
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                               (cap_status != cudaStreamCaptureStatusNone);
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);

        bool ok = true;
        if (!d_down_done && cudaMalloc(&d_down_done, 256u * sizeof(uint32_t)) != cudaSuccess) ok = false;
        if (ok && !d_up_done && cudaMalloc(&d_up_done, 256u * sizeof(uint32_t)) != cudaSuccess) ok = false;
        if (ok && !d_up_meta_mx && cudaMalloc(&d_up_meta_mx, 8192ull * 16ull * sizeof(float)) != cudaSuccess) ok = false;
        if (ok && !d_up_meta_sh && cudaMalloc(&d_up_meta_sh, 8192ull * 16ull * sizeof(float)) != cudaSuccess) ok = false;
        if (ok) {
            if (cudaMemset(d_down_done, 0, 256u * sizeof(uint32_t)) != cudaSuccess) ok = false;
            if (cudaMemset(d_up_done,   0, 256u * sizeof(uint32_t)) != cudaSuccess) ok = false;
        }
        if (swapped) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (ok) dev = cur_dev;
        return ok;
    }
};

__device__ __forceinline__ void fp8_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void fp8_mbar_init(uint64_t* m, uint32_t cnt) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(cnt) : "memory");
}

__device__ __forceinline__ void fp8_mbar_expect_tx(uint64_t* m, uint32_t bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void fp8_mbar_wait(uint64_t* m, uint32_t phase) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "L_FP8TC_MBW_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_FP8TC_MBW_%=;\n\t}\n"
        :: "r"(s), "r"(phase) : "memory");
}

__device__ __forceinline__ void fp8_tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1)
{
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms) : "memory");
}

__device__ __forceinline__ void fp8_tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint)
{
#if SPARKLES_HAS_L2_CACHE_HINT
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms), "l"(hint) : "memory");
#else
    (void)hint;
    fp8_tma_load_2d(smem_dst, tmap, mbar, c0, c1);
#endif
}
#endif

__device__ __forceinline__ uint8_t fp8_f32_to_e4m3_rn(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0xFFu);
}

template <uint32_t BK>
__device__ __forceinline__ uint32_t swiz_u4(uint32_t row, uint32_t c16) {
    if constexpr (BK == 64u) {
        return c16 ^ ((row >> 1) & 3u);
    } else {
        return c16 ^ (row & 7u);
    }
}

__device__ __forceinline__ void cta_swizzle_l2_coherent(
    uint32_t m_tiles, uint32_t n_tiles, uint32_t M, uint32_t N, uint32_t K,
    uint32_t l2_hints, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t flat = blockIdx.y * n_tiles + blockIdx.x;
    const bool w_stationary = (l2_hints == 2u) || (l2_hints == 0u && N < M);

    if (w_stationary) {
        /* When streaming X (l2_hints==2) and W fits in L2 (<=12 MiB), span all n_tiles so X is read 1.00x.
         * When both operands fit in L2 (l2_hints==0), cap group at 8 to prevent L2 partition hotspots! */
        const uint64_t w_bytes = static_cast<uint64_t>(N) * K;
        const uint32_t grp_n = (l2_hints == 2u && w_bytes <= 12ull * 1024ull * 1024ull)
                               ? n_tiles
                               : ((n_tiles < 8u) ? n_tiles : 8u);
        const uint32_t g_n = (grp_n == 0u) ? 1u : grp_n;
        const uint32_t tiles_per_grp = m_tiles * g_n;
        const uint32_t grp_id = flat / tiles_per_grp;
        const uint32_t rem    = flat - grp_id * tiles_per_grp;
        const uint32_t n_base = grp_id * g_n;
        const uint32_t grp_w  = (n_tiles - n_base < g_n) ? (n_tiles - n_base) : g_n;
        const uint32_t m_step = rem / grp_w;
        const uint32_t n_off  = rem - m_step * grp_w;
        bn_idx = n_base + n_off;
        bm_idx = (grp_id & 1u) ? (m_tiles - 1u - m_step) : m_step;
    } else {
        /* When streaming W (l2_hints==1) and X fits in L2 (<=12 MiB), span all m_tiles so W is read 1.00x.
         * When both operands fit in L2 (l2_hints==0), cap group at 8 to prevent L2 partition hotspots! */
        const uint64_t x_bytes = static_cast<uint64_t>(M) * K;
        const uint32_t grp_m = (l2_hints == 1u && x_bytes <= 12ull * 1024ull * 1024ull)
                               ? m_tiles
                               : ((m_tiles < 8u) ? m_tiles : 8u);
        const uint32_t g_m = (grp_m == 0u) ? 1u : grp_m;
        const uint32_t tiles_per_grp = n_tiles * g_m;
        const uint32_t grp_id = flat / tiles_per_grp;
        const uint32_t rem    = flat - grp_id * tiles_per_grp;
        const uint32_t m_base = grp_id * g_m;
        const uint32_t grp_h  = (m_tiles - m_base < g_m) ? (m_tiles - m_base) : g_m;
        const uint32_t n_step = rem / grp_h;
        const uint32_t m_off  = rem - n_step * grp_h;
        bm_idx = m_base + m_off;
        bn_idx = (grp_id & 1u) ? (n_tiles - 1u - n_step) : n_step;
    }
}

/* ============================================================================
 * 2. Zero-lcuda Lazy TMA Encoder + Thread-Local Descriptor Cache
 * ============================================================================ */

struct TmaEncoderRuntime {
    std::mutex                        mu;
    PFN_cuTensorMapEncodeTiled_v12000 pfn_encode = nullptr;
    bool                              probed     = false;

    static TmaEncoderRuntime& instance() {
        static TmaEncoderRuntime rt;
        return rt;
    }

    PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
        std::lock_guard<std::mutex> lk(mu);
        if (!probed) {
            probed = true;
            void* fn = nullptr;
            cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(
                    "cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &qres) == cudaSuccess &&
                qres == cudaDriverEntryPointSuccess && fn != nullptr) {
                pfn_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
            }
        }
        return pfn_encode;
    }
};

struct TmaCacheEntry {
    const void* ptr        = nullptr;
    uint32_t    rows       = 0u;
    uint32_t    cols       = 0u;
    uint32_t    box_cols   = 0u;
    uint32_t    box_rows   = 0u;
    uint32_t    l2_promo   = 0u;
    bool        valid      = false;
    CUtensorMap tmap{};
};

static bool encode_tma_2d_u8_cached(
    CUtensorMap& out_tm,
    const void* ptr,
    uint32_t rows,
    uint32_t cols,
    uint32_t box_cols,
    uint32_t box_rows,
    CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
{
    if (ptr == nullptr || rows == 0u || cols == 0u) return false;
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) != 0u || (cols & 15u) != 0u) return false;

    static constexpr uint32_t kCacheSize = 64u;
    thread_local TmaCacheEntry cache[kCacheSize];

    const uintptr_t p_bits = reinterpret_cast<uintptr_t>(ptr);
    const uint32_t slot = static_cast<uint32_t>(
        ((p_bits >> 8) ^ (p_bits >> 17) ^ (static_cast<uintptr_t>(rows) * 131u) ^
         (static_cast<uintptr_t>(cols) * 17u) ^ (static_cast<uintptr_t>(box_cols) << 3) ^
         box_rows ^ static_cast<uint32_t>(l2_promo)) & (kCacheSize - 1u));

    TmaCacheEntry& e = cache[slot];
    if (e.valid && e.ptr == ptr && e.rows == rows && e.cols == cols &&
        e.box_cols == box_cols && e.box_rows == box_rows &&
        e.l2_promo == static_cast<uint32_t>(l2_promo)) {
        out_tm = e.tmap;
        return true;
    }

    auto fn = TmaEncoderRuntime::instance().get_encoder();
    if (!fn) return false;

    const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols)};
    const cuuint32_t bdim[2] = {box_cols, box_rows};
    const cuuint32_t estr[2] = {1u, 1u};
    const CUtensorMapSwizzle swiz =
        (box_cols == 128u) ? CU_TENSOR_MAP_SWIZZLE_128B : CU_TENSOR_MAP_SWIZZLE_64B;

    CUtensorMap tm{};
    if (fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
           gdim, gstr, bdim, estr,
           CU_TENSOR_MAP_INTERLEAVE_NONE, swiz,
           l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) != CUDA_SUCCESS) {
        return false;
    }

    e.ptr      = ptr;
    e.rows     = rows;
    e.cols     = cols;
    e.box_cols = box_cols;
    e.box_rows = box_rows;
    e.l2_promo = static_cast<uint32_t>(l2_promo);
    e.tmap     = tm;
    e.valid    = true;
    out_tm     = tm;
    return true;
}

template <auto KernelFn>
static bool ensure_kernel_smem(uint32_t smem_bytes, bool max_carveout = true) {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [&]() {
        bool good = true;
        if (smem_bytes > 48u * 1024u) {
            good = (cudaFuncSetAttribute(
                        KernelFn,
                        cudaFuncAttributeMaxDynamicSharedMemorySize,
                        static_cast<int>(smem_bytes)) == cudaSuccess);
        }
        if (good && max_carveout) {
            cudaFuncSetAttribute(
                KernelFn,
                cudaFuncAttributePreferredSharedMemoryCarveout,
                cudaSharedmemCarveoutMaxShared);
        }
        ok = good;
    });
    return ok;
}

/* ============================================================================
 * 3. Software-Pipelined Warp Compute Body (Zero-Stall ldmatrix Across ks!)
 * ============================================================================ */

template <uint32_t BM, uint32_t BN, uint32_t BK, uint32_t kMT>
__device__ __forceinline__ void warp_qmma_stage(
    float (&d0)[kMT][8], float (&d1)[kMT][8], float (&d2)[kMT][8], float (&d3)[kMT][8],
    const uint4 (&s_A)[BM][BK >> 4],
    const uint4 (&s_B)[BN][BK >> 4],
    uint32_t a_row_base, uint32_t ldm_a_c16,
    uint32_t b_row_base, uint32_t ldm_b_c16)
{
    constexpr uint32_t kKSteps = BK >> 5;
    uint32_t a0[kMT], a1[kMT], a2[kMT], a3[kMT];
    uint32_t b0, b1, b2, b3;

    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t ar = a_row_base + im * 16u;
        fp8_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_A[ar][swiz_u4<BK>(ar, ldm_a_c16)]);
    }
    fp8_ldmatrix_x4(b0, b1, b2, b3, &s_B[b_row_base][swiz_u4<BK>(b_row_base, ldm_b_c16)]);

    #pragma unroll
    for (uint32_t ks = 0u; ks < kKSteps; ++ks) {
        const uint32_t bc = ks * 2u + ldm_b_c16;
        const uint32_t ac_next = (ks + 1u) * 2u + ldm_a_c16;
        const uint32_t bc_next = (ks + 1u) * 2u + ldm_b_c16;

        #pragma unroll
        for (uint32_t ip = 0u; ip < 3u; ++ip) {
            uint32_t bn0_r, bn1_r, bn2_r, bn3_r;
            const uint32_t br_next = b_row_base + (ip + 1u) * 16u;
            fp8_ldmatrix_x4(bn0_r, bn1_r, bn2_r, bn3_r, &s_B[br_next][swiz_u4<BK>(br_next, bc)]);
            #pragma unroll
            for (uint32_t im = 0u; im < kMT; ++im) {
                mma_m16n8k32_e4m3_f32(d0[im][ip * 2u],      d1[im][ip * 2u],
                                      d2[im][ip * 2u],      d3[im][ip * 2u],
                                      a0[im], a1[im], a2[im], a3[im], b0, b1);
                mma_m16n8k32_e4m3_f32(d0[im][ip * 2u + 1u], d1[im][ip * 2u + 1u],
                                      d2[im][ip * 2u + 1u], d3[im][ip * 2u + 1u],
                                      a0[im], a1[im], a2[im], a3[im], b2, b3);
            }
            b0 = bn0_r; b1 = bn1_r; b2 = bn2_r; b3 = bn3_r;
        }

        uint32_t b_next0 = 0u, b_next1 = 0u, b_next2 = 0u, b_next3 = 0u;
        if (ks + 1u < kKSteps) {
            fp8_ldmatrix_x4(b_next0, b_next1, b_next2, b_next3,
                            &s_B[b_row_base][swiz_u4<BK>(b_row_base, bc_next)]);
        }
        #pragma unroll
        for (uint32_t im = 0u; im < kMT; ++im) {
            mma_m16n8k32_e4m3_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6],
                                  a0[im], a1[im], a2[im], a3[im], b0, b1);
            mma_m16n8k32_e4m3_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7],
                                  a0[im], a1[im], a2[im], a3[im], b2, b3);
            if (ks + 1u < kKSteps) {
                const uint32_t ar = a_row_base + im * 16u;
                fp8_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_A[ar][swiz_u4<BK>(ar, ac_next)]);
            }
        }
        b0 = b_next0; b1 = b_next1; b2 = b_next2; b3 = b_next3;
    }
}

/* ============================================================================
 * 4. Core Templated SM121 TMA + QMMA.16832 FP8 GEMM Kernel
 * ============================================================================ */

template <
    uint32_t BM,
    uint32_t BN,
    uint32_t BK,
    uint32_t WM_WARPS,
    uint32_t WN_WARPS,
    uint32_t STAGES,
    uint32_t MIN_BLOCKS,
    uint32_t OUT_MODE,
    bool     ST_CS>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32u, MIN_BLOCKS)
k_fp8_prefill_qmma_tma(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    void* __restrict__ Y_out,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t split_k,
    uint32_t use_l2_hints)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");
    static_assert(BN / WN_WARPS == 64u, "Each warp covers 64 N-cols");
    static_assert(BM % (WM_WARPS * 16u) == 0u, "BM must be a multiple of WM_WARPS*16");
    static_assert(STAGES >= 2u && STAGES <= 4u, "STAGES must be 2..4");

    constexpr uint32_t kThreads     = WM_WARPS * WN_WARPS * 32u;
    constexpr uint32_t kWM          = BM / WM_WARPS;
    constexpr uint32_t kMT          = kWM / 16u;
    constexpr uint32_t kC16         = BK >> 4;
    constexpr uint32_t kTxBytes     = (BM + BN) * BK;
    constexpr uint32_t kOutStride16 = BN + 8u;
    constexpr uint32_t kEpF32Rows   = (BM >= 32u) ? (BM / 2u) : BM;
    constexpr uint32_t kEpF32Passes = BM / kEpF32Rows;
    constexpr uint32_t kOutStride32 = BN + 4u;

    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    const uint32_t sk_idx  = (OUT_MODE == 3u) ? blockIdx.z : 0u;

    uint32_t bm_idx = 0u, bn_idx = 0u;
    cta_swizzle_l2_coherent(m_tiles, n_tiles, M, N, K, use_l2_hints, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * BM;
    const uint32_t bn0  = bn_idx * BN;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp / WN_WARPS;
    const uint32_t wn   = warp - wm * WN_WARPS;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t total_kt = K / BK;
    uint32_t k_beg = 0u;
    uint32_t k_end = total_kt;
    if constexpr (OUT_MODE == 3u) {
        const uint32_t base_kt = total_kt / split_k;
        const uint32_t rem_kt  = total_kt - base_kt * split_k;
        k_beg = sk_idx * base_kt + ((sk_idx < rem_kt) ? sk_idx : rem_kt);
        k_end = k_beg + base_kt + ((sk_idx < rem_kt) ? 1u : 0u);
    }
    const uint32_t n_kt = (k_end > k_beg) ? (k_end - k_beg) : 0u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(128) uint16_t s_out16[BM][kOutStride16];
                alignas(16)  float    s_asc[BM];
                alignas(16)  float    s_bsc[BN];
            } e16;
            struct {
                alignas(128) float s_out32[kEpF32Rows][kOutStride32];
                alignas(16)  float s_asc[BM];
                alignas(16)  float s_bsc[BN];
            } e32;
        } u;
        uint64_t mb[STAGES];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const bool     use_h = (use_l2_hints != 0u);
    const uint64_t h_ef  = (tid == 0u && use_h) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el  = (tid == 0u && use_h) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_stage = [&](uint32_t st, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            if (use_h) {
                const uint64_t hA = (use_l2_hints == 2u) ? h_ef : h_el;
                const uint64_t hB = (use_l2_hints == 2u) ? h_el : h_ef;
                fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), hA);
                if constexpr (BM == 256u) {
                    fp8_tma_load_2d_hint(&sm.u.p.s_A[st][128][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0 + 128u), hA);
                }
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0), hB);
                if constexpr (BN == 256u) {
                    fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), hB);
                }
            } else {
                fp8_tma_load_2d(&sm.u.p.s_A[st][0][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                if constexpr (BM == 256u) {
                    fp8_tma_load_2d(&sm.u.p.s_A[st][128][0], &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0 + 128u));
                }
                fp8_tma_load_2d(&sm.u.p.s_B[st][0][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0));
                if constexpr (BN == 256u) {
                    fp8_tma_load_2d(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
                }
            }
        }
    };

    const uint32_t preload = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    #pragma unroll
    for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
        if (s < preload) {
            issue_stage(s, k_beg + s);
        }
    }

    float d0[kMT][8], d1[kMT][8], d2[kMT][8], d3[kMT][8];
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            d0[im][in] = 0.0f;
            d1[im][in] = 0.0f;
            d2[im][in] = 0.0f;
            d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active  = (bm0 + wm * kWM < M);
    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * kWM + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    uint32_t st_cur = 0u;
    uint32_t st_iss = (STAGES - 1u);
    uint32_t phase  = 0u;

    for (uint32_t iter = 0u; iter < n_kt; ++iter) {
        if (iter + (STAGES - 1u) < n_kt) {
            issue_stage(st_iss, k_beg + iter + (STAGES - 1u));
        }
        fp8_mbar_wait(&sm.mb[st_cur], phase);

        if (wm_active) {
            warp_qmma_stage<BM, BN, BK, kMT>(
                d0, d1, d2, d3,
                sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
                a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);
        }

        __syncthreads();
        st_iss = st_cur;
        ++st_cur;
        if (st_cur == STAGES) {
            st_cur = 0u;
            phase ^= 1u;
        }
    }

    if constexpr (OUT_MODE == 0u || OUT_MODE == 1u) {
        static_assert(sizeof(sm.u.e16) <= sizeof(sm.u.p), "e16 epilogue exceeds pipeline SMEM");

        for (uint32_t i = tid; i < BM; i += kThreads) {
            const float asc = (a_scale != nullptr && bm0 + i < M) ? __ldg(a_scale + bm0 + i) : 1.0f;
            sm.u.e16.s_asc[i] = asc * extra_scale;
        }
        for (uint32_t i = tid; i < BN; i += kThreads) {
            sm.u.e16.s_bsc[i] = (b_scale != nullptr && bn0 + i < N) ? __ldg(b_scale + bn0 + i) : 1.0f;
        }
        __syncthreads();

        if (wm_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < kMT; ++im) {
                const uint32_t r0 = wm * kWM + im * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                const float sa0 = sm.u.e16.s_asc[r0];
                const float sa1 = sm.u.e16.s_asc[r1];
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
                    const float sb0 = sm.u.e16.s_bsc[c0];
                    const float sb1 = sm.u.e16.s_bsc[c0 + 1u];
                    const float v0 = d0[im][in] * (sa0 * sb0);
                    const float v1 = d1[im][in] * (sa0 * sb1);
                    const float v2 = d2[im][in] * (sa1 * sb0);
                    const float v3 = d3[im][in] * (sa1 * sb1);
                    if constexpr (OUT_MODE == 0u) {
                        const __nv_bfloat162 p0 = __float22bfloat162_rn(make_float2(v0, v1));
                        const __nv_bfloat162 p1 = __float22bfloat162_rn(make_float2(v2, v3));
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r0][c0]) = *reinterpret_cast<const uint32_t*>(&p0);
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r1][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
                    } else {
                        const __half2 p0 = __float22half2_rn(make_float2(v0, v1));
                        const __half2 p1 = __float22half2_rn(make_float2(v2, v3));
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r0][c0]) = *reinterpret_cast<const uint32_t*>(&p0);
                        *reinterpret_cast<uint32_t*>(&sm.u.e16.s_out16[r1][c0]) = *reinterpret_cast<const uint32_t*>(&p1);
                    }
                }
            }
        }
        __syncthreads();

        uint16_t* Y16 = reinterpret_cast<uint16_t*>(Y_out);
        const bool y_aligned = ((reinterpret_cast<uintptr_t>(Y16) & 15u) == 0u) && ((N & 7u) == 0u);
        constexpr uint32_t kColsU4 = BN >> 3;
        constexpr uint32_t kTotU4  = BM * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t r_loc = idx / kColsU4;
            const uint32_t c8    = idx - r_loc * kColsU4;
            const uint32_t gm    = bm0 + r_loc;
            const uint32_t gn    = bn0 + c8 * 8u;
            if (gm < M) {
                if (y_aligned && gn + 8u <= N) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e16.s_out16[r_loc][c8 * 8u]);
                    uint16_t* dst = Y16 + static_cast<size_t>(gm) * N + gn;
                    if constexpr (ST_CS) {
                        fp8_st_cs_u4(dst, v);
                    } else {
                        *reinterpret_cast<uint4*>(dst) = v;
                    }
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        Y16[static_cast<size_t>(gm) * N + gn + j] = sm.u.e16.s_out16[r_loc][c8 * 8u + j];
                    }
                }
            }
        }
    } else {
        static_assert(sizeof(sm.u.e32) <= sizeof(sm.u.p), "e32 epilogue exceeds pipeline SMEM");

        if constexpr (OUT_MODE == 2u) {
            for (uint32_t i = tid; i < BM; i += kThreads) {
                const float asc = (a_scale != nullptr && bm0 + i < M) ? __ldg(a_scale + bm0 + i) : 1.0f;
                sm.u.e32.s_asc[i] = asc * extra_scale;
            }
            for (uint32_t i = tid; i < BN; i += kThreads) {
                sm.u.e32.s_bsc[i] = (b_scale != nullptr && bn0 + i < N) ? __ldg(b_scale + bn0 + i) : 1.0f;
            }
            __syncthreads();
        }

        float* Y32 = reinterpret_cast<float*>(Y_out);
        if constexpr (OUT_MODE == 3u) {
            Y32 += static_cast<size_t>(sk_idx) * static_cast<size_t>(M) * static_cast<size_t>(N);
        }
        const bool y_aligned = ((reinterpret_cast<uintptr_t>(Y32) & 15u) == 0u) && ((N & 3u) == 0u);
        constexpr uint32_t kColsF4 = BN >> 2;
        constexpr uint32_t kTotF4  = kEpF32Rows * kColsF4;

        #pragma unroll
        for (uint32_t half = 0u; half < kEpF32Passes; ++half) {
            const uint32_t row_lo = half * kEpF32Rows;
            const uint32_t row_hi = row_lo + kEpF32Rows;
            if (wm_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < kMT; ++im) {
                    const uint32_t r_tile = wm * kWM + im * 16u;
                    if (r_tile >= row_lo && r_tile < row_hi) {
                        const uint32_t r0_g = r_tile + gid;
                        const uint32_t r1_g = r0_g + 8u;
                        const uint32_t r0_s = r0_g - row_lo;
                        const uint32_t r1_s = r1_g - row_lo;
                        const float sa0 = (OUT_MODE == 2u) ? sm.u.e32.s_asc[r0_g] : 1.0f;
                        const float sa1 = (OUT_MODE == 2u) ? sm.u.e32.s_asc[r1_g] : 1.0f;
                        #pragma unroll
                        for (uint32_t in = 0u; in < 8u; ++in) {
                            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
                            if constexpr (OUT_MODE == 2u) {
                                const float sb0 = sm.u.e32.s_bsc[c0];
                                const float sb1 = sm.u.e32.s_bsc[c0 + 1u];
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r0_s][c0]) =
                                    make_float2(d0[im][in] * (sa0 * sb0), d1[im][in] * (sa0 * sb1));
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r1_s][c0]) =
                                    make_float2(d2[im][in] * (sa1 * sb0), d3[im][in] * (sa1 * sb1));
                            } else {
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r0_s][c0]) =
                                    make_float2(d0[im][in], d1[im][in]);
                                *reinterpret_cast<float2*>(&sm.u.e32.s_out32[r1_s][c0]) =
                                    make_float2(d2[im][in], d3[im][in]);
                            }
                        }
                    }
                }
            }
            __syncthreads();

            for (uint32_t idx = tid; idx < kTotF4; idx += kThreads) {
                const uint32_t r_loc = idx / kColsF4;
                const uint32_t c4    = idx - r_loc * kColsF4;
                const uint32_t gm    = bm0 + row_lo + r_loc;
                const uint32_t gn    = bn0 + c4 * 4u;
                if (gm < M) {
                    if (y_aligned && gn + 4u <= N) {
                        const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e32.s_out32[r_loc][c4 * 4u]);
                        float* dst = Y32 + static_cast<size_t>(gm) * N + gn;
                        if constexpr (ST_CS) {
                            fp8_st_cs_u4(dst, v);
                        } else {
                            *reinterpret_cast<uint4*>(dst) = v;
                        }
                    } else if (gn < N) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 4u && gn + j < N; ++j) {
                            Y32[static_cast<size_t>(gm) * N + gn + j] = sm.u.e32.s_out32[r_loc][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half + 1u < kEpF32Passes) {
                __syncthreads();
            }
        }
    }
#else
    (void)tmapA; (void)tmapB; (void)Y_out; (void)a_scale; (void)b_scale;
    (void)M; (void)N; (void)K; (void)extra_scale; (void)split_k; (void)use_l2_hints;
#endif
}

/* ============================================================================
 * 5. Single-Kernel Fused HC Down (N == 256, ZERO CALL.REL, ZERO Scratch)
 * ============================================================================ */

template <uint32_t BM, uint32_t BK, uint32_t WM_WARPS, uint32_t STAGES, uint32_t MIN_BLOCKS>
__global__ void __launch_bounds__(WM_WARPS * 4u * 32u, MIN_BLOCKS)
k_fp8_hc_down_fused_single(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K,
    float inv_hc)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u || BM == 48u, "BM must be 16, 32, or 48");
    static_assert(BM / WM_WARPS == 16u, "Each M-warp handles 16 rows");
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");

    constexpr uint32_t BN       = 256u;
    constexpr uint32_t kThreads = WM_WARPS * 4u * 32u;
    constexpr uint32_t kC16     = BK >> 4;
    constexpr uint32_t kTxBytes = (BM + BN) * BK;

    const uint32_t bm0  = blockIdx.x * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;
    const uint32_t wn   = warp & 3u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    if (bm0 >= M) {
        for (uint32_t r = 0u; r < BM; ++r) {
            const uint32_t gm = bm0 + r;
            if (gm < Tp) {
                for (uint32_t c = tid; c < 256u; c += kThreads) {
                    dst_fp8[static_cast<size_t>(gm) * 256u + c] = 0u;
                }
                if (tid == 0u) dst_scale[gm] = 1.0f;
            }
        }
        return;
    }

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(16) float s_wmax[BM][4];
                alignas(16) float s_asc[BM];
                alignas(16) float s_bsc[BN];
                alignas(16) float s_inv_sc[BM];
                alignas(16) uint8_t s_q[BM][256];
            } e;
        } u;
        uint64_t mb[STAGES];
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "HC single epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_stage = [&](uint32_t st, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0],   &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_ef);
            fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0],   &tmapB, &sm.mb[st], kc, 0,   h_el);
            fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, 128, h_el);
        }
    };

    const uint32_t n_kt = K / BK;
    const uint32_t preload = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    #pragma unroll
    for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
        if (s < preload) issue_stage(s, s);
    }

    float d0[1][8], d1[1][8], d2[1][8], d3[1][8];
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        d0[0][in] = 0.0f; d1[0][in] = 0.0f; d2[0][in] = 0.0f; d3[0][in] = 0.0f;
    }

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * 16u + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    uint32_t st_cur = 0u;
    uint32_t st_iss = (STAGES - 1u);
    uint32_t phase  = 0u;

    for (uint32_t iter = 0u; iter < n_kt; ++iter) {
        if (iter + (STAGES - 1u) < n_kt) {
            issue_stage(st_iss, iter + (STAGES - 1u));
        }
        fp8_mbar_wait(&sm.mb[st_cur], phase);

        warp_qmma_stage<BM, BN, BK, 1u>(
            d0, d1, d2, d3,
            sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
            a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);

        __syncthreads();
        st_iss = st_cur;
        ++st_cur;
        if (st_cur == STAGES) {
            st_cur = 0u;
            phase ^= 1u;
        }
    }

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        sm.u.e.s_asc[tid] = (gm < M) ? (__ldg(x_scale + gm) * inv_hc) : 0.0f;
    }
    for (uint32_t i = tid; i < 256u; i += kThreads) {
        sm.u.e.s_bsc[i] = __ldg(w_scale + i);
    }
    __syncthreads();

    const uint32_t r0 = wm * 16u + gid;
    const uint32_t r1 = r0 + 8u;
    const float sa0 = sm.u.e.s_asc[r0];
    const float sa1 = sm.u.e.s_asc[r1];

    float v0[8], v1[8], v2[8], v3[8];
    float mx0 = 0.0f, mx1 = 0.0f;
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
        const float sb0 = sm.u.e.s_bsc[c0];
        const float sb1 = sm.u.e.s_bsc[c0 + 1u];
        v0[in] = fp8_fast_silu_f32(d0[0][in] * (sa0 * sb0));
        v1[in] = fp8_fast_silu_f32(d1[0][in] * (sa0 * sb1));
        v2[in] = fp8_fast_silu_f32(d2[0][in] * (sa1 * sb0));
        v3[in] = fp8_fast_silu_f32(d3[0][in] * (sa1 * sb1));
        mx0 = fmaxf(mx0, fmaxf(fabsf(v0[in]), fabsf(v1[in])));
        mx1 = fmaxf(mx1, fmaxf(fabsf(v2[in]), fabsf(v3[in])));
    }

    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    if (tid4 == 0u) {
        sm.u.e.s_wmax[r0][wn] = mx0;
        sm.u.e.s_wmax[r1][wn] = mx1;
    }
    __syncthreads();

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        if (gm < M) {
            const float bmx = fmaxf(
                fmaxf(sm.u.e.s_wmax[tid][0], sm.u.e.s_wmax[tid][1]),
                fmaxf(sm.u.e.s_wmax[tid][2], sm.u.e.s_wmax[tid][3]));
            const float sc = bmx * (1.0f / 448.0f);
            const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[gm] = eff_sc;
            sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
        } else if (gm < Tp) {
            dst_scale[gm] = 1.0f;
            sm.u.e.s_inv_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    const float inv0 = sm.u.e.s_inv_sc[r0];
    const float inv1 = sm.u.e.s_inv_sc[r1];
    #pragma unroll
    for (uint32_t in = 0u; in < 8u; ++in) {
        const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
        const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v0[in] * inv0)) |
                           (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v1[in] * inv0)) << 8);
        const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v2[in] * inv1)) |
                           (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v3[in] * inv1)) << 8);
        *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
        *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
    }
    __syncthreads();

    constexpr uint32_t kTotU4 = BM * 16u;
    for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
        const uint32_t r_loc = idx >> 4;
        const uint32_t c16   = idx & 15u;
        const uint32_t gm    = bm0 + r_loc;
        if (gm < Tp) {
            const uint4 v = (gm < M)
                ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 256u + c16 * 16u) = v;
        }
    }
#else
    (void)tmapA; (void)tmapB; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)w_scale; (void)M; (void)Tp; (void)K; (void)inv_hc;
#endif
}

/* Grid-stride single-kernel TMA Fused HC Down (N == 256, ZERO d_part scratch, 2-stream overlap safe).
 * Keeps X_fp8 L2-resident (KEEP_X_L2=true -> evict_last) for immediate downstream hc_up reuse! */
template <uint32_t BM, uint32_t BK, uint32_t WM_WARPS, uint32_t STAGES, uint32_t MIN_BLOCKS, bool KEEP_X_L2>
__global__ void __launch_bounds__(WM_WARPS * 4u * 32u, MIN_BLOCKS)
k_fp8_hc_down_fused_single_gs(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K,
    float inv_hc,
    uint32_t n_m_tiles)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u, "BM must be 16 or 32");
    static_assert(BM / WM_WARPS == 16u, "Each M-warp handles 16 rows");
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");

    constexpr uint32_t BN       = 256u;
    constexpr uint32_t kThreads = WM_WARPS * 4u * 32u;
    constexpr uint32_t kC16     = BK >> 4;
    constexpr uint32_t kTxBytes = (BM + BN) * BK;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;
    const uint32_t wn   = warp & 3u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[STAGES][BM][kC16];
                alignas(128) uint4 s_B[STAGES][BN][kC16];
            } p;
            struct {
                alignas(16) float s_wmax[BM][4];
                alignas(16) float s_asc[BM];
                alignas(16) float s_inv_sc[BM];
                alignas(16) uint8_t s_q[BM][256];
            } e;
        } u;
        alignas(16) float s_bsc[BN];
        uint64_t mb[STAGES];
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "HC single gs epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;
    const uint64_t h_a  = KEEP_X_L2 ? h_el : h_ef;

    for (uint32_t i = tid; i < 256u; i += kThreads) {
        sm.s_bsc[i] = __ldg(w_scale + i);
    }
    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * 16u + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;
    const uint32_t n_kt       = K / BK;
    const uint32_t preload    = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
    const uint32_t r0         = wm * 16u + gid;
    const uint32_t r1         = r0 + 8u;

    uint32_t phase_mask = 0u;
    for (uint32_t tile = blockIdx.x; tile < n_m_tiles; tile += gridDim.x) {
        const uint32_t bm0 = tile * BM;
        if (bm0 >= M) {
            for (uint32_t r = 0u; r < BM; ++r) {
                const uint32_t gm = bm0 + r;
                if (gm < Tp) {
                    for (uint32_t c = tid; c < 256u; c += kThreads) {
                        dst_fp8[static_cast<size_t>(gm) * 256u + c] = 0u;
                    }
                    if (tid == 0u) dst_scale[gm] = 1.0f;
                }
            }
            if (tile + gridDim.x < n_m_tiles) __syncthreads();
            continue;
        }

        auto issue_stage = [&](uint32_t st, uint32_t kt) {
            if (tid == 0u) {
                fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
                const int32_t kc = static_cast<int32_t>(kt * BK);
                fp8_tma_load_2d_hint(&sm.u.p.s_A[st][0][0],   &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_a);
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][0][0],   &tmapB, &sm.mb[st], kc, 0,   h_el);
                fp8_tma_load_2d_hint(&sm.u.p.s_B[st][128][0], &tmapB, &sm.mb[st], kc, 128, h_el);
            }
        };

        #pragma unroll
        for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
            if (s < preload) issue_stage(s, s);
        }

        float d0[1][8], d1[1][8], d2[1][8], d3[1][8];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            d0[0][in] = 0.0f; d1[0][in] = 0.0f; d2[0][in] = 0.0f; d3[0][in] = 0.0f;
        }

        uint32_t st_cur = 0u;
        uint32_t st_iss = (STAGES - 1u);
        for (uint32_t iter = 0u; iter < n_kt; ++iter) {
            if (iter + (STAGES - 1u) < n_kt) {
                issue_stage(st_iss, iter + (STAGES - 1u));
            }
            fp8_mbar_wait(&sm.mb[st_cur], (phase_mask >> st_cur) & 1u);
            phase_mask ^= (1u << st_cur);

            warp_qmma_stage<BM, BN, BK, 1u>(
                d0, d1, d2, d3,
                sm.u.p.s_A[st_cur], sm.u.p.s_B[st_cur],
                a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);

            __syncthreads();
            st_iss = st_cur;
            ++st_cur;
            if (st_cur == STAGES) st_cur = 0u;
        }

        if (tid < BM) {
            const uint32_t gm = bm0 + tid;
            sm.u.e.s_asc[tid] = (gm < M) ? (__ldg(x_scale + gm) * inv_hc) : 0.0f;
        }
        __syncthreads();

        const float sa0 = sm.u.e.s_asc[r0];
        const float sa1 = sm.u.e.s_asc[r1];

        float v0[8], v1[8], v2[8], v3[8];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const float sb0 = sm.s_bsc[c0];
            const float sb1 = sm.s_bsc[c0 + 1u];
            v0[in] = fp8_fast_silu_f32(d0[0][in] * (sa0 * sb0));
            v1[in] = fp8_fast_silu_f32(d1[0][in] * (sa0 * sb1));
            v2[in] = fp8_fast_silu_f32(d2[0][in] * (sa1 * sb0));
            v3[in] = fp8_fast_silu_f32(d3[0][in] * (sa1 * sb1));
            mx0 = fmaxf(mx0, fmaxf(fabsf(v0[in]), fabsf(v1[in])));
            mx1 = fmaxf(mx1, fmaxf(fabsf(v2[in]), fabsf(v3[in])));
        }

        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

        if (tid4 == 0u) {
            sm.u.e.s_wmax[r0][wn] = mx0;
            sm.u.e.s_wmax[r1][wn] = mx1;
        }
        __syncthreads();

        if (tid < BM) {
            const uint32_t gm = bm0 + tid;
            if (gm < M) {
                const float bmx = fmaxf(
                    fmaxf(sm.u.e.s_wmax[tid][0], sm.u.e.s_wmax[tid][1]),
                    fmaxf(sm.u.e.s_wmax[tid][2], sm.u.e.s_wmax[tid][3]));
                const float sc = bmx * (1.0f / 448.0f);
                const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
                dst_scale[gm] = eff_sc;
                sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
            } else if (gm < Tp) {
                dst_scale[gm] = 1.0f;
                sm.u.e.s_inv_sc[tid] = 0.0f;
            }
        }
        __syncthreads();

        const float inv0 = sm.u.e.s_inv_sc[r0];
        const float inv1 = sm.u.e.s_inv_sc[r1];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v0[in] * inv0)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v1[in] * inv0)) << 8);
            const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v2[in] * inv1)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(v3[in] * inv1)) << 8);
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
        }
        __syncthreads();

        constexpr uint32_t kTotU4 = BM * 16u;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t r_loc = idx >> 4;
            const uint32_t c16   = idx & 15u;
            const uint32_t gm    = bm0 + r_loc;
            if (gm < Tp) {
                const uint4 v = (gm < M)
                    ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 256u + c16 * 16u) = v;
            }
        }
        if (tile + gridDim.x < n_m_tiles) __syncthreads();
    }
#else
    (void)tmapA; (void)tmapB; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)w_scale; (void)M; (void)Tp; (void)K; (void)inv_hc; (void)n_m_tiles;
#endif
}

/* ============================================================================
 * 5B. Sprint 38B Single-Kernel TMA BM=64 BN=256 Split-K Fused HC Down
 *     Minimal W_down L2 reads (M/64x), lock-free bit-exact in-CTA split-K reduce
 *     + SiLU(x/4) + per-token E4M3 quantize + L2 discard of d_part!
 *     Eliminates hc_down_red_gs_kernel (-4,864 launches / -41.5 ms @ 32K!).
 * ============================================================================ */

template <uint32_t BK, uint32_t STAGES, uint32_t MIN_BLOCKS, bool KEEP_X_L2>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
k_fp8_hc_down_tma_splitk_fused_gs(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapB,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    float* __restrict__ d_part,
    uint32_t* __restrict__ d_done,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K,
    float inv_hc,
    uint32_t split_k,
    uint32_t n_m_tiles)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");
    constexpr uint32_t BM       = 64u;
    constexpr uint32_t BN       = 256u;
    constexpr uint32_t kC16     = BK >> 4;
    constexpr uint32_t kTxBytes = (BM + BN) * BK;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2;  /* 0..1 -> 32 M-rows/warp (kMT = 2) */
    const uint32_t wn   = warp & 3u;  /* 0..3 -> 64 N-cols/warp (8 tiles) */
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        alignas(128) uint4 s_A[STAGES][BM][kC16];
        alignas(128) uint4 s_B[STAGES][BN][kC16];
        alignas(16)  float s_bsc[BN];
        uint64_t           mb[STAGES];
        uint32_t           is_last;
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;
    const uint64_t h_a  = KEEP_X_L2 ? h_el : h_ef;

    sm.s_bsc[tid] = __ldg(w_scale + tid);
    if (tid == 0u) {
        #pragma unroll
        for (uint32_t s = 0u; s < STAGES; ++s) {
            fp8_mbar_init(&sm.mb[s], 1u);
        }
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row_base = wm * 32u + ldm_a_roff;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    const uint32_t total_kt   = K / BK;
    const uint32_t kt_per_sk  = (total_kt + split_k - 1u) / split_k;
    const uint32_t total_tiles = n_m_tiles * split_k;
    const bool     disc_part  = (((reinterpret_cast<uintptr_t>(d_part) & 127u) == 0u) && (split_k <= 16u));

    uint32_t phase_mask = 0u;
    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const uint32_t m_tile = tile_id / split_k;
        const uint32_t sk     = tile_id - m_tile * split_k;
        const uint32_t bm0    = m_tile * BM;
        const uint32_t kt0    = sk * kt_per_sk;
        const uint32_t kt1    = (kt0 + kt_per_sk < total_kt) ? (kt0 + kt_per_sk) : total_kt;
        const uint32_t n_kt   = (kt1 > kt0) ? (kt1 - kt0) : 0u;

        float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
            }
        }

        if (bm0 < M && n_kt > 0u) {
            auto issue_stage = [&](uint32_t st, uint32_t kt) {
                if (tid == 0u) {
                    fp8_mbar_expect_tx(&sm.mb[st], kTxBytes);
                    const int32_t kc = static_cast<int32_t>(kt * BK);
                    fp8_tma_load_2d_hint(&sm.s_A[st][0][0],   &tmapA, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_a);
                    fp8_tma_load_2d_hint(&sm.s_B[st][0][0],   &tmapB, &sm.mb[st], kc, 0,   h_el);
                    fp8_tma_load_2d_hint(&sm.s_B[st][128][0], &tmapB, &sm.mb[st], kc, 128, h_el);
                }
            };

            const uint32_t preload = (n_kt < (STAGES - 1u)) ? n_kt : (STAGES - 1u);
            #pragma unroll
            for (uint32_t s = 0u; s < STAGES - 1u; ++s) {
                if (s < preload) issue_stage(s, kt0 + s);
            }

            uint32_t st_cur = 0u;
            uint32_t st_iss = (STAGES - 1u);
            for (uint32_t iter = 0u; iter < n_kt; ++iter) {
                if (iter + (STAGES - 1u) < n_kt) {
                    issue_stage(st_iss, kt0 + iter + (STAGES - 1u));
                }
                fp8_mbar_wait(&sm.mb[st_cur], (phase_mask >> st_cur) & 1u);
                phase_mask ^= (1u << st_cur);

                warp_qmma_stage<BM, BN, BK, 2u>(
                    d0, d1, d2, d3,
                    sm.s_A[st_cur], sm.s_B[st_cur],
                    a_row_base, ldm_a_c16, b_row_base, ldm_b_c16);

                __syncthreads();
                st_iss = st_cur;
                ++st_cur;
                if (st_cur == STAGES) st_cur = 0u;
            }
        }

        if (bm0 < M) {
            const uint64_t plane_stride = static_cast<uint64_t>(M) * 256ull;
            float* dst_sk = d_part + static_cast<uint64_t>(sk) * plane_stride;
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = bm0 + wm * 32u + im * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t nc = wn * 64u + in * 8u + tid4 * 2u;
                    if (r0 < M) {
                        *reinterpret_cast<float2*>(dst_sk + static_cast<uint64_t>(r0) * 256ull + nc) =
                            make_float2(d0[im][in], d1[im][in]);
                    }
                    if (r1 < M) {
                        *reinterpret_cast<float2*>(dst_sk + static_cast<uint64_t>(r1) * 256ull + nc) =
                            make_float2(d2[im][in], d3[im][in]);
                    }
                }
            }
        }
        __syncthreads();

        __threadfence();
        if (tid == 0u) {
            const uint32_t prev = atomicAdd(&d_done[m_tile], 1u);
            const uint32_t last = (prev + 1u == split_k) ? 1u : 0u;
            sm.is_last = last;
            if (last) d_done[m_tile] = 0u;
        }
        __syncthreads();

        if (sm.is_last != 0u) {
            /* Lock-free deterministic warp-per-row reduction (8 warps x 8 rows = 64 rows, ZERO CTA barriers!). */
            const uint64_t plane_stride = static_cast<uint64_t>(M) * 256ull;
            const uint32_t c0 = lane * 8u;
            const float4 ws0 = *reinterpret_cast<const float4*>(&sm.s_bsc[c0 + 0u]);
            const float4 ws1 = *reinterpret_cast<const float4*>(&sm.s_bsc[c0 + 4u]);
            for (uint32_t r_loc = warp; r_loc < BM; r_loc += 8u) {
                const uint32_t gm = bm0 + r_loc;
                if (gm < M) {
                    const float xs = __ldg(x_scale + gm) * inv_hc;
                    float4 a0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    float4 a1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    const uint64_t row_off = static_cast<uint64_t>(gm) * 256ull + c0;
                    for (uint32_t s = 0u; s < split_k; ++s) {
                        const float* p = d_part + static_cast<uint64_t>(s) * plane_stride + row_off;
                        const float4 q0 = fp8_ld_cg_f4(p + 0u);
                        const float4 q1 = fp8_ld_cg_f4(p + 4u);
                        a0.x += q0.x; a0.y += q0.y; a0.z += q0.z; a0.w += q0.w;
                        a1.x += q1.x; a1.y += q1.y; a1.z += q1.z; a1.w += q1.w;
                    }
                    a0.x = fp8_fast_silu_f32(a0.x * ws0.x * xs);
                    a0.y = fp8_fast_silu_f32(a0.y * ws0.y * xs);
                    a0.z = fp8_fast_silu_f32(a0.z * ws0.z * xs);
                    a0.w = fp8_fast_silu_f32(a0.w * ws0.w * xs);
                    a1.x = fp8_fast_silu_f32(a1.x * ws1.x * xs);
                    a1.y = fp8_fast_silu_f32(a1.y * ws1.y * xs);
                    a1.z = fp8_fast_silu_f32(a1.z * ws1.z * xs);
                    a1.w = fp8_fast_silu_f32(a1.w * ws1.w * xs);

                    float mx = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a0.z), fabsf(a0.w)));
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(a1.x), fabsf(a1.y)), fmaxf(fabsf(a1.z), fabsf(a1.w))));
                    #pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
                    }
                    const float sc     = mx * (1.0f / 448.0f);
                    const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
                    if (lane == 0u) dst_scale[gm] = eff_sc;
                    const float inv_s = fp8_fast_rcp_f32(eff_sc);

                    const uint2 q2 = make_uint2(
                        dev_float4_to_e4m3x4_rn(make_float4(a0.x * inv_s, a0.y * inv_s, a0.z * inv_s, a0.w * inv_s)),
                        dev_float4_to_e4m3x4_rn(make_float4(a1.x * inv_s, a1.y * inv_s, a1.z * inv_s, a1.w * inv_s)));
                    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<uint64_t>(gm) * 256ull + c0) = q2;
                } else if (gm < Tp) {
                    *reinterpret_cast<uint2*>(dst_fp8 + static_cast<uint64_t>(gm) * 256ull + c0) = make_uint2(0u, 0u);
                    if (lane == 0u) dst_scale[gm] = 1.0f;
                }
            }
            /* Parallel CTA-wide L2 discard of dead d_part (all 256 threads in lockstep, ZERO division / CALL.REL==0!). */
            if (disc_part && bm0 < M) {
                __syncthreads();
                const uint32_t t_cnt = (M - bm0 < BM) ? (M - bm0) : BM;
                const uint32_t row_lines = t_cnt * 8u; /* 8 cachelines (1024 B) per row */
                for (uint32_t s_i = 0u; s_i < split_k; ++s_i) {
                    const uint8_t* p_base = reinterpret_cast<const uint8_t*>(
                        d_part + static_cast<uint64_t>(s_i) * plane_stride + static_cast<uint64_t>(bm0) * 256ull);
                    for (uint32_t idx = tid; idx < row_lines; idx += 256u) {
                        l2_discard_128b(p_base + static_cast<uint64_t>(idx) * 128ull);
                    }
                }
            }
        }
        if (tile_id + gridDim.x < total_tiles) __syncthreads();
    }
#else
    (void)tmapA; (void)tmapB; (void)dst_fp8; (void)dst_scale; (void)d_part; (void)d_done;
    (void)x_scale; (void)w_scale; (void)M; (void)Tp; (void)K; (void)inv_hc; (void)split_k; (void)n_m_tiles;
#endif
}

/* ============================================================================
 * 5C. Sprint 38B Single-Kernel TMA BM=64 BN=128 Fused HC-Up + Post-Quant/ShGate
 *     Full 128-tile occupancy (minimal W_up L2 reads M/64x), hardware 2D TMA for
 *     lo_fp8, W_up, and xn_fp8 (SWIZZLE_128B), only 8 barriers/tile at BK=128,
 *     in-register amax & sh_gate dot + lock-free deterministic last-EB quantize!
 *     Eliminates hc_post_pdl_gs_kernel (-4,864 launches / -39.1 ms @ 32K!).
 * ============================================================================ */

template <uint32_t BK, uint32_t MIN_BLOCKS, bool WANT_FP8, bool WANT_SH, bool EVICT_BF16, bool ST_EF>
__global__ void __launch_bounds__(256, MIN_BLOCKS)
k_fp8_hc_up_tma_post_fused_gs(
    const __grid_constant__ CUtensorMap tmapLo,
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXn,
    __nv_bfloat16* __restrict__ up_bf16,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_fp8_sc,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    const float* __restrict__ lo_sc,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    float* __restrict__ d_meta_mx,
    float* __restrict__ d_meta_sh,
    uint32_t* __restrict__ d_done,
    uint32_t T,
    uint32_t Tp,
    uint32_t n_t_tiles,
    bool discard_xn_l2,
    bool discard_tmp_bf16)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BK == 64u || BK == 128u, "BK must be 64 or 128");
    constexpr uint32_t BM         = 64u;
    constexpr uint32_t BN         = 128u;
    constexpr uint32_t kC16       = BK >> 4;
    constexpr uint32_t kNLoChunks = 256u / BK; /* 4 (BK=64) or 2 (BK=128) */
    constexpr uint32_t kLoBytes   = BM * 256u; /* 16,384 B */
    constexpr uint32_t kWBytes    = BN * BK;   /* 8,192 B or 16,384 B */
    constexpr uint32_t kXnBytes   = BM * 128u; /* 8,192 B */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 2; /* 0..1 -> 32 M-rows/warp */
    const uint32_t wn   = warp & 3u; /* 0..3 -> 32 N-cols/warp (4 tiles) */
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t t_warp = wm * 32u;
    const uint32_t e_warp = wn * 32u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4   s_lo[kNLoChunks][BM][kC16]; /* 16,384 B */
                alignas(128) uint4   s_w[2][BN][kC16];           /* 16,384 B (BK=64) or 32,768 B (BK=128) */
                alignas(128) uint8_t s_xn[BM][128];              /*  8,192 B (SWIZZLE_128B) */
            } p;
            struct {
                alignas(16) uint32_t ep_b2[BM][68];              /* 17,408 B */
                alignas(16) float    s_rmx[BM][4];               /*  1,024 B */
                alignas(16) float    s_rsh[BM][4];               /*  1,024 B */
                alignas(16) float    s_inv_sc[BM];               /*    256 B */
            } e;
        } u;
        uint64_t mb_w[2];
        uint64_t mb_xn;
        uint32_t is_last;
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "HC up TMA epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = fp8_l2_evict_last_policy();

    if (tid == 0u) {
        fp8_mbar_init(&sm.mb_w[0], 1u);
        fp8_mbar_init(&sm.mb_w[1], 1u);
        fp8_mbar_init(&sm.mb_xn,   1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t a_row0 = t_warp + ldm_a_roff;
    const uint32_t a_row1 = a_row0 + 16u;
    const uint32_t b_row0 = e_warp + ldm_b_roff;
    const uint32_t b_row1 = b_row0 + 16u;

    const uint32_t tr0_0 = t_warp + gid, tr1_0 = tr0_0 + 8u;
    const uint32_t tr0_1 = tr0_0 + 16u,  tr1_1 = tr0_1 + 8u;

    auto cvt2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
        return static_cast<uint32_t>(r.x) | (static_cast<uint32_t>(r.y) << 16);
    };

    const uint32_t total_tiles = n_t_tiles * 16u;
    uint32_t ph_w0 = 0u, ph_w1 = 0u, ph_xn = 0u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const uint32_t t_tile  = tile_id >> 4;
        const uint32_t eb      = tile_id & 15u;
        const uint32_t t_block = t_tile * BM;
        const uint32_t e_block = eb * BN;

        if (t_block >= T) {
            if constexpr (WANT_FP8) {
                if (eb == 0u) {
                    const uint32_t r_sub = tid >> 7;
                    const uint32_t c_sub = tid & 127u;
                    for (uint32_t r0 = 0u; r0 < BM; r0 += 2u) {
                        const uint32_t tg = t_block + r0 + r_sub;
                        if (tg < Tp) {
                            reinterpret_cast<uint4*>(dst_fp8 + static_cast<uint64_t>(tg) * 2048ull)[c_sub] =
                                make_uint4(0u, 0u, 0u, 0u);
                            if (c_sub == 0u) dst_fp8_sc[tg] = 1.0f;
                        }
                    }
                }
            }
            if (tile_id + gridDim.x < total_tiles) __syncthreads();
            continue;
        }

        const uint32_t t_cnt = (T - t_block < BM) ? (T - t_block) : BM;

        /* Preload all chunks of lo_fp8[t_block..+63][0..255] + W_up(s=0, step=0) onto mb_w[0]! */
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb_w[0], kLoBytes + kWBytes);
            #pragma unroll
            for (uint32_t c = 0u; c < kNLoChunks; ++c) {
                fp8_tma_load_2d_hint(&sm.u.p.s_lo[c][0][0], &tmapLo, &sm.mb_w[0],
                                     static_cast<int32_t>(c * BK), static_cast<int32_t>(t_block), el_pol);
            }
            fp8_tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_w[0],
                                 0, static_cast<int32_t>(e_block), el_pol);
        }

        const float ls0_0 = (tr0_0 < t_cnt) ? __ldg(lo_sc + t_block + tr0_0) : 0.0f;
        const float ls1_0 = (tr1_0 < t_cnt) ? __ldg(lo_sc + t_block + tr1_0) : 0.0f;
        const float ls0_1 = (tr0_1 < t_cnt) ? __ldg(lo_sc + t_block + tr0_1) : 0.0f;
        const float ls1_1 = (tr1_1 < t_cnt) ? __ldg(lo_sc + t_block + tr1_1) : 0.0f;

        float mix0[2][4], mix1[2][4], mix2[2][4], mix3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) mix0[m][n] = mix1[m][n] = mix2[m][n] = mix3[m][n] = 0.0f;
        }

        #pragma unroll 1
        for (uint32_t s = 0u; s < 4u; ++s) {
            float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) d0[m][n] = d1[m][n] = d2[m][n] = d3[m][n] = 0.0f;
            }

            #pragma unroll
            for (uint32_t step = 0u; step < kNLoChunks; ++step) {
                const uint32_t st   = step & 1u;
                const uint32_t next = st ^ 1u;

                /* Overlap next W_up stage (and xn for stream s on the final step!) behind QMMA. */
                if (tid == 0u) {
                    if (step + 1u < kNLoChunks) {
                        fp8_mbar_expect_tx(&sm.mb_w[next], kWBytes);
                        fp8_tma_load_2d_hint(&sm.u.p.s_w[next][0][0], &tmapW, &sm.mb_w[next],
                                             static_cast<int32_t>((step + 1u) * BK),
                                             static_cast<int32_t>(s * 2048u + e_block), el_pol);
                    } else if (s + 1u < 4u) {
                        fp8_mbar_expect_tx(&sm.mb_w[0], kWBytes);
                        fp8_tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_w[0],
                                             0, static_cast<int32_t>((s + 1u) * 2048u + e_block), el_pol);
                    }
                    if (step + 1u == kNLoChunks) {
                        fp8_mbar_expect_tx(&sm.mb_xn, kXnBytes);
                        fp8_tma_load_2d_hint(&sm.u.p.s_xn[0][0], &tmapXn, &sm.mb_xn,
                                             static_cast<int32_t>(s * 2048u + e_block),
                                             static_cast<int32_t>(t_block), ef_pol);
                    }
                }

                if (st == 0u) { fp8_mbar_wait(&sm.mb_w[0], ph_w0); ph_w0 ^= 1u; }
                else          { fp8_mbar_wait(&sm.mb_w[1], ph_w1); ph_w1 ^= 1u; }

                /* Software-pipelined QMMA over BK (overlaps ks+1 ldmatrix behind ks MMAs -> ZERO stalls!) */
                constexpr uint32_t kPairs = BK >> 6; /* 1 (BK=64) or 2 (BK=128) */
                #pragma unroll
                for (uint32_t kp = 0u; kp < kPairs; ++kp) {
                    const uint32_t k0 = kp * 4u;
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    uint32_t b0_a, b1_a, b0_b, b1_b, b2_a, b3_a, b2_b, b3_b;
                    fp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sm.u.p.s_lo[step][a_row0][swiz_u4<BK>(a_row0, k0 + ldm_a_c16)]);
                    fp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sm.u.p.s_lo[step][a_row1][swiz_u4<BK>(a_row1, k0 + ldm_a_c16)]);
                    fp8_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &sm.u.p.s_w[st][b_row0][swiz_u4<BK>(b_row0, k0 + ldm_b_c16)]);
                    fp8_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, &sm.u.p.s_w[st][b_row1][swiz_u4<BK>(b_row1, k0 + ldm_b_c16)]);
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    fp8_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &sm.u.p.s_w[st][b_row0][swiz_u4<BK>(b_row0, k0 + 2u + ldm_b_c16)]);
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    fp8_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sm.u.p.s_lo[step][a_row0][swiz_u4<BK>(a_row0, k0 + 2u + ldm_a_c16)]);
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                    fp8_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sm.u.p.s_lo[step][a_row1][swiz_u4<BK>(a_row1, k0 + 2u + ldm_a_c16)]);
                    fp8_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, &sm.u.p.s_w[st][b_row1][swiz_u4<BK>(b_row1, k0 + 2u + ldm_b_c16)]);
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                }

                if (step + 1u < kNLoChunks) {
                    __syncthreads();
                }
            }

            fp8_mbar_wait(&sm.mb_xn, ph_xn);
            ph_xn ^= 1u;

            const uint32_t xsw0_0 = (tr0_0 & 7u) << 4, xsw1_0 = (tr1_0 & 7u) << 4;
            const uint32_t xsw0_1 = (tr0_1 & 7u) << 4, xsw1_1 = (tr1_1 & 7u) << 4;
            const float* ws_s = up_w_scales + static_cast<uint64_t>(s) * 2048ull + e_block;
            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                const float2 ws   = __ldg(reinterpret_cast<const float2*>(ws_s + ec));
                const float2 xf00 = fp8x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sm.u.p.s_xn[tr0_0][ec ^ xsw0_0]));
                const float2 xf10 = fp8x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sm.u.p.s_xn[tr1_0][ec ^ xsw1_0]));
                const float2 xf01 = fp8x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sm.u.p.s_xn[tr0_1][ec ^ xsw0_1]));
                const float2 xf11 = fp8x2_to_f32x2(*reinterpret_cast<const uint16_t*>(&sm.u.p.s_xn[tr1_1][ec ^ xsw1_1]));
                mix0[0][n] = fmaf(fp8_fast_sigmoid_tanh(d0[0][n] * (ws.x * ls0_0)), xf00.x, mix0[0][n]);
                mix1[0][n] = fmaf(fp8_fast_sigmoid_tanh(d1[0][n] * (ws.y * ls0_0)), xf00.y, mix1[0][n]);
                mix2[0][n] = fmaf(fp8_fast_sigmoid_tanh(d2[0][n] * (ws.x * ls1_0)), xf10.x, mix2[0][n]);
                mix3[0][n] = fmaf(fp8_fast_sigmoid_tanh(d3[0][n] * (ws.y * ls1_0)), xf10.y, mix3[0][n]);
                mix0[1][n] = fmaf(fp8_fast_sigmoid_tanh(d0[1][n] * (ws.x * ls0_1)), xf01.x, mix0[1][n]);
                mix1[1][n] = fmaf(fp8_fast_sigmoid_tanh(d1[1][n] * (ws.y * ls0_1)), xf01.y, mix1[1][n]);
                mix2[1][n] = fmaf(fp8_fast_sigmoid_tanh(d2[1][n] * (ws.x * ls1_1)), xf11.x, mix2[1][n]);
                mix3[1][n] = fmaf(fp8_fast_sigmoid_tanh(d3[1][n] * (ws.y * ls1_1)), xf11.y, mix3[1][n]);
            }
            if (discard_xn_l2 && tid < t_cnt) {
                l2_discard_128b(xn_fp8 + (static_cast<uint64_t>(t_block + tid) * 4ull + s) * 2048ull + e_block);
            }
            __syncthreads();
        }

        const float osc0_0 = (tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
        const float osc1_0 = (tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
        const float osc0_1 = (tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
        const float osc1_1 = (tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;

        float rmx00 = 0.0f, rmx10 = 0.0f, rmx01 = 0.0f, rmx11 = 0.0f;
        float rsh00 = 0.0f, rsh10 = 0.0f, rsh01 = 0.0f, rsh11 = 0.0f;

        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t ec  = e_warp + n * 8u + tid4 * 2u;
            const uint32_t ec2 = ec >> 1;
            const uint32_t p00 = cvt2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
            const uint32_t p10 = cvt2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
            const uint32_t p01 = cvt2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
            const uint32_t p11 = cvt2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
            if (tr0_0 < t_cnt) sm.u.e.ep_b2[tr0_0][ec2] = p00;
            if (tr1_0 < t_cnt) sm.u.e.ep_b2[tr1_0][ec2] = p10;
            if (tr0_1 < t_cnt) sm.u.e.ep_b2[tr0_1][ec2] = p01;
            if (tr1_1 < t_cnt) sm.u.e.ep_b2[tr1_1][ec2] = p11;

            if constexpr (WANT_FP8 || WANT_SH) {
                const float a00 = bf16x2_lo_f32(p00), b00 = bf16x2_hi_f32(p00);
                const float a10 = bf16x2_lo_f32(p10), b10 = bf16x2_hi_f32(p10);
                const float a01 = bf16x2_lo_f32(p01), b01 = bf16x2_hi_f32(p01);
                const float a11 = bf16x2_lo_f32(p11), b11 = bf16x2_hi_f32(p11);
                if constexpr (WANT_FP8) {
                    rmx00 = fmaxf(rmx00, fmaxf(fabsf(a00), fabsf(b00)));
                    rmx10 = fmaxf(rmx10, fmaxf(fabsf(a10), fabsf(b10)));
                    rmx01 = fmaxf(rmx01, fmaxf(fabsf(a01), fabsf(b01)));
                    rmx11 = fmaxf(rmx11, fmaxf(fabsf(a11), fabsf(b11)));
                }
                if constexpr (WANT_SH) {
                    const uint32_t gw = __ldg(reinterpret_cast<const uint32_t*>(sh_gate_w + e_block + ec));
                    const float g0 = bf16x2_lo_f32(gw), g1 = bf16x2_hi_f32(gw);
                    rsh00 = fmaf(g0, a00, fmaf(g1, b00, rsh00));
                    rsh10 = fmaf(g0, a10, fmaf(g1, b10, rsh10));
                    rsh01 = fmaf(g0, a01, fmaf(g1, b01, rsh01));
                    rsh11 = fmaf(g0, a11, fmaf(g1, b11, rsh11));
                }
            }
        }
        if constexpr (WANT_FP8) {
            rmx00 = fmaxf(rmx00, __shfl_xor_sync(0xffffffffu, rmx00, 1));
            rmx00 = fmaxf(rmx00, __shfl_xor_sync(0xffffffffu, rmx00, 2));
            rmx10 = fmaxf(rmx10, __shfl_xor_sync(0xffffffffu, rmx10, 1));
            rmx10 = fmaxf(rmx10, __shfl_xor_sync(0xffffffffu, rmx10, 2));
            rmx01 = fmaxf(rmx01, __shfl_xor_sync(0xffffffffu, rmx01, 1));
            rmx01 = fmaxf(rmx01, __shfl_xor_sync(0xffffffffu, rmx01, 2));
            rmx11 = fmaxf(rmx11, __shfl_xor_sync(0xffffffffu, rmx11, 1));
            rmx11 = fmaxf(rmx11, __shfl_xor_sync(0xffffffffu, rmx11, 2));
            if (tid4 == 0u) {
                sm.u.e.s_rmx[tr0_0][wn] = rmx00; sm.u.e.s_rmx[tr1_0][wn] = rmx10;
                sm.u.e.s_rmx[tr0_1][wn] = rmx01; sm.u.e.s_rmx[tr1_1][wn] = rmx11;
            }
        }
        if constexpr (WANT_SH) {
            rsh00 += __shfl_xor_sync(0xffffffffu, rsh00, 1); rsh00 += __shfl_xor_sync(0xffffffffu, rsh00, 2);
            rsh10 += __shfl_xor_sync(0xffffffffu, rsh10, 1); rsh10 += __shfl_xor_sync(0xffffffffu, rsh10, 2);
            rsh01 += __shfl_xor_sync(0xffffffffu, rsh01, 1); rsh01 += __shfl_xor_sync(0xffffffffu, rsh01, 2);
            rsh11 += __shfl_xor_sync(0xffffffffu, rsh11, 1); rsh11 += __shfl_xor_sync(0xffffffffu, rsh11, 2);
            if (tid4 == 0u) {
                sm.u.e.s_rsh[tr0_0][wn] = rsh00; sm.u.e.s_rsh[tr1_0][wn] = rsh10;
                sm.u.e.s_rsh[tr0_1][wn] = rsh01; sm.u.e.s_rsh[tr1_1][wn] = rsh11;
            }
        }
        __syncthreads();

        /* Coalesced 256-bit STG of 64 x 128 BF16 slice. */
        const uint32_t c16 = (tid & 7u) * 16u, r_base = tid >> 3;
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r_loc = step * 32u + r_base;
            if (r_loc < t_cnt) {
                const uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.e.ep_b2[r_loc][(c16 >> 1) + 0u]);
                const uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.e.ep_b2[r_loc][(c16 >> 1) + 4u]);
                void* dst = up_bf16 + static_cast<uint64_t>(t_block + r_loc) * 2048ull + e_block + c16;
                if constexpr (ST_EF && !WANT_FP8) {
                    fp8_st_ef_256b_u8(dst, ef_pol, lo, hi);
                } else {
                    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
            }
        }

        if constexpr (WANT_FP8 || WANT_SH) {
            if (tid < t_cnt) {
                const uint32_t tg = t_block + tid;
                if constexpr (WANT_FP8) {
                    const float bmx = fmaxf(fmaxf(sm.u.e.s_rmx[tid][0], sm.u.e.s_rmx[tid][1]),
                                            fmaxf(sm.u.e.s_rmx[tid][2], sm.u.e.s_rmx[tid][3]));
                    d_meta_mx[static_cast<uint64_t>(tg) * 16ull + eb] = bmx;
                }
                if constexpr (WANT_SH) {
                    const float sh = sm.u.e.s_rsh[tid][0] + sm.u.e.s_rsh[tid][1] +
                                     sm.u.e.s_rsh[tid][2] + sm.u.e.s_rsh[tid][3];
                    d_meta_sh[static_cast<uint64_t>(tg) * 16ull + eb] = sh;
                }
            }
            __syncthreads();
            __threadfence();
            if (tid == 0u) {
                const uint32_t prev = atomicAdd(&d_done[t_tile], 1u);
                const uint32_t last = (prev + 1u == 16u) ? 1u : 0u;
                sm.is_last = last;
                if (last) d_done[t_tile] = 0u;
            }
            __syncthreads();

            if (sm.is_last != 0u) {
                if (tid < t_cnt) {
                    const uint32_t tg = t_block + tid;
                    if constexpr (WANT_SH) {
                        const float* sp = d_meta_sh + static_cast<uint64_t>(tg) * 16ull;
                        const float4 s0 = fp8_ld_cg_f4(sp + 0u);
                        const float4 s1 = fp8_ld_cg_f4(sp + 4u);
                        const float4 s2 = fp8_ld_cg_f4(sp + 8u);
                        const float4 s3 = fp8_ld_cg_f4(sp + 12u);
                        dst_sh_gate_logit[tg] = (s0.x + s0.y + s0.z + s0.w) + (s1.x + s1.y + s1.z + s1.w) +
                                                (s2.x + s2.y + s2.z + s2.w) + (s3.x + s3.y + s3.z + s3.w);
                    }
                    if constexpr (WANT_FP8) {
                        const float* mp = d_meta_mx + static_cast<uint64_t>(tg) * 16ull;
                        const float4 m0 = fp8_ld_cg_f4(mp + 0u);
                        const float4 m1 = fp8_ld_cg_f4(mp + 4u);
                        const float4 m2 = fp8_ld_cg_f4(mp + 8u);
                        const float4 m3 = fp8_ld_cg_f4(mp + 12u);
                        float bmx = fmaxf(fmaxf(m0.x, m0.y), fmaxf(m0.z, m0.w));
                        bmx = fmaxf(bmx, fmaxf(fmaxf(m1.x, m1.y), fmaxf(m1.z, m1.w)));
                        bmx = fmaxf(bmx, fmaxf(fmaxf(m2.x, m2.y), fmaxf(m2.z, m2.w)));
                        bmx = fmaxf(bmx, fmaxf(fmaxf(m3.x, m3.y), fmaxf(m3.z, m3.w)));
                        const float sc = bmx * (1.0f / 448.0f);
                        const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
                        dst_fp8_sc[tg] = eff_sc;
                        sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
                    }
                }
                if constexpr (WANT_FP8) {
                    __syncthreads();
                    const uint32_t r_sub = tid >> 7;
                    const uint32_t c_sub = tid & 127u;
                    for (uint32_t r0 = 0u; r0 < BM; r0 += 2u) {
                        const uint32_t rl = r0 + r_sub;
                        const uint32_t tg = t_block + rl;
                        if (rl < t_cnt) {
                            uint4 u0, u1;
                            fp8_ld_cg_256b_u8(up_bf16 + static_cast<uint64_t>(tg) * 2048ull + static_cast<uint64_t>(c_sub) * 16ull, u0, u1);
                            const float inv_s = sm.u.e.s_inv_sc[rl];
                            const uint4 q4 = make_uint4(
                                dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u0.x) * inv_s, bf16x2_hi_f32(u0.x) * inv_s,
                                                                    bf16x2_lo_f32(u0.y) * inv_s, bf16x2_hi_f32(u0.y) * inv_s)),
                                dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u0.z) * inv_s, bf16x2_hi_f32(u0.z) * inv_s,
                                                                    bf16x2_lo_f32(u0.w) * inv_s, bf16x2_hi_f32(u0.w) * inv_s)),
                                dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u1.x) * inv_s, bf16x2_hi_f32(u1.x) * inv_s,
                                                                    bf16x2_lo_f32(u1.y) * inv_s, bf16x2_hi_f32(u1.y) * inv_s)),
                                dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u1.z) * inv_s, bf16x2_hi_f32(u1.z) * inv_s,
                                                                    bf16x2_lo_f32(u1.w) * inv_s, bf16x2_hi_f32(u1.w) * inv_s)));
                            fp8_st_ef_u4(reinterpret_cast<uint4*>(dst_fp8 + static_cast<uint64_t>(tg) * 2048ull) + c_sub, ef_pol, q4);
                        } else if (tg < Tp) {
                            reinterpret_cast<uint4*>(dst_fp8 + static_cast<uint64_t>(tg) * 2048ull)[c_sub] =
                                make_uint4(0u, 0u, 0u, 0u);
                            if (c_sub == 0u) dst_fp8_sc[tg] = 1.0f;
                        }
                    }
                    if (discard_tmp_bf16) {
                        __syncthreads();
                        /* Parallel CTA-wide discard: all 256 threads (8 rows/iter x 8 iters = 8x faster than 32-thr loop!) */
                        const uint32_t tot_lines = t_cnt * 32u;
                        for (uint32_t idx = tid; idx < tot_lines; idx += 256u) {
                            const uint32_t rl = idx >> 5;
                            const uint32_t ln = idx & 31u;
                            l2_discard_128b(reinterpret_cast<const uint8_t*>(up_bf16) +
                                            static_cast<uint64_t>(t_block + rl) * 4096ull +
                                            static_cast<uint64_t>(ln) * 128ull);
                        }
                    }
                }
            }
        }
        if (tile_id + gridDim.x < total_tiles) __syncthreads();
    }
    if constexpr (!WANT_FP8 && !WANT_SH) {
        sparkles::sm121::pdl_launch_dependents();
    }
    (void)EVICT_BF16;
#else
    (void)tmapLo; (void)tmapW; (void)tmapXn; (void)up_bf16; (void)dst_fp8; (void)dst_fp8_sc;
    (void)sh_gate_w; (void)dst_sh_gate_logit; (void)lo_sc; (void)up_w_scales; (void)xn_fp8;
    (void)xn_scales; (void)d_meta_mx; (void)d_meta_sh; (void)d_done; (void)T; (void)Tp;
    (void)n_t_tiles; (void)discard_xn_l2; (void)discard_tmp_bf16;
#endif
}

/* ============================================================================
 * 6. Single-Kernel Fused MoE Shared Gate + Up + SwiGLU + Per-Token FP8 Quantize
 *    (N == 512, 256 threads = 1x8 warps, each warp covers 64 cols of BOTH gate & up!)
 *    Reads X_fp8 [M, K] ONCE (1.00x), pins W_gate+W_up (2 MiB) in L2 (evict_last),
 *    eliminates d_sh_gate (4 MiB) + d_sh_up (4 MiB) + swiglu_scale_quant_fp8!
 * ============================================================================ */

template <uint32_t BM>
__global__ void __launch_bounds__(256, 1)
k_fp8_shared_gate_up_swiglu_quant(
    const __grid_constant__ CUtensorMap tmapA,
    const __grid_constant__ CUtensorMap tmapWg,
    const __grid_constant__ CUtensorMap tmapWu,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ x_scale,
    const float* __restrict__ wg_scale,
    const float* __restrict__ wu_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t K)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 16u || BM == 32u || BM == 48u, "BM must be 16, 32, or 48");
    constexpr uint32_t kMT      = BM / 16u; /* 1 or 2 */
    constexpr uint32_t BK       = 64u;
    constexpr uint32_t BN       = 512u;
    constexpr uint32_t kC16     = 4u;
    constexpr uint32_t kABytes  = BM * BK;      /* 1 KiB or 2 KiB */
    constexpr uint32_t kWBytes  = BN * BK;      /* 32 KiB */

    const uint32_t bm0  = blockIdx.x * BM;
    const uint32_t tid  = threadIdx.x;
    const uint32_t wn   = tid >> 5;   /* 0..7 -> 64 cols each = 512 cols total! */
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;  /* 0..7 */
    const uint32_t tid4 = lane & 3u;  /* 0..3 */

    if (bm0 >= M) {
        for (uint32_t r = 0u; r < BM; ++r) {
            const uint32_t gm = bm0 + r;
            if (gm < Tp) {
                for (uint32_t c = tid; c < 512u; c += 256u) {
                    dst_fp8[static_cast<size_t>(gm) * 512u + c] = 0u;
                }
                if (tid == 0u) dst_scale[gm] = 1.0f;
            }
        }
        return;
    }

    /* Pipeline SMEM:
     *   s_A[2][BM][4]    : 2 KiB (BM=16) or 4 KiB (BM=32)
     *   s_W[2][512][4]   : 64 KiB (ping-pong: slot 0 = W_gate, slot 1 = W_up!)
     * Total = 66 KiB or 68 KiB <= 99 KiB! */
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_A[2][BM][kC16];
                alignas(128) uint4 s_W[2][BN][kC16];
            } p;
            struct {
                alignas(16) float   s_wmax[BM][8];
                alignas(16) float   s_asc[BM];
                alignas(16) float   s_inv_sc[BM];
                alignas(16) float   s_gsc[BN];
                alignas(16) float   s_usc[BN];
                alignas(16) uint8_t s_q[BM][BN];
            } e;
        } u;
        uint64_t mb_g[2]; /* A + W_gate for stage (k & 1) */
        uint64_t mb_u[2]; /* W_up for stage (k & 1) */
    };
    static_assert(sizeof(Sm::u.e) <= sizeof(Sm::u.p), "SwiGLU epilogue exceeds SMEM");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t h_ef = (tid == 0u) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el = (tid == 0u) ? fp8_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        fp8_mbar_init(&sm.mb_g[0], 1u);
        fp8_mbar_init(&sm.mb_g[1], 1u);
        fp8_mbar_init(&sm.mb_u[0], 1u);
        fp8_mbar_init(&sm.mb_u[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    auto issue_a_and_wg = [&](uint32_t a_slot, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb_g[a_slot], kABytes + kWBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            fp8_tma_load_2d_hint(&sm.u.p.s_A[a_slot][0][0], &tmapA, &sm.mb_g[a_slot], kc, static_cast<int32_t>(bm0), h_ef);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                fp8_tma_load_2d_hint(&sm.u.p.s_W[0][q * 128][0], &tmapWg, &sm.mb_g[a_slot], kc, q * 128, h_el);
            }
        }
    };
    auto issue_wu = [&](uint32_t a_slot, uint32_t kt) {
        if (tid == 0u) {
            fp8_mbar_expect_tx(&sm.mb_u[a_slot], kWBytes);
            const int32_t kc = static_cast<int32_t>(kt * BK);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                fp8_tma_load_2d_hint(&sm.u.p.s_W[1][q * 128][0], &tmapWu, &sm.mb_u[a_slot], kc, q * 128, h_el);
            }
        }
    };

    const uint32_t n_kt = K / BK;
    if (n_kt > 0u) {
        issue_a_and_wg(0u, 0u);
    }

    float g0[kMT][8], g1[kMT][8], g2[kMT][8], g3[kMT][8];
    float u0[kMT][8], u1[kMT][8], u2[kMT][8], u3[kMT][8];
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            g0[im][in] = 0.0f; g1[im][in] = 0.0f; g2[im][in] = 0.0f; g3[im][in] = 0.0f;
            u0[im][in] = 0.0f; u1[im][in] = 0.0f; u2[im][in] = 0.0f; u3[im][in] = 0.0f;
        }
    }

    const uint32_t ldm_a_roff = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16  = lane >> 4;
    const uint32_t ldm_b_roff = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16  = (lane >> 3) & 1u;
    const uint32_t b_row_base = wn * 64u + ldm_b_roff;

    /* Ping-pong protocol (100% hazard-free):
     *   - Start of kt: s_W[0] has W_gate(kt) + s_A[st] has A(kt); s_W[1] is FREE (finished at end of kt-1)!
     *   - Issue W_up(kt) into s_W[1] right away!
     *   - Wait mb_g[st], compute gate += A(kt) @ W_gate(kt)^T using s_A[st] & s_W[0].
     *   - __syncthreads() -> now s_W[0] is FREE (and s_A[st^1] was already freed at end of kt-1)!
     *   - If kt+1 < n_kt: issue A(kt+1) -> s_A[st^1] AND W_gate(kt+1) -> s_W[0]!
     *   - Wait mb_u[st], compute up += A(kt) @ W_up(kt)^T using s_A[st] & s_W[1].
     *   - __syncthreads() -> now s_W[1] and s_A[st] are FREE! */
    uint32_t ph_g = 0u, ph_u = 0u;
    for (uint32_t kt = 0u; kt < n_kt; ++kt) {
        const uint32_t st = kt & 1u;
        const uint32_t st_next = st ^ 1u;

        issue_wu(st, kt);
        fp8_mbar_wait(&sm.mb_g[st], (ph_g >> st) & 1u);
        ph_g ^= (1u << st);

        warp_qmma_stage<BM, BN, BK, kMT>(
            g0, g1, g2, g3,
            sm.u.p.s_A[st], sm.u.p.s_W[0],
            ldm_a_roff, ldm_a_c16, b_row_base, ldm_b_c16);
        __syncthreads();

        if (kt + 1u < n_kt) {
            issue_a_and_wg(st_next, kt + 1u);
        }
        fp8_mbar_wait(&sm.mb_u[st], (ph_u >> st) & 1u);
        ph_u ^= (1u << st);

        warp_qmma_stage<BM, BN, BK, kMT>(
            u0, u1, u2, u3,
            sm.u.p.s_A[st], sm.u.p.s_W[1],
            ldm_a_roff, ldm_a_c16, b_row_base, ldm_b_c16);
        __syncthreads();
    }

    /* Fused Epilogue: SiLU(gate * wg_sc * x_sc) * (up * wu_sc * x_sc) -> per-token E4M3 quantize! */
    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        sm.u.e.s_asc[tid] = (gm < M) ? __ldg(x_scale + gm) : 0.0f;
    }
    for (uint32_t i = tid; i < 512u; i += 256u) {
        sm.u.e.s_gsc[i] = __ldg(wg_scale + i);
        sm.u.e.s_usc[i] = __ldg(wu_scale + i);
    }
    __syncthreads();

    /* Compute SwiGLU in registers (reuse g0..g3 to store final mid values -> ZERO extra regs!) */
    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t r0 = im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float sa0 = sm.u.e.s_asc[r0];
        const float sa1 = sm.u.e.s_asc[r1];
        float mx0 = 0.0f, mx1 = 0.0f;
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const float gs0 = sm.u.e.s_gsc[c0];
            const float gs1 = sm.u.e.s_gsc[c0 + 1u];
            const float us0 = sm.u.e.s_usc[c0];
            const float us1 = sm.u.e.s_usc[c0 + 1u];
            const float m0 = fp8_fast_silu_f32(g0[im][in] * (sa0 * gs0)) * (u0[im][in] * (sa0 * us0));
            const float m1 = fp8_fast_silu_f32(g1[im][in] * (sa0 * gs1)) * (u1[im][in] * (sa0 * us1));
            const float m2 = fp8_fast_silu_f32(g2[im][in] * (sa1 * gs0)) * (u2[im][in] * (sa1 * us0));
            const float m3 = fp8_fast_silu_f32(g3[im][in] * (sa1 * gs1)) * (u3[im][in] * (sa1 * us1));
            g0[im][in] = m0; g1[im][in] = m1; g2[im][in] = m2; g3[im][in] = m3;
            mx0 = fmaxf(mx0, fmaxf(fabsf(m0), fabsf(m1)));
            mx1 = fmaxf(mx1, fmaxf(fabsf(m2), fabsf(m3)));
        }
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
        mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
        mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));
        if (tid4 == 0u) {
            sm.u.e.s_wmax[r0][wn] = mx0;
            sm.u.e.s_wmax[r1][wn] = mx1;
        }
    }
    __syncthreads();

    if (tid < BM) {
        const uint32_t gm = bm0 + tid;
        if (gm < M) {
            float bmx = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                bmx = fmaxf(bmx, sm.u.e.s_wmax[tid][w]);
            }
            const float sc = bmx * (1.0f / 448.0f);
            const float eff_sc = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[gm] = eff_sc;
            sm.u.e.s_inv_sc[tid] = fp8_fast_rcp_f32(eff_sc);
        } else if (gm < Tp) {
            dst_scale[gm] = 1.0f;
            sm.u.e.s_inv_sc[tid] = 0.0f;
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t im = 0u; im < kMT; ++im) {
        const uint32_t r0 = im * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const float inv0 = sm.u.e.s_inv_sc[r0];
        const float inv1 = sm.u.e.s_inv_sc[r1];
        #pragma unroll
        for (uint32_t in = 0u; in < 8u; ++in) {
            const uint32_t c0 = wn * 64u + in * 8u + tid4 * 2u;
            const uint16_t p0 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g0[im][in] * inv0)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g1[im][in] * inv0)) << 8);
            const uint16_t p1 = static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g2[im][in] * inv1)) |
                               (static_cast<uint16_t>(fp8_f32_to_e4m3_rn(g3[im][in] * inv1)) << 8);
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r0][c0]) = p0;
            *reinterpret_cast<uint16_t*>(&sm.u.e.s_q[r1][c0]) = p1;
        }
    }
    __syncthreads();

    /* Coalesced 128-bit store of [BM, 512] quantized FP8 output. */
    constexpr uint32_t kTotU4 = BM * 32u;
    for (uint32_t idx = tid; idx < kTotU4; idx += 256u) {
        const uint32_t r_loc = idx >> 5;
        const uint32_t c16   = idx & 31u;
        const uint32_t gm    = bm0 + r_loc;
        if (gm < Tp) {
            const uint4 v = (gm < M)
                ? *reinterpret_cast<const uint4*>(&sm.u.e.s_q[r_loc][c16 * 16u])
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(dst_fp8 + static_cast<size_t>(gm) * 512u + c16 * 16u) = v;
        }
    }
#else
    (void)tmapA; (void)tmapWg; (void)tmapWu; (void)dst_fp8; (void)dst_scale;
    (void)x_scale; (void)wg_scale; (void)wu_scale; (void)M; (void)Tp; (void)K;
#endif
}

/* ============================================================================
 * 7. Split-K Reducers (2D Grid -> ZERO 64-bit Division, ZERO CALL.REL!)
 * ============================================================================ */

template <uint32_t OUT_MODE>
__global__ void __launch_bounds__(256) k_fp8_splitk_reduce(
    void* __restrict__ Y_out,
    const float* __restrict__ partials,
    const float* __restrict__ a_scale,
    const float* __restrict__ b_scale,
    float extra_scale,
    uint32_t M,
    uint32_t N,
    uint32_t split_k)
{
    const uint32_t m  = blockIdx.y;
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = N >> 2;
    if (m >= M || c4 >= n4) return;

    const uint32_t c = c4 << 2;
    const uint64_t plane_stride = static_cast<uint64_t>(M) * N;
    const uint64_t off = static_cast<uint64_t>(m) * N + c;

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (uint32_t s = 0u; s < split_k; ++s) {
        const float4 p = *reinterpret_cast<const float4*>(partials + static_cast<uint64_t>(s) * plane_stride + off);
        acc.x += p.x;
        acc.y += p.y;
        acc.z += p.z;
        acc.w += p.w;
    }

    const float sa = ((a_scale != nullptr) ? __ldg(a_scale + m) : 1.0f) * extra_scale;
    const float4 sb = (b_scale != nullptr)
        ? __ldg(reinterpret_cast<const float4*>(b_scale + c))
        : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    acc.x *= sa * sb.x;
    acc.y *= sa * sb.y;
    acc.z *= sa * sb.z;
    acc.w *= sa * sb.w;

    if constexpr (OUT_MODE == 0u) {
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(acc.x, acc.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(acc.z, acc.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<__nv_bfloat16*>(Y_out) + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1));
    } else if constexpr (OUT_MODE == 1u) {
        const __half2 h0 = __float22half2_rn(make_float2(acc.x, acc.y));
        const __half2 h1 = __float22half2_rn(make_float2(acc.z, acc.w));
        *reinterpret_cast<uint2*>(reinterpret_cast<__half*>(Y_out) + off) =
            make_uint2(*reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1));
    } else {
        *reinterpret_cast<float4*>(reinterpret_cast<float*>(Y_out) + off) = acc;
    }
}

__global__ void __launch_bounds__(128) k_fp8_hc_down_splitk_silu_quant(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    const float* __restrict__ partials,
    const float* __restrict__ w_scale,
    const float* __restrict__ x_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    float inv_hc,
    uint32_t split_k)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint8_t* out_row = dst_fp8 + static_cast<uint64_t>(t) * N;

    if (t >= M) {
        for (uint32_t c = tid; c < N; c += 128u) out_row[c] = 0u;
        if (tid == 0u) dst_scale[t] = 1.0f;
        return;
    }

    const float xs = __ldg(x_scale + t) * inv_hc;
    const uint64_t plane_stride = static_cast<uint64_t>(M) * N;
    __shared__ float smem[4];

    if (N == 256u) {
        const uint32_t c0 = tid * 2u;
        const uint64_t row_off = static_cast<uint64_t>(t) * 256ull + c0;
        float s0 = 0.0f, s1 = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            const float2 p = *reinterpret_cast<const float2*>(
                partials + static_cast<uint64_t>(s) * plane_stride + row_off);
            s0 += p.x;
            s1 += p.y;
        }
        const float2 ws = __ldg(reinterpret_cast<const float2*>(w_scale + c0));
        const float v0 = fp8_fast_silu_f32(s0 * ws.x * xs);
        const float v1 = fp8_fast_silu_f32(s1 * ws.y * xs);

        float mx = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        }
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();

        if (tid < split_k * 8u) {
            const uint32_t sp   = tid >> 3;
            const uint32_t line = tid & 7u;
            const void* ptr = reinterpret_cast<const uint8_t*>(
                partials + static_cast<uint64_t>(sp) * plane_stride + static_cast<uint64_t>(t) * 256ull)
                + static_cast<uint64_t>(line) * 128ull;
            if ((reinterpret_cast<uintptr_t>(ptr) & 127u) == 0u) {
                l2_discard_128b(ptr);
            }
        }

        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc  = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scale[t] = smem[0];
        }
        __syncthreads();

        const float inv_s = fp8_fast_rcp_f32(smem[0]);
        const uint8_t q0 = fp8_f32_to_e4m3_rn(v0 * inv_s);
        const uint8_t q1 = fp8_f32_to_e4m3_rn(v1 * inv_s);
        *reinterpret_cast<uint16_t*>(out_row + c0) = static_cast<uint16_t>(q0) | (static_cast<uint16_t>(q1) << 8);
        return;
    }

    float mx = 0.0f;
    for (uint32_t c = tid; c < N; c += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            acc += partials[static_cast<uint64_t>(s) * plane_stride + static_cast<uint64_t>(t) * N + c];
        }
        const float v = fp8_fast_silu_f32(acc * __ldg(w_scale + c) * xs);
        mx = fmaxf(mx, fabsf(v));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    }
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float sc  = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        dst_scale[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = fp8_fast_rcp_f32(smem[0]);
    for (uint32_t c = tid; c < N; c += 128u) {
        float acc = 0.0f;
        for (uint32_t s = 0u; s < split_k; ++s) {
            acc += partials[static_cast<uint64_t>(s) * plane_stride + static_cast<uint64_t>(t) * N + c];
        }
        const float v = fp8_fast_silu_f32(acc * __ldg(w_scale + c) * xs);
        out_row[c] = fp8_f32_to_e4m3_rn(v * inv_s);
    }
}

/* ============================================================================
 * 8. Typed Launch Helpers & Empirically Tuned GB10 Dispatch
 * ============================================================================ */

template <
    uint32_t BM, uint32_t BN, uint32_t BK,
    uint32_t WM_WARPS, uint32_t WN_WARPS,
    uint32_t STAGES, uint32_t MIN_BLOCKS,
    uint32_t OUT_MODE, bool ST_CS>
static bool launch_tile_impl(
    void* Y_out,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t split_k,
    uint32_t use_l2_hints,
    cudaStream_t stream)
{
    const uint32_t box_a_rows = (BM == 256u) ? 128u : BM;
    const uint32_t box_b_rows = (BN == 256u) ? 128u : BN;
    const CUtensorMapL2promotion l2_promo =
        (BK == 128u) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, BK, box_a_rows, l2_promo)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_fp8, N, K, BK, box_b_rows, l2_promo)) return false;

    constexpr uint32_t kPipeBytes = STAGES * (BM + BN) * BK;
    constexpr uint32_t kSmemBytes = kPipeBytes + 128u;
    constexpr uint32_t kThreads   = WM_WARPS * WN_WARPS * 32u;

    auto kern = k_fp8_prefill_qmma_tma<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, OUT_MODE, ST_CS>;
    if (!ensure_kernel_smem<k_fp8_prefill_qmma_tma<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, OUT_MODE, ST_CS>>(
            kSmemBytes, true)) {
        return false;
    }

    const dim3 grid((N + BN - 1u) / BN, (M + BM - 1u) / BM, (OUT_MODE == 3u) ? split_k : 1u);
    kern<<<grid, kThreads, kSmemBytes, stream>>>(
        tmapA, tmapB, Y_out, a_scale, b_scale, M, N, K, extra_scale, split_k, use_l2_hints);
    return cudaGetLastError() == cudaSuccess;
}

template <
    uint32_t BM, uint32_t BN, uint32_t BK,
    uint32_t WM_WARPS, uint32_t WN_WARPS,
    uint32_t STAGES, uint32_t MIN_BLOCKS>
static bool launch_tile_dispatch_out(
    void* Y_out,
    Fp8TcOutDtype out_dtype,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float extra_scale,
    uint32_t use_l2_hints,
    bool streaming_store,
    cudaStream_t stream)
{
    if (out_dtype == FP8_TC_OUT_BF16) {
        if (streaming_store) {
            return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 0u, true>(
                Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
        }
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 0u, false>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    if (out_dtype == FP8_TC_OUT_FP16) {
        if (streaming_store) {
            return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 1u, true>(
                Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
        }
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 1u, false>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    if (streaming_store) {
        return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 2u, true>(
            Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
    }
    return launch_tile_impl<BM, BN, BK, WM_WARPS, WN_WARPS, STAGES, MIN_BLOCKS, 2u, false>(
        Y_out, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, 1u, use_l2_hints, stream);
}

static uint32_t pick_l2_hint_mode(uint32_t M, uint32_t N, uint32_t K) {
    const uint64_t a_bytes = static_cast<uint64_t>(M) * K;
    const uint64_t b_bytes = static_cast<uint64_t>(N) * K;
    if (a_bytes + b_bytes <= 16ull * 1024ull * 1024ull) {
        return 0u;
    }
    return (b_bytes >= a_bytes) ? 1u : 2u;
}

static Fp8TcTileMode select_auto_tile(
    uint32_t M, uint32_t N, uint32_t K,
    bool has_splitk_ws, size_t splitk_ws_bytes,
    uint32_t& out_splitk)
{
    out_splitk = 1u;
    if (has_splitk_ws && K >= 4096u && M <= 1536u && N <= 512u) {
        const uint32_t base_ctas = ((M + 63u) / 64u) * ((N + 127u) / 128u);
        if (base_ctas < 48u) {
            uint32_t sk = (96u + base_ctas - 1u) / std::max(1u, base_ctas);
            sk = std::min<uint32_t>(sk, std::min<uint32_t>(6u, K / 128u));
            while (sk > 1u && fp8_prefill_tc_splitk_ws_bytes(M, N, sk) > splitk_ws_bytes) --sk;
            if (sk > 1u) {
                out_splitk = sk;
                return FP8_TC_TILE_SPLITK_64x128;
            }
        }
    }
    /* Empirically fastest GB10 tiles from live cold-DRAM sweep:
     *   - Skinny N <= 512, M >= 1024: 64x128x64_S3 (or 128x128x128_S3)
     *   - Square / tall-K L2-resident (M==4096, N<=4096, K>=2048): 128x128x64_S3 (175.8 TF!)
     *   - Wide-N / short-K (in_proj_qkv 4096x8192x2048, shared_down 4096x2048x512):
     *     128x128x64_W8 (256T, 2 CTAs/SM = 16 warps/SM, 125 regs, 48 KiB SMEM -> 172.8 TF!)
     *   - Small M <= 512, wide N >= 4096: 128x128x64_S3 */
    if (M >= 1024u && N <= 512u) {
        return FP8_TC_TILE_64x128x64_S3;
    }
    if (M >= 2048u && N >= 2048u && N <= 4096u && K >= 2048u) {
        return FP8_TC_TILE_128x128x64_S3;
    }
    if (M <= 512u && N >= 4096u) {
        return FP8_TC_TILE_128x128x64_S3;
    }
    return FP8_TC_TILE_128x128x64_W8;
}

} // namespace

/* ============================================================================
 * 9. Public C++ API
 * ============================================================================ */

bool fp8_prefill_tc_supported(
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    uint32_t M,
    uint32_t N,
    uint32_t K)
{
    if (!X_fp8 || !W_fp8 || M == 0u || N < 16u || K < 64u) return false;
    if ((K & 63u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(X_fp8) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(W_fp8) & 15u) != 0u) return false;
    return TmaEncoderRuntime::instance().get_encoder() != nullptr;
}

bool launch_fp8_prefill_tc(
    void* Y_out,
    Fp8TcOutDtype out_dtype,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    float extra_scale,
    float* d_splitk_ws,
    size_t splitk_ws_bytes,
    Fp8TcTileMode tile_override,
    uint32_t splitk_override)
{
    if (!Y_out || !fp8_prefill_tc_supported(X_fp8, W_fp8, M, N, K)) return false;

    uint32_t split_k = 1u;
    Fp8TcTileMode mode = tile_override;
    if (mode == FP8_TC_TILE_AUTO) {
        mode = select_auto_tile(M, N, K, d_splitk_ws != nullptr, splitk_ws_bytes, split_k);
    } else if (mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256) {
        split_k = (splitk_override >= 2u) ? splitk_override : 3u;
    }
    if (splitk_override >= 2u && (mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256)) {
        split_k = std::min<uint32_t>(splitk_override, K / 128u);
    }

    if ((mode == FP8_TC_TILE_128x128x128_S3 || mode == FP8_TC_TILE_64x128x128_S3 ||
         mode == FP8_TC_TILE_SPLITK_32x256) && (K & 127u) != 0u) {
        if (mode == FP8_TC_TILE_128x128x128_S3) mode = FP8_TC_TILE_128x128x64_W8;
        else if (mode == FP8_TC_TILE_64x128x128_S3) mode = FP8_TC_TILE_64x128x64_S3;
        else mode = FP8_TC_TILE_SPLITK_64x128;
    }

    const uint32_t elem_b = (out_dtype == FP8_TC_OUT_FP32) ? 4u : 2u;
    const uint64_t out_bytes = static_cast<uint64_t>(M) * static_cast<uint64_t>(N) * elem_b;
    const bool streaming_store = (out_bytes > 20ull * 1024ull * 1024ull);
    const uint32_t l2_hints = pick_l2_hint_mode(M, N, K);

    if ((mode == FP8_TC_TILE_SPLITK_64x128 || mode == FP8_TC_TILE_SPLITK_32x256) &&
        split_k >= 2u && d_splitk_ws != nullptr &&
        fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) <= splitk_ws_bytes &&
        ((N & 3u) == 0u)) {
        bool ok = false;
        if (mode == FP8_TC_TILE_SPLITK_32x256) {
            ok = launch_tile_impl<32u, 256u, 128u, 2u, 4u, 2u, 1u, 3u, false>(
                d_splitk_ws, X_fp8, W_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
        } else {
            ok = launch_tile_impl<64u, 128u, 64u, 2u, 2u, 3u, 2u, 3u, false>(
                d_splitk_ws, X_fp8, W_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
        }
        if (!ok) return false;

        const uint32_t n4 = N >> 2;
        const dim3 red_grid((n4 + 255u) / 256u, M);
        if (out_dtype == FP8_TC_OUT_BF16) {
            k_fp8_splitk_reduce<0u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        } else if (out_dtype == FP8_TC_OUT_FP16) {
            k_fp8_splitk_reduce<1u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        } else {
            k_fp8_splitk_reduce<2u><<<red_grid, 256, 0, stream>>>(
                Y_out, d_splitk_ws, a_scale, b_scale, extra_scale, M, N, split_k);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    switch (mode) {
        case FP8_TC_TILE_128x128x64_W8:
            return launch_tile_dispatch_out<128u, 128u, 64u, 4u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x128x128_S3:
            return launch_tile_dispatch_out<128u, 128u, 128u, 4u, 2u, 3u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x256x64_S4:
            return launch_tile_dispatch_out<128u, 256u, 64u, 2u, 4u, 4u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_256x128x64_S4:
            return launch_tile_dispatch_out<256u, 128u, 64u, 4u, 2u, 4u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x128x64_S3:
            return launch_tile_dispatch_out<64u, 128u, 64u, 2u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x128x128_S3:
            return launch_tile_dispatch_out<64u, 128u, 128u, 4u, 2u, 3u, 1u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_64x256x64_S2:
            return launch_tile_dispatch_out<64u, 256u, 64u, 1u, 4u, 2u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_32x256x64_S2:
            return launch_tile_dispatch_out<32u, 256u, 64u, 2u, 4u, 2u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
        case FP8_TC_TILE_128x128x64_S3:
        default:
            return launch_tile_dispatch_out<128u, 128u, 64u, 2u, 2u, 3u, 2u>(
                Y_out, out_dtype, X_fp8, W_fp8, a_scale, b_scale, M, N, K, extra_scale, l2_hints, streaming_store, stream);
    }
}

bool launch_fp8_hc_down_silu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    float* d_splitk_ws,
    size_t splitk_ws_bytes,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t splitk_override,
    uint32_t hc_mode)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !w_scale || hc == 0u || Tp < M) return false;
    if (!fp8_prefill_tc_supported(X_fp8, W_down_fp8, M, N, K)) return false;
    if ((N & 15u) != 0u) return false;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint32_t mode = hc_mode;
    if (mode == 0u) {
        if (d_splitk_ws != nullptr && fp8_prefill_tc_splitk_ws_bytes(M, N, 3u) <= splitk_ws_bytes && K >= 4096u) {
            mode = 5u; /* Split-K 64x128x64_S3 (fastest L2-HOT in real Qwen4 L2-strip!) */
        } else {
            mode = (N == 256u && (K & 127u) == 0u) ? 2u : 1u; /* FUSED_32x256_128 (fastest Cold-DRAM, zero scratch!) */
        }
    }

    if ((mode >= 1u && mode <= 3u) && N == 256u) {
        if (mode == 2u && (K & 127u) == 0u) {
            CUtensorMap tmapA{}, tmapB{};
            if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 128u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
            if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 128u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
            constexpr uint32_t kSmem = 2u * (32u + 256u) * 128u + 128u;
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<32u, 128u, 2u, 2u, 1u>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single<32u, 128u, 2u, 2u, 1u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
            return cudaGetLastError() == cudaSuccess;
        }
        if (mode == 3u) {
            CUtensorMap tmapA{}, tmapB{};
            if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
            if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
            constexpr uint32_t kSmem = 2u * (32u + 256u) * 64u + 128u; /* 36,992 B -> 2 CTAs/SM! */
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<32u, 64u, 2u, 2u, 2u>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single<32u, 64u, 2u, 2u, 2u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
            return cudaGetLastError() == cudaSuccess;
        }
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 16u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        constexpr uint32_t kSmem = 2u * (16u + 256u) * 64u + 128u;
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single<16u, 64u, 1u, 2u, 2u>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single<16u, 64u, 1u, 2u, 2u><<<(Tp + 15u) / 16u, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc);
        return cudaGetLastError() == cudaSuccess;
    }

    if (!d_splitk_ws) return false;
    uint32_t split_k = splitk_override;
    if (split_k == 0u) split_k = 3u;
    const uint32_t k_unit = (mode == 4u && (K & 127u) == 0u) ? 128u : 64u;
    split_k = std::max(1u, std::min<uint32_t>(split_k, K / k_unit));
    while (split_k > 1u && fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) > splitk_ws_bytes) --split_k;
    if (fp8_prefill_tc_splitk_ws_bytes(M, N, split_k) > splitk_ws_bytes) return false;

    const uint32_t l2_hints = 2u;
    bool ok = false;
    if (mode == 4u && (K & 127u) == 0u) {
        ok = launch_tile_impl<32u, 256u, 128u, 2u, 4u, 2u, 1u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    } else if (mode == 6u) {
        ok = launch_tile_impl<64u, 128u, 64u, 4u, 2u, 3u, 2u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    } else {
        ok = launch_tile_impl<64u, 128u, 64u, 2u, 2u, 3u, 2u, 3u, false>(
            d_splitk_ws, X_fp8, W_down_fp8, nullptr, nullptr, M, N, K, 1.0f, split_k, l2_hints, stream);
    }
    if (!ok) return false;

    k_fp8_hc_down_splitk_silu_quant<<<Tp, 128, 0, stream>>>(
        dst_fp8, dst_scale, d_splitk_ws, w_scale, x_scale, M, Tp, N, inv_hc, split_k);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_hc_down_silu_quant_tc_gs(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t max_ctas,
    uint32_t gs_mode,
    bool keep_x_l2)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !w_scale || hc == 0u || Tp < M || N != 256u) return false;
    if (!fp8_prefill_tc_supported(X_fp8, W_down_fp8, M, N, K)) return false;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint32_t mode = gs_mode;
    if (mode == 2u && (K & 127u) != 0u) mode = 3u;
    if (mode < 1u || mode > 3u) mode = 3u;

    if (mode == 2u) {
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 128u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 128u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        constexpr uint32_t kSmem = 2u * (32u + 256u) * 128u + 1152u;
        const uint32_t n_tiles = (Tp + 31u) / 32u;
        const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 128u, 2u, 2u, 1u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (mode == 3u) {
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 32u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        constexpr uint32_t kSmem = 2u * (32u + 256u) * 64u + 1152u; /* ~38 KiB -> 2 CTAs/SM! */
        const uint32_t n_tiles = (Tp + 31u) / 32u;
        const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_fused_single_gs<32u, 64u, 2u, 2u, 2u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, X_fp8, M, K, 64u, 16u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    constexpr uint32_t kSmem = 2u * (16u + 256u) * 64u + 1152u; /* ~36 KiB -> 2 CTAs/SM! */
    const uint32_t n_tiles = (Tp + 15u) / 16u;
    const uint32_t grid    = (max_ctas > 0u) ? std::min(max_ctas, n_tiles) : n_tiles;
    if (keep_x_l2) {
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, true>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, true><<<grid, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
    } else {
        if (!ensure_kernel_smem<k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, false>>(kSmem, true)) return false;
        k_fp8_hc_down_fused_single_gs<16u, 64u, 1u, 2u, 2u, false><<<grid, 128, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, x_scale, w_scale, M, Tp, K, inv_hc, n_tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_hc_down_tma_splitk_fused_gs(
    uint8_t* dst_fp8,
    float* dst_scale,
    float* d_part_scratch,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t split_k,
    uint32_t max_ctas,
    uint32_t sk_mode,
    bool keep_x_l2)
{
    if (!dst_fp8 || !dst_scale || !d_part_scratch || !x_scale || !w_scale || hc == 0u || Tp < M || N != 256u) {
        return false;
    }
    if (Tp > 16384u || !fp8_prefill_tc_supported(X_fp8, W_down_fp8, M, N, K)) return false;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    HcTmaSyncPool& sync_pool = HcTmaSyncPool::instance();
    if (!sync_pool.ensure(cur_dev, stream)) return false;

    const float inv_hc = 1.0f / static_cast<float>(hc);
    uint32_t mode = sk_mode;
    if (mode == 2u && (K & 127u) != 0u) mode = 3u;
    if (mode < 1u || mode > 3u) mode = 3u;

    const uint32_t bk = (mode == 2u) ? 128u : 64u;
    const uint32_t total_kt = K / bk;
    if (split_k == 0u) split_k = (M <= 256u) ? 8u : ((M <= 512u) ? 4u : 2u);
    if (split_k > 16u) split_k = 16u;
    if (split_k > total_kt) split_k = total_kt;
    if (split_k == 0u) split_k = 1u;

    const uint32_t n_m_tiles   = (Tp + 63u) / 64u;
    const uint32_t total_tiles = n_m_tiles * split_k;
    const uint32_t grid        = (max_ctas > 0u) ? std::min(max_ctas, total_tiles) : total_tiles;

    if (mode == 2u) {
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8,      M,    K, 128u, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 128u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;
        constexpr uint32_t kSmem = 2u * (64u + 256u) * 128u + 1280u; /* 83,200 B */
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<128u, 2u, 1u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_tma_splitk_fused_gs<128u, 2u, 1u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
                x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<128u, 2u, 1u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_tma_splitk_fused_gs<128u, 2u, 1u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
                x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    if (mode == 3u) {
        /* BK=64, STAGES=2 -> 42 KiB SMEM, 2 CTAs/SM = 16 warps/SM! */
        CUtensorMap tmapA{}, tmapB{};
        if (!encode_tma_2d_u8_cached(tmapA, X_fp8,      M,    K, 64u, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
        constexpr uint32_t kSmem = 2u * (64u + 256u) * 64u + 1280u; /* 42,240 B -> 2 CTAs/SM! */
        if (keep_x_l2) {
            if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<64u, 2u, 2u, true>>(kSmem, true)) return false;
            k_fp8_hc_down_tma_splitk_fused_gs<64u, 2u, 2u, true><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
                x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
        } else {
            if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<64u, 2u, 2u, false>>(kSmem, true)) return false;
            k_fp8_hc_down_tma_splitk_fused_gs<64u, 2u, 2u, false><<<grid, 256, kSmem, stream>>>(
                tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
                x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    CUtensorMap tmapA{}, tmapB{};
    if (!encode_tma_2d_u8_cached(tmapA, X_fp8,      M,    K, 64u, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapB, W_down_fp8, 256u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    constexpr uint32_t kSmem = 3u * (64u + 256u) * 64u + 1280u; /* 62,720 B */
    if (keep_x_l2) {
        if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<64u, 3u, 1u, true>>(kSmem, true)) return false;
        k_fp8_hc_down_tma_splitk_fused_gs<64u, 3u, 1u, true><<<grid, 256, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
            x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
    } else {
        if (!ensure_kernel_smem<k_fp8_hc_down_tma_splitk_fused_gs<64u, 3u, 1u, false>>(kSmem, true)) return false;
        k_fp8_hc_down_tma_splitk_fused_gs<64u, 3u, 1u, false><<<grid, 256, kSmem, stream>>>(
            tmapA, tmapB, dst_fp8, dst_scale, d_part_scratch, sync_pool.d_down_done,
            x_scale, w_scale, M, Tp, K, inv_hc, split_k, n_m_tiles);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_hc_up_tma_post_fused_gs(
    const uint8_t* lo_fp8,
    const float* lo_sc,
    const uint8_t* up_w_data,
    const float* up_w_scales,
    const uint8_t* xn_fp8,
    const float* xn_scales,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_fp8,
    float* dst_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float* dst_sh_gate_logit,
    __nv_bfloat16* tmp_bf16,
    uint32_t T,
    uint32_t Tp,
    uint32_t E,
    uint32_t rank,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t max_ctas,
    uint32_t up_mode,
    bool discard_xn_l2,
    bool evict_bf16_on_post)
{
    if (T == 0u || E != 2048u || rank != 256u || hc != 4u) return false;
    if (!lo_fp8 || !lo_sc || !up_w_data || !up_w_scales || !xn_fp8 || !xn_scales) return false;
    if (Tp < T) Tp = T;
    if (Tp > 8192u) return false;
    if (!fp8_prefill_tc_supported(lo_fp8, up_w_data, T, 8192u, 256u)) return false;
    if ((reinterpret_cast<uintptr_t>(xn_fp8) & 15u) != 0u) return false;

    const bool want_fp8  = (dst_fp8 != nullptr && dst_fp8_sc != nullptr);
    const bool want_sh   = (sh_gate_w != nullptr && dst_sh_gate_logit != nullptr);
    const bool need_post = want_fp8 || want_sh;
    __nv_bfloat16* up_bf16 = dst_bf16 ? dst_bf16 : (need_post ? tmp_bf16 : nullptr);
    if (!up_bf16) return false;

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    HcTmaSyncPool& sync_pool = HcTmaSyncPool::instance();
    if (!sync_pool.ensure(cur_dev, stream)) return false;

    const uint32_t n_t_tiles   = (Tp + 63u) / 64u;
    const uint32_t total_tiles = n_t_tiles * 16u;
    const uint32_t grid        = (max_ctas > 0u) ? std::min(max_ctas, total_tiles) : total_tiles;
    const bool disc_xn  = discard_xn_l2 && ((reinterpret_cast<uintptr_t>(xn_fp8) & 127u) == 0u) && (xn_fp8 != dst_fp8);
    const bool disc_tmp = (tmp_bf16 != nullptr) && (up_bf16 == tmp_bf16) && (up_bf16 != dst_bf16) &&
                          ((reinterpret_cast<uintptr_t>(up_bf16) & 127u) == 0u);

    const uint32_t mode = (up_mode == 1u || up_mode == 3u) ? 1u : 2u;
    const bool pure_up  = (up_mode == 3u);
    const uint32_t bk   = (mode == 2u) ? 128u : 64u;
    const CUtensorMapL2promotion l2p =
        (mode == 2u) ? CU_TENSOR_MAP_L2_PROMOTION_L2_256B : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;

    CUtensorMap tmapLo{}, tmapW{}, tmapXn{};
    if (!encode_tma_2d_u8_cached(tmapLo, lo_fp8,    T,     256u,  bk,   64u,  l2p)) return false;
    if (!encode_tma_2d_u8_cached(tmapW,  up_w_data, 8192u, 256u,  bk,   128u, l2p)) return false;
    if (!encode_tma_2d_u8_cached(tmapXn, xn_fp8,    T,     8192u, 128u, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) return false;

#define LAUNCH_HC_UP_TMA(BKV, MBV, WF, WS, EB, SE)                                                     \
    do {                                                                                               \
        constexpr uint32_t kSm = 64u * 256u + 2u * 128u * (BKV) + 64u * 128u + 128u;                   \
        if (!ensure_kernel_smem<k_fp8_hc_up_tma_post_fused_gs<BKV, MBV, WF, WS, EB, SE>>(kSm, true))   \
            return false;                                                                              \
        k_fp8_hc_up_tma_post_fused_gs<BKV, MBV, WF, WS, EB, SE><<<grid, 256, kSm, stream>>>(           \
            tmapLo, tmapW, tmapXn, up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit,         \
            lo_sc, up_w_scales, xn_fp8, xn_scales, sync_pool.d_up_meta_mx, sync_pool.d_up_meta_sh,     \
            sync_pool.d_up_done, T, Tp, n_t_tiles, disc_xn, disc_tmp);                                 \
    } while (0)

    if (pure_up) {
        if (!need_post) LAUNCH_HC_UP_TMA(64u, 2u, false, false, false, true);
        else            LAUNCH_HC_UP_TMA(64u, 2u, false, false, false, false);
    } else if (mode == 2u) {
        if (want_fp8 && want_sh)       LAUNCH_HC_UP_TMA(128u, 1u, true,  true,  true,  false);
        else if (want_fp8)             LAUNCH_HC_UP_TMA(128u, 1u, true,  false, true,  false);
        else if (want_sh)              LAUNCH_HC_UP_TMA(128u, 1u, false, true,  false, true);
        else                           LAUNCH_HC_UP_TMA(128u, 1u, false, false, false, true);
    } else {
        if (want_fp8 && want_sh)       LAUNCH_HC_UP_TMA(64u,  2u, true,  true,  true,  false);
        else if (want_fp8)             LAUNCH_HC_UP_TMA(64u,  2u, true,  false, true,  false);
        else if (want_sh)              LAUNCH_HC_UP_TMA(64u,  2u, false, true,  false, true);
        else                           LAUNCH_HC_UP_TMA(64u,  2u, false, false, false, true);
    }
#undef LAUNCH_HC_UP_TMA
    (void)evict_bf16_on_post;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_fp8_shared_gate_up_swiglu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_gate_fp8,
    const float* wg_scale,
    const uint8_t* W_up_fp8,
    const float* wu_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    uint32_t swiglu_mode)
{
    if (!dst_fp8 || !dst_scale || !x_scale || !wg_scale || !wu_scale || Tp < M) return false;
    if (N != 512u || !fp8_prefill_tc_supported(X_fp8, W_gate_fp8, M, N, K)) return false;
    if (!W_up_fp8 || (reinterpret_cast<uintptr_t>(W_up_fp8) & 15u) != 0u) return false;

    const uint32_t mode = (swiglu_mode != 0u) ? swiglu_mode : ((M >= 2048u) ? 3u : ((M >= 512u) ? 2u : 1u));
    const uint32_t bm = (mode == 3u) ? 48u : ((mode == 2u) ? 32u : 16u);

    CUtensorMap tmapA{}, tmapWg{}, tmapWu{};
    if (!encode_tma_2d_u8_cached(tmapA,  X_fp8,      M,    K, 64u, bm,   CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapWg, W_gate_fp8, 512u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;
    if (!encode_tma_2d_u8_cached(tmapWu, W_up_fp8,   512u, K, 64u, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) return false;

    if (mode == 3u) {
        constexpr uint32_t kSmem = 2u * (48u + 512u) * 64u + 128u; /* 71,808 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<48u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<48u><<<(Tp + 47u) / 48u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    } else if (mode == 2u) {
        constexpr uint32_t kSmem = 2u * (32u + 512u) * 64u + 128u; /* 69,760 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<32u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<32u><<<(Tp + 31u) / 32u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    } else {
        constexpr uint32_t kSmem = 2u * (16u + 512u) * 64u + 128u; /* 67,712 B */
        if (!ensure_kernel_smem<k_fp8_shared_gate_up_swiglu_quant<16u>>(kSmem, true)) return false;
        k_fp8_shared_gate_up_swiglu_quant<16u><<<(Tp + 15u) / 16u, 256, kSmem, stream>>>(
            tmapA, tmapWg, tmapWu, dst_fp8, dst_scale, x_scale, wg_scale, wu_scale, M, Tp, K);
    }
    return cudaGetLastError() == cudaSuccess;
}

} // namespace qwen4
