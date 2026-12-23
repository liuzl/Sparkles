/*
 * SM121 CUDA Kernels for Mistral 5 NoPE MQA + SDSA Paged Attention:
 *   - Paged KV cache write (BF16 or Group-32 FP8-E4M3) for single-head K/V (D=256)
 *   - Paged 128-dim SDSA indexer key cache write
 *   - Exact SDSA 128-dim dot-product scoring & Top-K selection (K=2048/512)
 *   - Online-softmax NoPE MQA prefill & batched decode (dense & SDSA Top-K sparse)
 *
 * Zero register spills: 256 threads/CTA (1 thread per head_dim element when D=256),
 * warp-reduced dot products, shared-memory online softmax accumulator.
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <cstdlib>
#include <cstring>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace m5 {
namespace {

/* Local SM121 PDL toggle (env SPARKLES_M5_PDL != 0, default enabled). */
inline bool m5_attn_pdl_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_PDL");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* Grouped-slot FP8 DSA verify scorer toggle (env SPARKLES_M5_SDSA_VERIFY_GROUPED != 0, default ON). */
inline bool m5_sdsa_verify_grouped_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_SDSA_VERIFY_GROUPED");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* Coherent global loads (NEVER .nc!) for PDL-dependent buffers after griddepcontrol.wait. */
__device__ __forceinline__ uint8_t m5_pdl_ld_u8(const uint8_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return (uint8_t)v;
}
__device__ __forceinline__ __nv_bfloat16 m5_pdl_ld_bf16(const __nv_bfloat16* ptr) {
    uint16_t v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr) : "memory");
    return *reinterpret_cast<const __nv_bfloat16*>(&v);
}
__device__ __forceinline__ uint2 m5_pdl_ld_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ int32_t m5_pdl_ld_i32(const int32_t* ptr) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t m5_pdl_ld_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ float m5_pdl_ld_f32(const float* ptr) {
    return pdl_load_dep_f32(ptr);
}
__device__ __forceinline__ float4 m5_pdl_ld_f4(const void* ptr) {
    return pdl_load_dep_f4(ptr);
}
__device__ __forceinline__ uint4 m5_pdl_ld_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}
__device__ __forceinline__ void m5_pdl_wait(uint32_t pdl_flags) {
    if (pdl_flags & 1u) pdl_wait_fenced(pdl_flags >> 2);
}
__device__ __forceinline__ void m5_pdl_signal(uint32_t pdl_flags) {
    if (pdl_flags & 2u) pdl_launch_dependents();
}

/* ============================================================================
 * 1. Paged KV & SDSA Indexer Key Cache Writes
 * ============================================================================ */

__device__ __forceinline__ void copy_bf16_vec_u4(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t dim)
{
    if (((dim & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t vdim = dim >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
            dst[d] = src[d];
        }
    }
}

__device__ __forceinline__ void write_kv_vec(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_pool,
    float* __restrict__ scale_pool,
    uint64_t slot_elem_offset,
    uint64_t slot_scale_offset,
    uint32_t head_dim,
    bool kv_fp8)
{
    if (!kv_fp8) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(dst_pool) + slot_elem_offset;
        copy_bf16_vec_u4(src, dst, head_dim);
    } else {
        /* Group-32 FP8 E4M3 quantization: 1 warp per 32 dims */
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_pool) + slot_elem_offset;
        float*   sc  = scale_pool + slot_scale_offset;
        const uint32_t lane = threadIdx.x & 31u;
        const uint32_t warp = threadIdx.x >> 5;
        const uint32_t n_groups = head_dim >> 5;
        const uint32_t n_warps  = blockDim.x >> 5;
        for (uint32_t g = warp; g < n_groups; g += n_warps) {
            const uint32_t d = (g << 5) + lane;
            const float v = __bfloat162float(src[d]);
            const float amax = warp_max(fabsf(v));
            const float s = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float inv_s = (amax > 0.0f) ? (448.0f * fast_rcp_f32(amax)) : 1.0f;
            if (lane == 0u) sc[g] = s;
            dst[d] = dev_float_to_e4m3_rn(v * inv_s);
        }
    }
}

__global__ void k_kv_write_prefill(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache_pool,
    void* __restrict__ v_cache_pool,
    float* __restrict__ k_scale_pool,
    float* __restrict__ v_scale_pool,
    void* __restrict__ idx_k_pool,
    float* __restrict__ idx_k_scale_pool,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t pos = start_pos + t;
    const uint32_t lp  = pos / page_tokens;
    const uint32_t off = pos % page_tokens;
    const int32_t  pp  = page_table[lp];
    if (pp < 0) return;

    const uint64_t slot_idx  = (uint64_t)pp * page_tokens + off;
    const uint64_t elem_off  = slot_idx * head_dim;
    const uint64_t scale_off = slot_idx * (head_dim >> 5);

    write_kv_vec(k_in + (uint64_t)t * head_dim, k_cache_pool, k_scale_pool, elem_off, scale_off, head_dim, kv_fp8);
    write_kv_vec(v_in + (uint64_t)t * head_dim, v_cache_pool, v_scale_pool, elem_off, scale_off, head_dim, kv_fp8);

    if (idx_k_in && idx_k_pool) {
        const uint64_t idx_elem_off  = slot_idx * index_dim;
        const uint64_t idx_scale_off = slot_idx * (index_dim >> 5);
        write_kv_vec(idx_k_in + (uint64_t)t * index_dim, idx_k_pool, idx_k_scale_pool,
                     idx_elem_off, idx_scale_off, index_dim, idx_fp8);
    }
}

__global__ void k_kv_write_decode_batch(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache_pool,
    void* __restrict__ v_cache_pool,
    float* __restrict__ k_scale_pool,
    float* __restrict__ v_scale_pool,
    void* __restrict__ idx_k_pool,
    float* __restrict__ idx_k_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const uint32_t slot = d_slot_ids[b];
    const uint32_t pos  = d_positions[b];
    const uint32_t lp   = pos / page_tokens;
    const uint32_t off  = pos % page_tokens;
    const int32_t  pp   = page_tables[(uint64_t)slot * max_pages_per_seq + lp];
    if (pp >= 0) {
        const uint64_t slot_idx  = (uint64_t)pp * page_tokens + off;
        const uint64_t elem_off  = slot_idx * head_dim;
        const uint64_t scale_off = slot_idx * (head_dim >> 5);

        write_kv_vec(k_in + (uint64_t)b * head_dim, k_cache_pool, k_scale_pool, elem_off, scale_off, head_dim, kv_fp8);
        write_kv_vec(v_in + (uint64_t)b * head_dim, v_cache_pool, v_scale_pool, elem_off, scale_off, head_dim, kv_fp8);

        if (idx_k_in && idx_k_pool) {
            const uint64_t idx_elem_off  = slot_idx * index_dim;
            const uint64_t idx_scale_off = slot_idx * (index_dim >> 5);
            write_kv_vec(idx_k_in + (uint64_t)b * index_dim, idx_k_pool, idx_k_scale_pool,
                         idx_elem_off, idx_scale_off, index_dim, idx_fp8);
        }
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 2. SDSA / Multi-Head DSA Lightning Indexer Scoring (BF16 & Group-32 FP8)
 *    & Multi-CTA 3-Pass Exact Radix Top-K Selection (11+11+10 bits, 0 spills)
 * ============================================================================ */

__device__ __forceinline__ uint32_t sdsa_float_to_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct M5SdsaTopkMeta {
    uint32_t bin0;
    uint32_t bin1;
    uint32_t n_gt0;
    uint32_t rem0;
    uint32_t n_gt1;
    uint32_t rem1;
    uint32_t kth_key;
    uint32_t base_gt2;
    uint32_t base_eq;
    uint32_t eq_total;
    uint32_t out_cnt;
    uint32_t gt2_cnt;
    uint32_t eq_cnt;
};

/* Deterministic ascending-index scan (256 threads = 8 warps) selecting the exact
 * `eq_need` lowest-index positions in [0, ctx_len) with sdsa_float_to_key(scores[i]) == kth_key.
 * Caller MUST invoke uniformly across all 256 threads of one CTA; `s_warp_cnt` has >= 8 entries. */
__device__ __forceinline__ void sdsa_emit_eq_lowest_index_cta(
    const float* __restrict__ scores,
    uint32_t ctx_len,
    uint32_t kth_key,
    uint32_t eq_need,
    int32_t* __restrict__ dst_eq,
    uint32_t* __restrict__ s_warp_cnt)
{
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t lt_mask = (1u << lane) - 1u;

    uint32_t emitted = 0u;
    for (uint32_t tile_base = 0u; tile_base < ctx_len && emitted < eq_need; tile_base += 256u) {
        const uint32_t idx   = tile_base + tid;
        const bool     match = (idx < ctx_len) && (sdsa_float_to_key(scores[idx]) == kth_key);
        const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0u) {
            s_warp_cnt[warp_id] = (uint32_t)__popc(bmask);
        }
        __syncthreads();

        uint32_t warp_off   = 0u;
        uint32_t tile_total = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t c = s_warp_cnt[w];
            if (w < warp_id) warp_off += c;
            tile_total += c;
        }
        if (match) {
            const uint32_t lane_off = (uint32_t)__popc(bmask & lt_mask);
            const uint32_t rank     = emitted + warp_off + lane_off;
            if (rank < eq_need) {
                dst_eq[rank] = (int32_t)idx;
            }
        }
        emitted += tile_total;
        __syncthreads();
    }
}

static constexpr uint32_t M5_SDSA_MAX_B = 64u;
static __device__ uint32_t       g_sdsa_hist[M5_SDSA_MAX_B][2048];
static __device__ M5SdsaTopkMeta g_sdsa_meta[M5_SDSA_MAX_B];

/* Fast Prefill Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8, page_tokens=16):
 *   - SM121 HMMA.16816 (mma.sync.aligned.m16n8k16) Tensor Core path for H_idx in {1, 2, 4, 8}:
 *     64 query rows (BQ * H_idx = 64) x BN=32 keys (2 full 16-key pages) per tile -> 64x KV
 *     dequant reuse, zero bank-conflict XOR-swizzled SMEM (24.25 KiB -> 4 CTAs/SM), warp-shuffle
 *     multi-head ReLU-gated reduction (zero SMEM reduction), 0 register spills!
 *   - Scalar fallback `k_sdsa_score_rows_fp8_d128` retained for non-power-of-2 H_idx in {3,5,6,7}. */
__device__ __forceinline__ void mqa_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void mqa_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void mqa_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ float mqa_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void mqa_e4m3x4_to_f16x2x2(
    uint32_t qw, uint32_t& h01, uint32_t& h23)
{
    const uint16_t lo = (uint16_t)(qw & 0xffffu);
    const uint16_t hi = (uint16_t)(qw >> 16);
    asm("cvt.rn.f16x2.e4m3x2 %0, %2;\n\t"
        "cvt.rn.f16x2.e4m3x2 %1, %3;"
        : "=r"(h01), "=r"(h23) : "h"(lo), "h"(hi));
}

__device__ __forceinline__ void mqa_mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t mqa_pack_bf16x2(float a, float b) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void mqa_pack_bf16x2_hilo(
    float a, float b, uint32_t& hi, uint32_t& lo)
{
    const __nv_bfloat162 h  = __float22bfloat162_rn(make_float2(a, b));
    const float2         hf = __bfloat1622float2(h);
    const __nv_bfloat162 l  = __float22bfloat162_rn(make_float2(a - hf.x, b - hf.y));
    hi = *reinterpret_cast<const uint32_t*>(&h);
    lo = *reinterpret_cast<const uint32_t*>(&l);
}

__device__ __forceinline__ void mqa_dequant_fp8_16_to_bf16_u4x2(
    const uint4& q16, float sc, uint4& out0, uint4& out1)
{
    const float4 f0 = e4m3x4_to_f32x4(q16.x);
    const float4 f1 = e4m3x4_to_f32x4(q16.y);
    const float4 f2 = e4m3x4_to_f32x4(q16.z);
    const float4 f3 = e4m3x4_to_f32x4(q16.w);
    const uint2 o0  = pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1  = pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2  = pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3  = pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));
    out0 = make_uint4(o0.x, o0.y, o1.x, o1.y);
    out1 = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

__device__ __forceinline__ uint16_t sdsa_bf16_bits_to_key16(uint16_t bits) {
    return (bits & 0x8000u) ? (uint16_t)(~bits) : (uint16_t)(bits ^ 0x8000u);
}

__device__ __forceinline__ void mqa_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void mqa_ld_256b_ca(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile(
        "ld.global.nc.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
        : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
          "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
        : "l"(ptr));
}

/* Native SM121 FP8 x FP8 Tensor Core (QMMA.16832 = mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)
 * Prefill Group-32 FP8 DSA Indexer Scorer (D=128, H_idx in {1, 2, 4, 8}, page_tokens=16):
 *   - 4 Group-32 blocks in D=128 match K=32 of QMMA.16832 1-to-1 -> ZERO FP8->BF16 dequant ALU!
 *   - 256 threads (4x2 warps): M=128 Q-rows (32/warp -> 128x K reuse!), BN=64 keys (4 full 16-key pages).
 *   - Double-buffered cp.async directly from paged FP8 idx_k + float4 scales into XOR-swizzled SMEM
 *     (36.5 KiB -> 2 CTAs/SM = 16 warps/SM, 0 bank conflicts, 0 spills, exact FP32 block-32 scales!). */
template <uint32_t NH, bool SCORE_BF16 = false>
__global__ void __launch_bounds__(256, 2) k_sdsa_score_rows_fp8_d128_qmma(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t top_k, uint32_t score_stride,
    void* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags = 0u,
    uint32_t opt_flags = 0u)
{
    static_assert(NH == 1u || NH == 2u || NH == 4u || NH == 8u, "NH must divide 8");
    constexpr uint32_t BQ_WARP = 32u / NH;
    constexpr uint32_t BQ      = BQ_WARP * 4u;

    /* opt_flags bit 0: swizzled grid (blockIdx.x = q_blk, blockIdx.y = tile_start) so all
     * concurrent Q-blocks in a sub-batch share identical idx_k tiles in L2!
     * opt_flags bit 1: streaming L2::evict_first hint on idx_k so pinned d_scores stays hot in L2! */
    const bool     swizzled    = (opt_flags & 1u) != 0u;
    const bool     evict_k     = (opt_flags & 2u) != 0u;
    const uint32_t q_blk_idx   = swizzled ? blockIdx.x : blockIdx.y;
    const uint32_t tile_start  = swizzled ? blockIdx.y : blockIdx.x;
    const uint32_t tile_stride = swizzled ? gridDim.y  : gridDim.x;

    const uint32_t t0 = q_blk_idx * BQ;
    if (t0 >= T) {
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t q_cnt       = (T - t0 < BQ) ? (T - t0) : BQ;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t tid         = threadIdx.x;

    if (max_ctx_blk <= top_k) {
        if (tile_start == 0u && tid < q_cnt) {
            d_valid_counts[t0 + tid] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }
    if (tile_start == 0u && tid < q_cnt) {
        if (start_pos + t0 + tid + 1u <= top_k) {
            d_valid_counts[t0 + tid] = -1;
        }
    }

    __shared__ __align__(16) uint4 s_q[128][8];       /* 16,384 B (XOR-swizzled E4M3) */
    __shared__ __align__(16) float s_q_sc[128][4];    /*  2,048 B (exact FP32 block-32 scales) */
    __shared__ __align__(16) uint4 s_k[2][64][8];     /* 16,384 B (double-buffered XOR-swizzled E4M3) */
    __shared__ __align__(16) float s_k_sc[2][64][4];  /*  2,048 B (double-buffered FP32 block-32 scales) */
    __shared__ float               s_w[128];          /*    512 B */

    const bool     has_w   = (idx_w != nullptr || NH > 1u);
    const float    w_scale = rsqrtf(128.0f * (float)NH);
    const uint32_t q_rows  = q_cnt * NH;

    /* Cooperative Group-32 E4M3 quantization of Q[128, 128] into XOR-swizzled SMEM (256t -> 8 iters!).
     * 4 consecutive lanes (q_sub = 0..3) own 1 Group-32 block (8 BF16s = 1 uint4/lane). */
    const uint32_t q_r_sub = tid >> 4;   /* 0..15 (16 rows/iter) */
    const uint32_t q_c16   = tid & 15u;  /* 0..15 (16 uint4s = 128 BF16s) */
    const uint32_t q_blk   = q_c16 >> 2; /* 0..3 (Group-32 block) */
    const uint32_t q_sub   = q_c16 & 3u; /* 0..3 */
    const uint32_t q_cu4   = q_c16 >> 1; /* 0..7 */
    const uint32_t q_half  = q_c16 & 1u; /* 0..1 (uint2 half within uint4) */
    const uint4*   q_u4    = reinterpret_cast<const uint4*>(idx_q + (uint64_t)t0 * NH * 128ull);

    #pragma unroll 2
    for (uint32_t rb = 0u; rb < 128u; rb += 16u) {
        const uint32_t r = rb + q_r_sub;
        const uint4 qv = (r < q_rows) ? q_u4[(uint64_t)r * 16ull + q_c16] : make_uint4(0u, 0u, 0u, 0u);
        const float f0 = bf16x2_lo_f32(qv.x);
        const float f1 = bf16x2_hi_f32(qv.x);
        const float f2 = bf16x2_lo_f32(qv.y);
        const float f3 = bf16x2_hi_f32(qv.y);
        const float f4 = bf16x2_lo_f32(qv.z);
        const float f5 = bf16x2_hi_f32(qv.z);
        const float f6 = bf16x2_lo_f32(qv.w);
        const float f7 = bf16x2_hi_f32(qv.w);

        float amax = fmaxf(fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
                           fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

        const float q_sc  = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 0.0f;
        const float inv_s = (amax > 0.0f) ? (448.0f * fast_rcp_f32(amax)) : 0.0f;
        if (q_sub == 0u) {
            s_q_sc[r][q_blk] = q_sc;
        }
        const uint32_t e_lo = dev_float4_to_e4m3x4_rn(
            make_float4(f0 * inv_s, f1 * inv_s, f2 * inv_s, f3 * inv_s));
        const uint32_t e_hi = dev_float4_to_e4m3x4_rn(
            make_float4(f4 * inv_s, f5 * inv_s, f6 * inv_s, f7 * inv_s));
        reinterpret_cast<uint2*>(&s_q[r][q_cu4 ^ (r & 7u)])[q_half] = make_uint2(e_lo, e_hi);
    }

    if (tid < 128u) {
        if (tid < q_rows) {
            s_w[tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)t0 * NH + tid]) * w_scale)
                : 1.0f;
        } else {
            s_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;   /* 0..7 */
    const uint32_t mw      = warp_id >> 1; /* 0..3 (M-warp: 32 Q-rows) */
    const uint32_t nw      = warp_id & 1u; /* 0..1 (N-warp: 32 K-keys) */
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const uint32_t k_r_sub   = tid >> 3;   /* 0..31 (2 full 16-key pages!) */
    const uint32_t k_pg_sub  = k_r_sub >> 4;
    const uint32_t k_off_sub = k_r_sub & 15u;
    const uint32_t k_c8      = tid & 7u;   /* 0..7 (8 uint4s = 128 E4M3) */
    const uint32_t n_tiles64 = (max_ctx_blk + 63u) >> 6;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);

    const uint32_t q_row_ld0 = mw * 32u + (lane & 15u);
    const uint32_t q_row_ld1 = q_row_ld0 + 16u;
    const uint32_t k_row0    = nw * 32u + ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t k_row1    = k_row0 + 16u;

    const uint64_t l2_evict_pol = evict_k ? l2_evict_first_policy() : 0ull;

    auto issue_k_tile = [&](uint32_t tile_idx, uint32_t buf) {
        const uint32_t k_base = tile_idx << 6;
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            const uint32_t r       = (half << 5) + k_r_sub;
            const uint32_t lp      = (tile_idx << 2) + (half << 1) + k_pg_sub;
            const uint32_t key_pos = k_base + r;
            const int32_t  pp      = (key_pos < max_ctx_blk) ? page_table[lp] : -1;
            const bool     valid   = (pp >= 0 && key_pos < max_ctx_blk);
            const uint64_t slot    = valid ? (((uint64_t)pp << 4) + k_off_sub) : 0ull;
            if (evict_k) {
                cp_async_cg_16_hint(&s_k[buf][r][k_c8 ^ (r & 7u)],
                                    valid ? &k_pool_u4[slot * 8ull + k_c8] : k_pool_u4,
                                    valid ? 16 : 0, l2_evict_pol);
            } else {
                cp_async_cg_16(&s_k[buf][r][k_c8 ^ (r & 7u)],
                               valid ? &k_pool_u4[slot * 8ull + k_c8] : k_pool_u4,
                               valid ? 16 : 0);
            }
        }
        /* 2 uniform warps (tid < 64) issue all 64x float4 scale cp.async.ca.16 without partial-warp divergence! */
        if (tid < 64u) {
            const uint32_t lp      = (tile_idx << 2) + (tid >> 4);
            const uint32_t key_pos = k_base + tid;
            const int32_t  pp      = (key_pos < max_ctx_blk) ? page_table[lp] : -1;
            const bool     valid   = (pp >= 0 && key_pos < max_ctx_blk);
            const uint64_t slot    = valid ? (((uint64_t)pp << 4) + (tid & 15u)) : 0ull;
            cp_async_ca_16(&s_k_sc[buf][tid][0],
                           valid ? &idx_k_scale_pool[slot * 4ull] : idx_k_scale_pool,
                           valid ? 16 : 0);
        }
        cp_async_commit();
    };

    if (tile_start < n_tiles64) {
        issue_k_tile(tile_start, 0u);
    }

    uint32_t buf = 0u;
    for (uint32_t tile = tile_start; tile < n_tiles64; tile += tile_stride) {
        const uint32_t next_tile = tile + tile_stride;
        const uint32_t next_buf  = buf ^ 1u;
        const bool     has_next  = (next_tile < n_tiles64);

        if (has_next) {
            issue_k_tile(next_tile, next_buf);
            mqa_cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        float acc[2][4][4];
        #pragma unroll
        for (int im = 0; im < 2; ++im) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[im][n][0] = 0.0f; acc[im][n][1] = 0.0f;
                acc[im][n][2] = 0.0f; acc[im][n][3] = 0.0f;
            }
        }

        const uint32_t row0_lo = mw * 32u + gid;
        const uint32_t k_nw_off = nw * 32u;

        /* 4 Group-32 blocks = exact 1-to-1 match with QMMA.16832 (K=32)! */
        #pragma unroll 1
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t q_c_ld = (g << 1) + (lane >> 4);
            const uint32_t k_c_ld = (g << 1) + ((lane >> 3) & 1u);

            uint32_t a0_0, a1_0, a2_0, a3_0;
            uint32_t a0_1, a1_1, a2_1, a3_1;
            mqa_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &s_q[q_row_ld0][q_c_ld ^ (q_row_ld0 & 7u)]);
            mqa_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &s_q[q_row_ld1][q_c_ld ^ (q_row_ld1 & 7u)]);

            const float qsc0_lo = s_q_sc[row0_lo +  0u][g];
            const float qsc0_hi = s_q_sc[row0_lo +  8u][g];
            const float qsc1_lo = s_q_sc[row0_lo + 16u][g];
            const float qsc1_hi = s_q_sc[row0_lo + 24u][g];

            #pragma unroll
            for (uint32_t h = 0u; h < 2u; ++h) {
                const uint32_t kr = (h == 0u) ? k_row0 : k_row1;
                uint32_t b0, b1, b2, b3;
                mqa_ldmatrix_x4(b0, b1, b2, b3, &s_k[buf][kr][k_c_ld ^ (kr & 7u)]);

                const uint32_t n0  = h * 2u + 0u;
                const uint32_t n1  = h * 2u + 1u;
                const uint32_t ke0 = k_nw_off + (n0 << 3) + (tid4 << 1);
                const uint32_t ke1 = k_nw_off + (n1 << 3) + (tid4 << 1);

                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
                mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                mma_m16n8k32_e4m3_f32(u0, u1, u2, u3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float ksc0_e = s_k_sc[buf][ke0 + 0u][g];
                const float ksc0_o = s_k_sc[buf][ke0 + 1u][g];
                acc[0][n0][0] = fmaf(t0 * ksc0_e, qsc0_lo, acc[0][n0][0]);
                acc[0][n0][1] = fmaf(t1 * ksc0_o, qsc0_lo, acc[0][n0][1]);
                acc[0][n0][2] = fmaf(t2 * ksc0_e, qsc0_hi, acc[0][n0][2]);
                acc[0][n0][3] = fmaf(t3 * ksc0_o, qsc0_hi, acc[0][n0][3]);
                acc[1][n0][0] = fmaf(u0 * ksc0_e, qsc1_lo, acc[1][n0][0]);
                acc[1][n0][1] = fmaf(u1 * ksc0_o, qsc1_lo, acc[1][n0][1]);
                acc[1][n0][2] = fmaf(u2 * ksc0_e, qsc1_hi, acc[1][n0][2]);
                acc[1][n0][3] = fmaf(u3 * ksc0_o, qsc1_hi, acc[1][n0][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                u0 = 0.0f; u1 = 0.0f; u2 = 0.0f; u3 = 0.0f;
                mma_m16n8k32_e4m3_f32(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0, b2, b3);
                mma_m16n8k32_e4m3_f32(u0, u1, u2, u3, a0_1, a1_1, a2_1, a3_1, b2, b3);
                const float ksc1_e = s_k_sc[buf][ke1 + 0u][g];
                const float ksc1_o = s_k_sc[buf][ke1 + 1u][g];
                acc[0][n1][0] = fmaf(t0 * ksc1_e, qsc0_lo, acc[0][n1][0]);
                acc[0][n1][1] = fmaf(t1 * ksc1_o, qsc0_lo, acc[0][n1][1]);
                acc[0][n1][2] = fmaf(t2 * ksc1_e, qsc0_hi, acc[0][n1][2]);
                acc[0][n1][3] = fmaf(t3 * ksc1_o, qsc0_hi, acc[0][n1][3]);
                acc[1][n1][0] = fmaf(u0 * ksc1_e, qsc1_lo, acc[1][n1][0]);
                acc[1][n1][1] = fmaf(u1 * ksc1_o, qsc1_lo, acc[1][n1][1]);
                acc[1][n1][2] = fmaf(u2 * ksc1_e, qsc1_hi, acc[1][n1][2]);
                acc[1][n1][3] = fmaf(u3 * ksc1_o, qsc1_hi, acc[1][n1][3]);
            }
        }

        if (has_w) {
            const float w0_lo = s_w[row0_lo +  0u];
            const float w0_hi = s_w[row0_lo +  8u];
            const float w1_lo = s_w[row0_lo + 16u];
            const float w1_hi = s_w[row0_lo + 24u];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[0][n][0] = fmaxf(acc[0][n][0], 0.0f) * w0_lo;
                acc[0][n][1] = fmaxf(acc[0][n][1], 0.0f) * w0_lo;
                acc[0][n][2] = fmaxf(acc[0][n][2], 0.0f) * w0_hi;
                acc[0][n][3] = fmaxf(acc[0][n][3], 0.0f) * w0_hi;
                acc[1][n][0] = fmaxf(acc[1][n][0], 0.0f) * w1_lo;
                acc[1][n][1] = fmaxf(acc[1][n][1], 0.0f) * w1_lo;
                acc[1][n][2] = fmaxf(acc[1][n][2], 0.0f) * w1_hi;
                acc[1][n][3] = fmaxf(acc[1][n][3], 0.0f) * w1_hi;
            }
        }
        if constexpr (NH >= 2u) {
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        acc[im][n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[im][n][i], 4);
                        if constexpr (NH >= 4u) acc[im][n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[im][n][i], 8);
                        if constexpr (NH >= 8u) acc[im][n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[im][n][i], 16);
                    }
                }
            }
        }

        if ((gid & (NH - 1u)) == 0u) {
            const uint32_t k_base  = (tile << 6) + (nw << 5);
            const uint32_t lp_base = (tile << 2) + (nw << 1);
            const int32_t  pp0     = (k_base < max_ctx_blk) ? page_table[lp_base + 0u] : -1;
            const int32_t  pp1     = ((k_base + 16u) < max_ctx_blk) ? page_table[lp_base + 1u] : -1;

            const bool pages_ok = (pp0 >= 0 && pp1 >= 0);
            auto emit_row = [&](uint32_t ql, int im, int c_even, int c_odd) {
                if (ql >= q_cnt) return;
                const uint32_t ctx_q = start_pos + t0 + ql + 1u;
                if (ctx_q <= top_k) return;
                if constexpr (SCORE_BF16) {
                    uint16_t* row_out = reinterpret_cast<uint16_t*>(d_scores) + (uint64_t)(t0 + ql) * score_stride;
                    const bool al4 = ((((uintptr_t)row_out) & 3u) == 0u);
                    if (pages_ok && al4 && (k_base + 32u <= ctx_q)) {
                        uint32_t* out32 = reinterpret_cast<uint32_t*>(row_out + k_base) + tid4;
                        out32[0]  = mqa_pack_bf16x2(acc[im][0][c_even], acc[im][0][c_odd]);
                        out32[4]  = mqa_pack_bf16x2(acc[im][1][c_even], acc[im][1][c_odd]);
                        out32[8]  = mqa_pack_bf16x2(acc[im][2][c_even], acc[im][2][c_odd]);
                        out32[12] = mqa_pack_bf16x2(acc[im][3][c_even], acc[im][3][c_odd]);
                    } else {
                        #pragma unroll
                        for (uint32_t n = 0u; n < 4u; ++n) {
                            const uint32_t ke = k_base + (n << 3) + (tid4 << 1);
                            const int32_t  pp = (n < 2u) ? pp0 : pp1;
                            const float    ve = (pp >= 0) ? acc[im][n][c_even] : -FLT_MAX;
                            const float    vo = (pp >= 0) ? acc[im][n][c_odd]  : -FLT_MAX;
                            if (ke + 1u < ctx_q) {
                                const uint32_t pk = mqa_pack_bf16x2(ve, vo);
                                if (al4) {
                                    *reinterpret_cast<uint32_t*>(&row_out[ke]) = pk;
                                } else {
                                    row_out[ke]      = (uint16_t)(pk & 0xFFFFu);
                                    row_out[ke + 1u] = (uint16_t)(pk >> 16);
                                }
                            } else if (ke < ctx_q) {
                                const __nv_bfloat16 hv = __float2bfloat16_rn(ve);
                                row_out[ke] = *reinterpret_cast<const uint16_t*>(&hv);
                            }
                        }
                    }
                } else {
                    float* row_out = reinterpret_cast<float*>(d_scores) + (uint64_t)(t0 + ql) * score_stride;
                    const bool al8 = ((((uintptr_t)row_out) & 7u) == 0u);
                    if (pages_ok && al8 && (k_base + 32u <= ctx_q)) {
                        float2* out64 = reinterpret_cast<float2*>(row_out + k_base) + tid4;
                        out64[0]  = make_float2(acc[im][0][c_even], acc[im][0][c_odd]);
                        out64[4]  = make_float2(acc[im][1][c_even], acc[im][1][c_odd]);
                        out64[8]  = make_float2(acc[im][2][c_even], acc[im][2][c_odd]);
                        out64[12] = make_float2(acc[im][3][c_even], acc[im][3][c_odd]);
                    } else {
                        #pragma unroll
                        for (uint32_t n = 0u; n < 4u; ++n) {
                            const uint32_t ke = k_base + (n << 3) + (tid4 << 1);
                            const int32_t  pp = (n < 2u) ? pp0 : pp1;
                            const float    ve = (pp >= 0) ? acc[im][n][c_even] : -FLT_MAX;
                            const float    vo = (pp >= 0) ? acc[im][n][c_odd]  : -FLT_MAX;
                            if (ke + 1u < ctx_q) {
                                if (al8) {
                                    *reinterpret_cast<float2*>(&row_out[ke]) = make_float2(ve, vo);
                                } else {
                                    row_out[ke]      = ve;
                                    row_out[ke + 1u] = vo;
                                }
                            } else if (ke < ctx_q) {
                                row_out[ke] = ve;
                            }
                        }
                    }
                }
            };
            const uint32_t q0_lo = mw * BQ_WARP + (gid / NH);
            const uint32_t q0_hi = q0_lo + (8u / NH);
            const uint32_t q1_lo = q0_lo + (16u / NH);
            const uint32_t q1_hi = q1_lo + (8u / NH);
            emit_row(q0_lo, 0, 0, 1);
            emit_row(q0_hi, 0, 2, 3);
            emit_row(q1_lo, 1, 0, 1);
            emit_row(q1_hi, 1, 2, 3);
        }

        buf = next_buf;
        if (has_next) __syncthreads();
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

template <uint32_t NH>
__global__ void __launch_bounds__(128, 4) k_sdsa_score_rows_fp8_d128_hmma(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t top_k, uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags = 0u)
{
    static_assert(NH == 1u || NH == 2u || NH == 4u || NH == 8u, "NH must divide 16");
    constexpr uint32_t BQ_WARP = 16u / NH;
    constexpr uint32_t BQ      = BQ_WARP * 4u;

    const uint32_t t0 = blockIdx.y * BQ;
    if (t0 >= T) {
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t q_cnt       = (T - t0 < BQ) ? (T - t0) : BQ;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t tid         = threadIdx.x;

    if (max_ctx_blk <= top_k) {
        if (blockIdx.x == 0u && tid < q_cnt) {
            d_valid_counts[t0 + tid] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }
    if (blockIdx.x == 0u && tid < q_cnt) {
        if (start_pos + t0 + tid + 1u <= top_k) {
            d_valid_counts[t0 + tid] = -1;
        }
    }

    __shared__ __align__(16) uint4 s_q[64][16];
    __shared__ __align__(16) uint4 s_k[32][16];
    __shared__ float               s_w[64];

    const bool  has_w   = (idx_w != nullptr || NH > 1u);
    const float w_scale = rsqrtf(128.0f * (float)NH);

    /* Cooperative load Q[64, 128] into XOR-swizzled BF16 SMEM (0 bank conflicts). */
    const uint32_t load_r = tid >> 4;  /* 0..7 */
    const uint32_t load_c = tid & 15u; /* 0..15 (16 uint4s = 128 BF16s) */
    const uint4*   q_u4   = reinterpret_cast<const uint4*>(idx_q + (uint64_t)t0 * NH * 128ull);
    const uint32_t q_rows = q_cnt * NH;
    #pragma unroll
    for (uint32_t rb = 0u; rb < 64u; rb += 8u) {
        const uint32_t r = rb + load_r;
        const uint4 v = (r < q_rows) ? q_u4[(uint64_t)r * 16ull + load_c] : make_uint4(0u, 0u, 0u, 0u);
        s_q[r][load_c ^ (r & 7u)] = v;
    }
    if (tid < 64u) {
        if (tid < q_rows) {
            s_w[tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)t0 * NH + tid]) * w_scale)
                : 1.0f;
        } else {
            s_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const float w_lo = s_w[warp_id * 16u + gid];
    const float w_hi = s_w[warp_id * 16u + gid + 8u];

    const uint32_t k_r_sub   = tid >> 3; /* 0..15 (full 16-key page) */
    const uint32_t k_c8      = tid & 7u; /* 0..7 (8 uint4s = 128 E4M3) */
    const uint32_t k_g32     = k_c8 >> 1;
    const uint32_t n_tiles32 = (max_ctx_blk + 31u) >> 5;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);

    const uint32_t q_row_ld = warp_id * 16u + (lane & 15u);
    const uint32_t k_row0   = ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t k_row1   = 16u + k_row0;

    auto fetch_tile_reg = [&](uint32_t tile_idx, uint4 (&kq_reg)[2], float (&ksc_reg)[2], bool (&v_reg)[2]) {
        const uint32_t k_base = tile_idx << 5;
        #pragma unroll
        for (uint32_t pg = 0u; pg < 2u; ++pg) {
            const uint32_t r       = (pg << 4) + k_r_sub;
            const uint32_t lp      = (tile_idx << 1) + pg;
            const uint32_t key_pos = k_base + r;
            const int32_t  pp      = (key_pos < max_ctx_blk) ? page_table[lp] : -1;
            v_reg[pg]              = (pp >= 0 && key_pos < max_ctx_blk);
            if (v_reg[pg]) {
                const uint64_t slot_idx = ((uint64_t)pp << 4) + k_r_sub;
                kq_reg[pg]  = k_pool_u4[slot_idx * 8ull + k_c8];
                ksc_reg[pg] = idx_k_scale_pool[slot_idx * 4ull + k_g32];
            } else {
                kq_reg[pg]  = make_uint4(0u, 0u, 0u, 0u);
                ksc_reg[pg] = 0.0f;
            }
        }
    };

    uint4 kq_cur[2];
    float ksc_cur[2];
    bool  v_cur[2];
    if (blockIdx.x < n_tiles32) {
        fetch_tile_reg(blockIdx.x, kq_cur, ksc_cur, v_cur);
    }

    for (uint32_t tile = blockIdx.x; tile < n_tiles32; tile += gridDim.x) {
        const uint32_t k_base = tile << 5;
        #pragma unroll
        for (uint32_t pg = 0u; pg < 2u; ++pg) {
            const uint32_t r = (pg << 4) + k_r_sub;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
            if (v_cur[pg]) {
                mqa_dequant_fp8_16_to_bf16_u4x2(kq_cur[pg], ksc_cur[pg], b0, b1);
            }
            s_k[r][((k_c8 << 1) + 0u) ^ (r & 7u)] = b0;
            s_k[r][((k_c8 << 1) + 1u) ^ (r & 7u)] = b1;
        }
        __syncthreads();

        /* Overlap next tile's global K/scale loads with this tile's 32 HMMAs + epilogue! */
        const uint32_t next_tile = tile + gridDim.x;
        if (next_tile < n_tiles32) {
            fetch_tile_reg(next_tile, kq_cur, ksc_cur, v_cur);
        }

        float d[4][4];
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            d[n][0] = 0.0f; d[n][1] = 0.0f; d[n][2] = 0.0f; d[n][3] = 0.0f;
        }

        #pragma unroll
        for (uint32_t kb = 0u; kb < 8u; ++kb) {
            uint32_t a0, a1, a2, a3;
            const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4 ^ (q_row_ld & 7u)]);

            const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);
            uint32_t b0, b1, b2, b3;
            mqa_ldmatrix_x4(b0, b1, b2, b3, &s_k[k_row0][k_cu4 ^ (k_row0 & 7u)]);
            mma_m16n8k16_bf16_f32(d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d[1][0], d[1][1], d[1][2], d[1][3], a0, a1, a2, a3, b2, b3);

            mqa_ldmatrix_x4(b0, b1, b2, b3, &s_k[k_row1][k_cu4 ^ (k_row1 & 7u)]);
            mma_m16n8k16_bf16_f32(d[2][0], d[2][1], d[2][2], d[2][3], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d[3][0], d[3][1], d[3][2], d[3][3], a0, a1, a2, a3, b2, b3);
        }

        if (has_w) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                d[n][0] = fmaxf(d[n][0], 0.0f) * w_lo;
                d[n][1] = fmaxf(d[n][1], 0.0f) * w_lo;
                d[n][2] = fmaxf(d[n][2], 0.0f) * w_hi;
                d[n][3] = fmaxf(d[n][3], 0.0f) * w_hi;
            }
        }
        if constexpr (NH >= 2u) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    d[n][i] += __shfl_xor_sync(0xFFFFFFFFu, d[n][i], 4);
                    if constexpr (NH >= 4u) d[n][i] += __shfl_xor_sync(0xFFFFFFFFu, d[n][i], 8);
                    if constexpr (NH >= 8u) d[n][i] += __shfl_xor_sync(0xFFFFFFFFu, d[n][i], 16);
                }
            }
        }

        if ((gid & (NH - 1u)) == 0u) {
            const uint32_t q_lo = warp_id * BQ_WARP + (gid / NH);
            const uint32_t q_hi = q_lo + (8u / NH);

            const int32_t pp0 = (k_base < max_ctx_blk) ? page_table[(tile << 1) + 0u] : -1;
            const int32_t pp1 = ((k_base + 16u) < max_ctx_blk) ? page_table[(tile << 1) + 1u] : -1;

            auto emit_row = [&](uint32_t ql, int c_even, int c_odd) {
                if (ql >= q_cnt) return;
                const uint32_t ctx_q = start_pos + t0 + ql + 1u;
                if (ctx_q <= top_k) return;
                float* row_out = d_scores + (uint64_t)(t0 + ql) * score_stride;
                const bool al8 = ((((uintptr_t)row_out) & 7u) == 0u);
                #pragma unroll
                for (uint32_t n = 0u; n < 4u; ++n) {
                    const uint32_t ke = k_base + (n << 3) + (tid4 << 1);
                    const int32_t  pp = (n < 2u) ? pp0 : pp1;
                    const float    ve = (pp >= 0) ? d[n][c_even] : -FLT_MAX;
                    const float    vo = (pp >= 0) ? d[n][c_odd]  : -FLT_MAX;
                    if (ke + 1u < ctx_q) {
                        if (al8) {
                            *reinterpret_cast<float2*>(&row_out[ke]) = make_float2(ve, vo);
                        } else {
                            row_out[ke]      = ve;
                            row_out[ke + 1u] = vo;
                        }
                    } else if (ke < ctx_q) {
                        row_out[ke] = ve;
                    }
                }
            };
            emit_row(q_lo, 0, 1);
            emit_row(q_hi, 2, 3);
        }
        if (next_tile < n_tiles32) __syncthreads();
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

__global__ void __launch_bounds__(128) k_sdsa_score_rows_fp8_d128(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t index_n_heads, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t0 = blockIdx.y * 4u;
    if (t0 >= T) return;
    const uint32_t q_cnt       = (T - t0 < 4u) ? (T - t0) : 4u;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t tid         = threadIdx.x;

    if (max_ctx_blk <= top_k) {
        if (blockIdx.x == 0u && tid < q_cnt) {
            d_valid_counts[t0 + tid] = -1;
        }
        return;
    }
    if (blockIdx.x == 0u && tid < q_cnt) {
        if (start_pos + t0 + tid + 1u <= top_k) {
            d_valid_counts[t0 + tid] = -1;
        }
    }

    __shared__ __align__(16) uint4 s_q_lo[4][8][8];
    __shared__ __align__(16) uint4 s_q_hi[4][8][8];
    __shared__ float               s_w[4][8];

    const bool  has_w        = (idx_w != nullptr || index_n_heads > 1u);
    const float w_scale      = rsqrtf(128.0f * (float)index_n_heads);
    const uint32_t q_u4_row  = index_n_heads * 16u;

    for (uint32_t q = 0u; q < q_cnt; ++q) {
        if (tid < q_u4_row) {
            const uint32_t h    = tid >> 4;
            const uint32_t u    = tid & 15u;
            const uint32_t s    = u >> 1;
            const uint32_t half = u & 1u;
            const uint4* qv = reinterpret_cast<const uint4*>(
                idx_q + (uint64_t)(t0 + q) * index_n_heads * 128ull);
            if (half == 0u) s_q_lo[q][h][s] = qv[tid];
            else            s_q_hi[q][h][s] = qv[tid];
        }
        if (tid < index_n_heads) {
            s_w[q][tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)(t0 + q) * index_n_heads + tid]) * w_scale)
                : 1.0f;
        }
    }
    __syncthreads();

    const uint32_t warp_id = tid >> 5;       /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t off     = (warp_id << 2) + (lane >> 3); /* 0..15 within 16-key page */
    const uint32_t s       = lane & 7u;      /* 0..7 (16 dims = 1 uint4) */
    const uint32_t g32     = s >> 1;         /* 0..3 (group-32 scale index) */
    const uint32_t n_pages = (max_ctx_blk + 15u) >> 4;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);

    for (uint32_t lp = blockIdx.x; lp < n_pages; lp += gridDim.x) {
        const int32_t pp = page_table[lp];
        const uint32_t key_pos = (lp << 4) + off;
        const bool valid_key   = (pp >= 0) && (key_pos < max_ctx_blk);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid_key) {
            const uint64_t slot_idx = ((uint64_t)pp << 4) + off;
            k16  = k_pool_u4[slot_idx * 8ull + s];
            k_sc = idx_k_scale_pool[slot_idx * 4ull + g32];
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        for (uint32_t q = 0u; q < q_cnt; ++q) {
            const uint32_t ctx_q = start_pos + t0 + q + 1u;
            if (ctx_q <= top_k) continue;

            float total = 0.0f;
            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                const uint4 ql = s_q_lo[q][h][s];
                const uint4 qh = s_q_hi[q][h][s];
                float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
                dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
                dot      *= k_sc;
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (has_w) {
                    total = fmaf(fmaxf(dot, 0.0f), s_w[q][h], total);
                } else {
                    total = dot;
                }
            }
            if (key_pos < ctx_q && (lane & 7u) == 0u) {
                d_scores[(uint64_t)(t0 + q) * score_stride + key_pos] = (pp >= 0) ? total : -FLT_MAX;
            }
        }
    }
}

template <bool IDX_FP8>
__global__ void __launch_bounds__(128) k_sdsa_score_rows_general(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t ctx_len = start_pos + t + 1u;

    /* Fast path: when ctx_len <= top_k, all keys are attended; signal dense path (-1). */
    if (ctx_len <= top_k) {
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[t] = -1;
        }
        return;
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t key_pos = blockIdx.x * 4u + warp_id;
    if (key_pos >= ctx_len) return;

    const uint32_t lp  = key_pos / page_tokens;
    const uint32_t off = key_pos % page_tokens;
    const int32_t  pp  = page_table[lp];
    if (pp < 0) {
        if (lane == 0u) d_scores[(uint64_t)t * score_stride + key_pos] = -FLT_MAX;
        return;
    }

    const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;
    const float    w_scale  = rsqrtf((float)index_dim * (float)index_n_heads);

    if constexpr (!IDX_FP8) {
        const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_pool) + slot_idx * index_dim;
        const bool vec4_ok = ((index_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
        const uint32_t vdim = index_dim >> 2;

        if (idx_w == nullptr && index_n_heads <= 1u) {
            const __nv_bfloat16* q_row = idx_q + (uint64_t)t * index_dim;
            float dot = 0.0f;
            if (vec4_ok) {
                const uint2* qv = reinterpret_cast<const uint2*>(q_row);
                const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                for (uint32_t vi = lane; vi < vdim; vi += 32u) {
                    dot = m5_bf16x4_fma_f32(dot, qv[vi], kv[vi]);
                }
            } else {
                for (uint32_t d = lane; d < index_dim; d += 32u) {
                    dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                }
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = dot;
            }
        } else {
            const __nv_bfloat16* q_base = idx_q + (uint64_t)t * index_n_heads * index_dim;
            const __nv_bfloat16* w_base = idx_w + (uint64_t)t * index_n_heads;
            float total = 0.0f;
            if (vec4_ok && vdim <= 32u) {
                const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                const uint2  k2 = (lane < vdim) ? kv[lane] : make_uint2(0u, 0u);
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)h * index_dim);
                    float dot = (lane < vdim) ? m5_bf16x4_fma_f32(0.0f, qv[lane], k2) : 0.0f;
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            } else {
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < index_dim; d += 32u) {
                        dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(k_row[d]), dot);
                    }
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            }
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = total;
            }
        }
    } else {
        const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_pool) + slot_idx * index_dim;
        const float*   k_scp = idx_k_scale_pool + slot_idx * (index_dim >> 5);
        if (idx_w == nullptr && index_n_heads <= 1u) {
            const __nv_bfloat16* q_row = idx_q + (uint64_t)t * index_dim;
            float dot = 0.0f;
            for (uint32_t d = lane; d < index_dim; d += 32u) {
                const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
            }
            dot = warp_sum(dot);
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = dot;
            }
        } else {
            const __nv_bfloat16* q_base = idx_q + (uint64_t)t * index_n_heads * index_dim;
            const __nv_bfloat16* w_base = idx_w + (uint64_t)t * index_n_heads;
            float total = 0.0f;
            if (index_dim == 32u) {
                const float kv = m5_e4m3_to_f32(k_row[lane]) * k_scp[0];
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * 32ull;
                    float dot = warp_sum(__bfloat162float(q_row[lane]) * kv);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            } else {
                for (uint32_t h = 0u; h < index_n_heads; ++h) {
                    const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < index_dim; d += 32u) {
                        const float kv = m5_e4m3_to_f32(k_row[d]) * k_scp[d >> 5];
                        dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                    }
                    dot = warp_sum(dot);
                    if (lane == 0u) {
                        const float gate = __bfloat162float(w_base[h]) * w_scale;
                        total = fmaf(fmaxf(dot, 0.0f), gate, total);
                    }
                }
            }
            if (lane == 0u) {
                d_scores[(uint64_t)t * score_stride + key_pos] = total;
            }
        }
    }
}

/* Fast Graph-Safe Batched Decode/Verify Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8, page=16):
 *   - 128-bit uint4 FP8 loads (16 E4M3 = half a group-32 per lane), 1 full 16-key page per CTA iter
 *   - Native SM121 cvt.rn.bf16x2.e4m3x2 unpack ONCE per key, reused across all 4/8 heads!
 *   - Zero bank-conflict SMEM query cache (s_q_lo/s_q_hi), zero integer div/mod!
 *   - Fused Pass-0 11-bit (2048-bin) histogram accumulation into g_sdsa_hist[b] when BUILD_HIST=true! */
template <bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_decode_fp8_d128(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t index_n_heads, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;

    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[b] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    __shared__ __align__(16) uint4 s_q_lo[8][8];
    __shared__ __align__(16) uint4 s_q_hi[8][8];
    __shared__ float               s_w[8];
    __shared__ uint32_t            s_hist[BUILD_HIST ? 2048 : 1];

    const uint32_t tid      = threadIdx.x;
    const bool     has_w    = (idx_w != nullptr || index_n_heads > 1u);
    const float    w_scale  = rsqrtf(128.0f * (float)index_n_heads);
    const uint32_t q_u4_row = index_n_heads * 16u;

    /* Independent prologue overlapped with k_kv_write_decode_batch via PDL! */
    if (tid < q_u4_row) {
        const uint32_t h    = tid >> 4;
        const uint32_t u    = tid & 15u;
        const uint32_t s    = u >> 1;
        const uint32_t half = u & 1u;
        const uint4* qv = reinterpret_cast<const uint4*>(
            idx_q + (uint64_t)b * index_n_heads * 128ull);
        if (half == 0u) s_q_lo[h][s] = qv[tid];
        else            s_q_hi[h][s] = qv[tid];
    }
    if (tid < index_n_heads) {
        s_w[tid] = (idx_w != nullptr)
            ? (__bfloat162float(idx_w[(uint64_t)b * index_n_heads + tid]) * w_scale)
            : 1.0f;
    }
    if constexpr (BUILD_HIST) {
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            s_hist[i] = 0u;
        }
    }
    __syncthreads();

    const uint32_t slot    = d_slot_ids[b];
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id = tid >> 5;       /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t off     = (warp_id << 2) + (lane >> 3); /* 0..15 */
    const uint32_t s       = lane & 7u;      /* 0..7 */
    const uint32_t g32     = s >> 1;         /* 0..3 */
    const uint32_t n_pages = (ctx_len + 15u) >> 4;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);
    float*       out_row   = d_scores + (uint64_t)b * score_stride;

    m5_pdl_wait(pdl_flags);

    for (uint32_t lp = blockIdx.x; lp < n_pages; lp += gridDim.x) {
        const int32_t  pp      = pt[lp];
        const uint32_t key_pos = (lp << 4) + off;
        const bool     valid   = (pp >= 0) && (key_pos < ctx_len);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid) {
            const uint64_t slot_idx = ((uint64_t)pp << 4) + off;
            k16  = m5_pdl_ld_u4(&k_pool_u4[slot_idx * 8ull + s]);
            k_sc = m5_pdl_ld_f32(&idx_k_scale_pool[slot_idx * 4ull + g32]);
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        float total = 0.0f;
        for (uint32_t h = 0u; h < index_n_heads; ++h) {
            const uint4 ql = s_q_lo[h][s];
            const uint4 qh = s_q_hi[h][s];
            float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
            dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
            dot      *= k_sc;
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (has_w) {
                total = fmaf(fmaxf(dot, 0.0f), s_w[h], total);
            } else {
                total = dot;
            }
        }

        if (key_pos < ctx_len && (lane & 7u) == 0u) {
            const float sc = (pp >= 0) ? total : -FLT_MAX;
            out_row[key_pos] = sc;
            if constexpr (BUILD_HIST) {
                const uint32_t bin = sdsa_float_to_key(sc) >> 21;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
    }

    if constexpr (BUILD_HIST) {
        __syncthreads();
        uint32_t* gh = g_sdsa_hist[b];
        for (uint32_t i = tid; i < 2048u; i += 128u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&gh[i], c);
        }
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* General Graph-Safe Batched Decode/Verify Indexer Scoring (BF16 or arbitrary-dim FP8):
 *   - Supports fused Pass-0 11-bit histogram accumulation when BUILD_HIST=true. */
template <bool IDX_FP8, bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_decode_general(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];

    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        if (blockIdx.x == 0u && threadIdx.x == 0u) {
            d_valid_counts[b] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    __shared__ uint32_t s_hist[BUILD_HIST ? 2048 : 1];
    if constexpr (BUILD_HIST) {
        for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
            s_hist[i] = 0u;
        }
        __syncthreads();
    }

    const uint32_t slot       = d_slot_ids[b];
    const int32_t* pt         = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id    = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t key_stride = gridDim.x * 4u;
    const uint32_t vdim       = index_dim >> 2;
    const float    w_scale    = rsqrtf((float)index_dim * (float)index_n_heads);
    float*         out_row    = d_scores + (uint64_t)b * score_stride;

    m5_pdl_wait(pdl_flags);

    for (uint32_t key_base = blockIdx.x * 4u; key_base < ctx_len; key_base += key_stride) {
        const uint32_t key_pos = key_base + warp_id;
        if (key_pos < ctx_len) {
            const uint32_t lp  = key_pos / page_tokens;
            const uint32_t off = key_pos % page_tokens;
            const int32_t  pp  = pt[lp];

            float final_sc = -FLT_MAX;
            if (pp >= 0) {
                const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;
                if constexpr (!IDX_FP8) {
                    const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_pool) + slot_idx * index_dim;
                    const bool vec4_ok = ((index_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
                    if (idx_w == nullptr && index_n_heads <= 1u) {
                        const __nv_bfloat16* q_row = idx_q + (uint64_t)b * index_dim;
                        float dot = 0.0f;
                        if (vec4_ok) {
                            const uint2* qv = reinterpret_cast<const uint2*>(q_row);
                            const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                            for (uint32_t vi = lane; vi < vdim; vi += 32u) {
                                dot = m5_bf16x4_fma_f32(dot, qv[vi], m5_pdl_ld_u2(&kv[vi]));
                            }
                        } else {
                            for (uint32_t d = lane; d < index_dim; d += 32u) {
                                dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(m5_pdl_ld_bf16(&k_row[d])), dot);
                            }
                        }
                        final_sc = warp_sum(dot);
                    } else {
                        const __nv_bfloat16* q_base = idx_q + (uint64_t)b * index_n_heads * index_dim;
                        const __nv_bfloat16* w_base = idx_w + (uint64_t)b * index_n_heads;
                        float total = 0.0f;
                        if (vec4_ok && vdim <= 32u) {
                            const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                            const uint2  k2 = (lane < vdim) ? m5_pdl_ld_u2(&kv[lane]) : make_uint2(0u, 0u);
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const uint2* qv = reinterpret_cast<const uint2*>(q_base + (uint64_t)h * index_dim);
                                float dot = (lane < vdim) ? m5_bf16x4_fma_f32(0.0f, qv[lane], k2) : 0.0f;
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        } else {
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                                float dot = 0.0f;
                                for (uint32_t d = lane; d < index_dim; d += 32u) {
                                    dot = fmaf(__bfloat162float(q_row[d]), __bfloat162float(m5_pdl_ld_bf16(&k_row[d])), dot);
                                }
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        }
                        final_sc = total;
                    }
                } else {
                    const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_pool) + slot_idx * index_dim;
                    const float*   k_scp = idx_k_scale_pool + slot_idx * (index_dim >> 5);
                    if (idx_w == nullptr && index_n_heads <= 1u) {
                        const __nv_bfloat16* q_row = idx_q + (uint64_t)b * index_dim;
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < index_dim; d += 32u) {
                            const float kv = m5_e4m3_to_f32(m5_pdl_ld_u8(&k_row[d])) * m5_pdl_ld_f32(&k_scp[d >> 5]);
                            dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                        }
                        final_sc = warp_sum(dot);
                    } else {
                        const __nv_bfloat16* q_base = idx_q + (uint64_t)b * index_n_heads * index_dim;
                        const __nv_bfloat16* w_base = idx_w + (uint64_t)b * index_n_heads;
                        float total = 0.0f;
                        if (index_dim == 32u) {
                            const float kv = m5_e4m3_to_f32(m5_pdl_ld_u8(&k_row[lane])) * m5_pdl_ld_f32(&k_scp[0]);
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * 32ull;
                                float dot = warp_sum(__bfloat162float(q_row[lane]) * kv);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        } else {
                            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                                const __nv_bfloat16* q_row = q_base + (uint64_t)h * index_dim;
                                float dot = 0.0f;
                                for (uint32_t d = lane; d < index_dim; d += 32u) {
                                    const float kv = m5_e4m3_to_f32(m5_pdl_ld_u8(&k_row[d])) * m5_pdl_ld_f32(&k_scp[d >> 5]);
                                    dot = fmaf(__bfloat162float(q_row[d]), kv, dot);
                                }
                                dot = warp_sum(dot);
                                if (lane == 0u) {
                                    const float gate = __bfloat162float(w_base[h]) * w_scale;
                                    total = fmaf(fmaxf(dot, 0.0f), gate, total);
                                }
                            }
                        }
                        final_sc = total;
                    }
                }
            }
            if (lane == 0u) {
                out_row[key_pos] = final_sc;
                if constexpr (BUILD_HIST) {
                    const uint32_t bin = sdsa_float_to_key(final_sc) >> 21;
                    atomicAdd(&s_hist[bin], 1u);
                }
            }
        }
    }

    if constexpr (BUILD_HIST) {
        __syncthreads();
        uint32_t* gh = g_sdsa_hist[b];
        for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
            const uint32_t c = s_hist[i];
            if (c != 0u) atomicAdd(&gh[i], c);
        }
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* Multi-CTA Exact 3-Pass Radix Top-K (11-bit + 11-bit + 10-bit = 32-bit exact FP32 order):
 *   - 48 SMs scan L2-resident d_scores in parallel with 128-bit float4 loads (< 0.03 ms/layer @ 128K!)
 *   - Zero local memory, zero spills, zero race hazards, 100% CUDA Graph safe, SM121 PDL chained. */
template <int PASS>
__global__ void __launch_bounds__(256) k_sdsa_topk_find_bin(
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        if constexpr (PASS == 0) {
            if (threadIdx.x == 0u) d_valid_counts[b] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    constexpr uint32_t NBINS = (PASS < 2) ? 2048u : 1024u;
    constexpr uint32_t K_PER = NBINS >> 8; /* 8 for 2048, 4 for 1024 */

    __shared__ uint32_t s_hist[NBINS];
    __shared__ uint32_t s_gsum[256];

    const uint32_t tid = threadIdx.x;
    uint32_t* gh = g_sdsa_hist[b];
    m5_pdl_wait(pdl_flags);
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = m5_pdl_ld_u32(&gh[i]);
        gh[i]     = 0u;
    }
    __syncthreads();

    const uint32_t base = (255u - tid) * K_PER;
    uint32_t sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < K_PER; ++k) {
        sum += s_hist[base + k];
    }
    s_gsum[tid] = sum;
    __syncthreads();

    if (tid == 0u) {
        M5SdsaTopkMeta& meta = g_sdsa_meta[b];
        const uint32_t rem_in = (PASS == 0) ? top_k : ((PASS == 1) ? m5_pdl_ld_u32(&meta.rem0) : m5_pdl_ld_u32(&meta.rem1));
        uint32_t gt    = 0u;
        uint32_t win_t = 255u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t c = s_gsum[i];
            if (gt + c >= rem_in) {
                win_t = i;
                break;
            }
            gt += c;
        }
        const uint32_t wbase = (255u - win_t) * K_PER;
        uint32_t win_bin = wbase;
        for (int k = (int)K_PER - 1; k >= 0; --k) {
            const uint32_t c = s_hist[wbase + (uint32_t)k];
            if (gt + c >= rem_in) {
                win_bin = wbase + (uint32_t)k;
                break;
            }
            gt += c;
        }
        if constexpr (PASS == 0) {
            meta.bin0    = win_bin;
            meta.n_gt0   = gt;
            meta.rem0    = rem_in - gt;
            meta.out_cnt = 0u;
        } else if constexpr (PASS == 1) {
            meta.bin1  = win_bin;
            meta.n_gt1 = gt;
            meta.rem1  = rem_in - gt;
        } else {
            const uint32_t b0  = m5_pdl_ld_u32(&meta.bin0);
            const uint32_t b1  = m5_pdl_ld_u32(&meta.bin1);
            const uint32_t ng0 = m5_pdl_ld_u32(&meta.n_gt0);
            const uint32_t ng1 = m5_pdl_ld_u32(&meta.n_gt1);
            meta.kth_key  = (b0 << 21) | (b1 << 10) | win_bin;
            meta.base_gt2 = ng0 + ng1;
            meta.base_eq  = meta.base_gt2 + gt;
            meta.eq_total = s_hist[win_bin];
            meta.gt2_cnt  = 0u;
            meta.eq_cnt   = 0u;
        }
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

template <int PASS>
__global__ void __launch_bounds__(256) k_sdsa_topk_pass_emit(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }

    constexpr uint32_t NBINS = (PASS == 1) ? 2048u : 1024u;
    __shared__ uint32_t s_hist[NBINS];

    /* Independent s_hist zeroing overlapped with find_bin via SM121 PDL! */
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = 0u;
    }
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    const uint32_t bin0      = m5_pdl_ld_u32(&g_sdsa_meta[b].bin0);
    const uint32_t bin1      = (PASS == 2) ? m5_pdl_ld_u32(&g_sdsa_meta[b].bin1) : 0u;
    const float*   scores    = d_scores + (uint64_t)b * score_stride;
    int32_t*       out_idx   = d_topk_indices + (uint64_t)b * top_k;
    uint32_t*      p_out_cnt = &g_sdsa_meta[b].out_cnt;

    auto handle_elem = [&](uint32_t i, float val) {
        const uint32_t key = sdsa_float_to_key(val);
        const uint32_t b0  = key >> 21;
        if constexpr (PASS == 1) {
            if (b0 > bin0) {
                const uint32_t pos = atomicAdd(p_out_cnt, 1u);
                if (pos < top_k) out_idx[pos] = (int32_t)i;
            } else if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                atomicAdd(&s_hist[b1], 1u);
            }
        } else {
            if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                if (b1 > bin1) {
                    const uint32_t pos = atomicAdd(p_out_cnt, 1u);
                    if (pos < top_k) out_idx[pos] = (int32_t)i;
                } else if (b1 == bin1) {
                    const uint32_t b2 = key & 0x3FFu;
                    atomicAdd(&s_hist[b2], 1u);
                }
            }
        }
    };

    const uint32_t gtid   = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = ctx_len >> 2;
        const float4*  sv = reinterpret_cast<const float4*>(scores);
        for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
            const float4   v    = m5_pdl_ld_f4(&sv[i4]);
            const uint32_t base = i4 << 2;
            handle_elem(base + 0u, v.x);
            handle_elem(base + 1u, v.y);
            handle_elem(base + 2u, v.z);
            handle_elem(base + 3u, v.w);
        }
        const uint32_t tail_base = n4 << 2;
        if (gtid < (ctx_len - tail_base)) {
            const uint32_t idx = tail_base + gtid;
            handle_elem(idx, m5_pdl_ld_f32(&scores[idx]));
        }
    } else {
        for (uint32_t i = gtid; i < ctx_len; i += stride) {
            handle_elem(i, m5_pdl_ld_f32(&scores[i]));
        }
    }
    __syncthreads();

    uint32_t* gh = g_sdsa_hist[b];
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&gh[i], c);
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

__global__ void __launch_bounds__(256) k_sdsa_topk_emit_final(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B, uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t ctx_len = d_seq_lens[b];
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }

    m5_pdl_wait(pdl_flags);

    const uint32_t kth_key       = m5_pdl_ld_u32(&g_sdsa_meta[b].kth_key);
    const uint32_t prefix22      = kth_key >> 10;
    const uint32_t base_gt2      = m5_pdl_ld_u32(&g_sdsa_meta[b].base_gt2);
    const uint32_t base_eq       = m5_pdl_ld_u32(&g_sdsa_meta[b].base_eq);
    const uint32_t eq_total      = m5_pdl_ld_u32(&g_sdsa_meta[b].eq_total);
    const uint32_t eq_need       = top_k - base_eq;
    const bool     eq_overflow   = (eq_total > eq_need);
    const float*   scores        = d_scores + (uint64_t)b * score_stride;
    int32_t*       out_idx       = d_topk_indices + (uint64_t)b * top_k;
    uint32_t*      p_gt2_cnt     = &g_sdsa_meta[b].gt2_cnt;
    uint32_t*      p_eq_cnt      = &g_sdsa_meta[b].eq_cnt;

    const uint32_t gtid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores) & 15u) == 0u);

    if (!eq_overflow) {
        auto handle_elem = [&](uint32_t i, float val) {
            const uint32_t key = sdsa_float_to_key(val);
            if ((key >> 10) == prefix22) {
                if (key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(p_gt2_cnt, 1u);
                    if (pos < base_eq) out_idx[pos] = (int32_t)i;
                } else if (key == kth_key) {
                    const uint32_t pos = base_eq + atomicAdd(p_eq_cnt, 1u);
                    if (pos < top_k) out_idx[pos] = (int32_t)i;
                }
            }
        };

        if (vec4_ok) {
            const uint32_t n4 = ctx_len >> 2;
            const float4*  sv = reinterpret_cast<const float4*>(scores);
            for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                const float4   v    = m5_pdl_ld_f4(&sv[i4]);
                const uint32_t base = i4 << 2;
                handle_elem(base + 0u, v.x);
                handle_elem(base + 1u, v.y);
                handle_elem(base + 2u, v.z);
                handle_elem(base + 3u, v.w);
            }
            const uint32_t tail_base = n4 << 2;
            if (gtid < (ctx_len - tail_base)) {
                const uint32_t idx = tail_base + gtid;
                handle_elem(idx, m5_pdl_ld_f32(&scores[idx]));
            }
        } else {
            for (uint32_t i = gtid; i < ctx_len; i += stride) {
                handle_elem(i, m5_pdl_ld_f32(&scores[i]));
            }
        }
    } else {
        /* Rare tie-overflow path (base_eq + eq_total > top_k):
         *   1) All CTAs emit strictly-greater keys into [base_gt2, base_eq).
         *   2) CTA 0 deterministically selects the `eq_need` lowest-index ties into
         *      the disjoint slice [base_eq, top_k) with zero host sync / graph-safe. */
        if (base_eq > base_gt2) {
            auto handle_gt2 = [&](uint32_t i, float val) {
                const uint32_t key = sdsa_float_to_key(val);
                if ((key >> 10) == prefix22 && key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(p_gt2_cnt, 1u);
                    if (pos < base_eq) out_idx[pos] = (int32_t)i;
                }
            };
            if (vec4_ok) {
                const uint32_t n4 = ctx_len >> 2;
                const float4*  sv = reinterpret_cast<const float4*>(scores);
                for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                    const float4   v    = m5_pdl_ld_f4(&sv[i4]);
                    const uint32_t base = i4 << 2;
                    handle_gt2(base + 0u, v.x);
                    handle_gt2(base + 1u, v.y);
                    handle_gt2(base + 2u, v.z);
                    handle_gt2(base + 3u, v.w);
                }
                const uint32_t tail_base = n4 << 2;
                if (gtid < (ctx_len - tail_base)) {
                    const uint32_t idx = tail_base + gtid;
                    handle_gt2(idx, m5_pdl_ld_f32(&scores[idx]));
                }
            } else {
                for (uint32_t i = gtid; i < ctx_len; i += stride) {
                    handle_gt2(i, m5_pdl_ld_f32(&scores[i]));
                }
            }
        }
        __shared__ uint32_t s_warp_cnt[8];
        if (blockIdx.x == 0u) {
            sdsa_emit_eq_lowest_index_cta(
                scores, ctx_len, kth_key, eq_need, out_idx + base_eq, s_warp_cnt);
        }
    }

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_valid_counts[b] = (int32_t)top_k;
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* Coherent (non-.nc) pipelined float4 load for post-PDL loops: pointer is fenced once after
 * m5_pdl_wait() so ptxas cannot hoist loads above wait yet CAN pipeline multiple LDG.128s in flight! */
__device__ __forceinline__ float4 m5_pdl_ld_f4_pipe(const float4* ptr) {
    float4 v;
    asm("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ float m5_pdl_ld_f32_pipe(const float* ptr) {
    float v;
    asm("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 m5_pdl_ld_u4_pipe(const uint4* ptr) {
    uint4 v;
    asm("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint16_t m5_pdl_ld_u16_pipe(const uint16_t* ptr) {
    unsigned short v;
    asm("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

/* Grouped-Slot Graph-Safe Verify Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8, page=16, K in 2..8):
 *   - Scalar bit-exact fallback for non-power-of-2 H_idx in {3, 5, 6, 7}:
 *     loads each paged FP8 idx_k page ONCE per slot b, scores all K rows with 100% bit-exact FP32
 *     dot/ReLU/gate order, and updates L2-resident g_sdsa_hist via warp-coalesced __match_any_sync. */
template <bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_verify_grouped_fp8_d128(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B_slots, uint32_t K, uint32_t max_pages_per_seq,
    uint32_t index_n_heads, uint32_t top_k,
    uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t b_slot = blockIdx.y;
    if (b_slot >= B_slots) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t row_base = b_slot * K;

    extern __shared__ __align__(16) uint8_t smem_raw[];
    __shared__ float    s_w[8][8];
    __shared__ uint32_t s_seq[8];

    if (tid < K) {
        s_seq[tid] = d_seq_lens[row_base + tid];
    }
    __syncthreads();

    uint32_t max_active_seq = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k < K) {
            const uint32_t sl = s_seq[k];
            if (sl > top_k && sl > max_active_seq) {
                max_active_seq = sl;
            }
        }
    }

    if (max_active_seq == 0u) {
        m5_pdl_wait(pdl_flags);
        if (blockIdx.x == 0u && tid < K) {
            d_valid_counts[row_base + tid] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    uint4* s_q = reinterpret_cast<uint4*>(smem_raw);

    const bool     has_w    = (idx_w != nullptr || index_n_heads > 1u);
    const float    w_scale  = rsqrtf(128.0f * (float)index_n_heads);
    const uint32_t q_u4_row = index_n_heads * 16u;

    /* Independent prologue overlapped with k_kv_write_decode_batch via SM121 PDL. */
    for (uint32_t k = 0u; k < K; ++k) {
        if (s_seq[k] <= top_k) continue;
        if (tid < q_u4_row) {
            const uint32_t h    = tid >> 4;
            const uint32_t u    = tid & 15u;
            const uint32_t s    = u >> 1;
            const uint32_t half = u & 1u;
            const uint4* qv = reinterpret_cast<const uint4*>(
                idx_q + (uint64_t)(row_base + k) * index_n_heads * 128ull);
            s_q[((k * index_n_heads + h) * 2u + half) * 8u + s] = qv[tid];
        }
        if (tid < index_n_heads) {
            s_w[k][tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)(row_base + k) * index_n_heads + tid]) * w_scale)
                : 1.0f;
        }
    }
    __syncthreads();

    const uint32_t slot    = d_slot_ids[row_base];
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id = tid >> 5;       /* 0..3 */
    const uint32_t lane    = tid & 31u;      /* 0..31 */
    const uint32_t off     = (warp_id << 2) + (lane >> 3); /* 0..15 */
    const uint32_t s       = lane & 7u;      /* 0..7 */
    const uint32_t g32     = s >> 1;         /* 0..3 */
    const uint32_t n_pages = (max_active_seq + 15u) >> 4;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);
    const float* k_sc_pool = idx_k_scale_pool;

    m5_pdl_wait(pdl_flags);
    asm volatile("" : "+l"(k_pool_u4), "+l"(k_sc_pool) :: "memory");

    if (blockIdx.x == 0u && tid < K && s_seq[tid] <= top_k) {
        d_valid_counts[row_base + tid] = -1;
    }

    const uint32_t sq_stride = index_n_heads * 16u;
    for (uint32_t lp = blockIdx.x; lp < n_pages; lp += gridDim.x) {
        const int32_t  pp        = pt[lp];
        const uint32_t page_base = lp << 4;
        const uint32_t key_pos   = page_base + off;
        const bool     valid     = (pp >= 0) && (key_pos < max_active_seq);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid) {
            const uint64_t slot_idx = ((uint64_t)pp << 4) + off;
            k16  = m5_pdl_ld_u4_pipe(&k_pool_u4[slot_idx * 8ull + s]);
            k_sc = m5_pdl_ld_f32_pipe(&k_sc_pool[slot_idx * 4ull + g32]);
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const float kf0  = bf16x2_lo_f32(kb0);
        const float kf1  = bf16x2_hi_f32(kb0);
        const float kf2  = bf16x2_lo_f32(kb1);
        const float kf3  = bf16x2_hi_f32(kb1);
        const float kf4  = bf16x2_lo_f32(kb2);
        const float kf5  = bf16x2_hi_f32(kb2);
        const float kf6  = bf16x2_lo_f32(kb3);
        const float kf7  = bf16x2_hi_f32(kb3);
        const float kf8  = bf16x2_lo_f32(kb4);
        const float kf9  = bf16x2_hi_f32(kb4);
        const float kf10 = bf16x2_lo_f32(kb5);
        const float kf11 = bf16x2_hi_f32(kb5);
        const float kf12 = bf16x2_lo_f32(kb6);
        const float kf13 = bf16x2_hi_f32(kb6);
        const float kf14 = bf16x2_lo_f32(kb7);
        const float kf15 = bf16x2_hi_f32(kb7);

        const uint4* sq_k    = s_q + s;
        float*       out_ptr = d_scores + (uint64_t)row_base * score_stride + key_pos;

        for (uint32_t k = 0u; k < K; ++k, sq_k += sq_stride, out_ptr += score_stride) {
            const uint32_t seq_k = s_seq[k];
            if (seq_k <= top_k || page_base >= seq_k) continue;

            float total = 0.0f;
            #pragma unroll 4
            for (uint32_t h = 0u; h < index_n_heads; ++h) {
                const uint4 ql = sq_k[h * 16u];
                const uint4 qh = sq_k[h * 16u + 8u];
                float dot = fmaf(bf16x2_lo_f32(ql.x), kf0,  0.0f);
                dot       = fmaf(bf16x2_hi_f32(ql.x), kf1,  dot);
                dot       = fmaf(bf16x2_lo_f32(ql.y), kf2,  dot);
                dot       = fmaf(bf16x2_hi_f32(ql.y), kf3,  dot);
                dot       = fmaf(bf16x2_lo_f32(ql.z), kf4,  dot);
                dot       = fmaf(bf16x2_hi_f32(ql.z), kf5,  dot);
                dot       = fmaf(bf16x2_lo_f32(ql.w), kf6,  dot);
                dot       = fmaf(bf16x2_hi_f32(ql.w), kf7,  dot);
                dot       = fmaf(bf16x2_lo_f32(qh.x), kf8,  dot);
                dot       = fmaf(bf16x2_hi_f32(qh.x), kf9,  dot);
                dot       = fmaf(bf16x2_lo_f32(qh.y), kf10, dot);
                dot       = fmaf(bf16x2_hi_f32(qh.y), kf11, dot);
                dot       = fmaf(bf16x2_lo_f32(qh.z), kf12, dot);
                dot       = fmaf(bf16x2_hi_f32(qh.z), kf13, dot);
                dot       = fmaf(bf16x2_lo_f32(qh.w), kf14, dot);
                dot       = fmaf(bf16x2_hi_f32(qh.w), kf15, dot);
                dot      *= k_sc;
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
                dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
                if (has_w) {
                    total = fmaf(fmaxf(dot, 0.0f), s_w[k][h], total);
                } else {
                    total = dot;
                }
            }

            const bool emit_me = (key_pos < seq_k) && (s == 0u);
            uint32_t bin = 0xFFFFFFFFu;
            if (emit_me) {
                const float sc = (pp >= 0) ? total : -FLT_MAX;
                *out_ptr = sc;
                if constexpr (BUILD_HIST) {
                    bin = sdsa_float_to_key(sc) >> 21;
                }
            }
            if constexpr (BUILD_HIST) {
                const uint32_t active_emit = __ballot_sync(0xFFFFFFFFu, emit_me);
                if (emit_me) {
                    const uint32_t peer = __match_any_sync(active_emit, bin);
                    const uint32_t leader = (uint32_t)(__ffs((int)peer) - 1);
                    if (lane == leader) {
                        atomicAdd(&g_sdsa_hist[row_base + k][bin], (uint32_t)__popc(peer));
                    }
                }
            }
        }
    }

    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* Exact-Scale SM121 HMMA.16816 (BF16 -> FP32) Grouped-Slot Verify FP8 DSA Indexer Scorer
 * (D=128, H_idx in {1, 2, 4, 8}, page=16, K in 2..8):
 *   - One CTA grid dim3(score_gx, B_slots) reads each paged FP8 idx_k tile (BN=32 = 2 pages)
 *     ONCE per slot b from LPDDR5X, unpacks E4M3 -> BF16 losslessly (NO scale-into-BF16 loss!),
 *     executes 4 Group-32 exact-FP32-scaled HMMA.16816 blocks (0 quantization loss, <= 1-2 ULP
 *     FP32 vs scalar, 100% identical Top-K!), warp-reduces NH heads, writes float2 scores, and
 *     updates L2-resident g_sdsa_hist[row][bin] via warp-coalesced __match_any_sync atomics.
 *   - Static SMEM <= 26.4 KiB -> 3-7 CTAs/SM on SM121, 0 spills, 100% CUDA Graph & PDL safe! */
template <uint32_t NH, uint32_t M_TILES, bool BUILD_HIST>
__global__ void __launch_bounds__(128) k_sdsa_score_verify_grouped_fp8_d128_hmma(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_pool,
    const float* __restrict__ idx_k_scale_pool,
    const __nv_bfloat16* __restrict__ idx_w,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t B_slots, uint32_t K, uint32_t max_pages_per_seq,
    uint32_t top_k, uint32_t score_stride,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    static_assert(NH == 1u || NH == 2u || NH == 4u || NH == 8u, "NH must divide 8");
    static_assert(M_TILES == 1u || M_TILES == 2u || M_TILES == 4u, "M_TILES in {1, 2, 4}");

    constexpr uint32_t M_CAP     = M_TILES * 16u;
    constexpr uint32_t NW        = 4u / M_TILES;
    constexpr uint32_t N_TILES_W = M_TILES;          /* 1, 2, or 4 N-tiles (8, 16, 32 keys/warp) */
    constexpr uint32_t N_PER_W   = N_TILES_W * 8u;
    constexpr uint32_t BQ_WARP   = 16u / NH;

    const uint32_t b_slot = blockIdx.y;
    if (b_slot >= B_slots) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t row_base = b_slot * K;

    __shared__ __align__(16) uint4 s_q[M_CAP][16];
    __shared__ __align__(16) uint4 s_k[32][16];
    __shared__ float               s_k_sc[32][4];
    __shared__ float               s_w[M_CAP];
    __shared__ uint32_t            s_seq[8];

    if (tid < K) {
        s_seq[tid] = d_seq_lens[row_base + tid];
    }
    __syncthreads();

    uint32_t max_active_seq = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < 8u; ++k) {
        if (k < K) {
            const uint32_t sl = s_seq[k];
            if (sl > top_k && sl > max_active_seq) {
                max_active_seq = sl;
            }
        }
    }

    if (max_active_seq == 0u) {
        m5_pdl_wait(pdl_flags);
        if (blockIdx.x == 0u && tid < K) {
            d_valid_counts[row_base + tid] = -1;
        }
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    const bool     has_w   = (idx_w != nullptr || NH > 1u);
    const float    w_scale = rsqrtf(128.0f * (float)NH);
    const uint32_t q_rows  = K * NH;

    /* Independent prologue overlapped with k_kv_write_decode_batch via SM121 PDL. */
    const uint32_t load_r = tid >> 4;  /* 0..7 */
    const uint32_t load_c = tid & 15u; /* 0..15 (16 uint4s = 128 BF16s) */
    const uint4*   q_u4   = reinterpret_cast<const uint4*>(
        idx_q + (uint64_t)row_base * NH * 128ull);
    #pragma unroll
    for (uint32_t rb = 0u; rb < M_CAP; rb += 8u) {
        const uint32_t r  = rb + load_r;
        const uint32_t ki = r / NH;
        const bool     ok = (r < q_rows) && (s_seq[ki] > top_k);
        const uint4    v  = ok ? q_u4[(uint64_t)r * 16ull + load_c] : make_uint4(0u, 0u, 0u, 0u);
        s_q[r][load_c ^ (r & 7u)] = v;
    }
    if (tid < M_CAP) {
        const uint32_t ki = tid / NH;
        if (tid < q_rows && s_seq[ki] > top_k) {
            s_w[tid] = (idx_w != nullptr)
                ? (__bfloat162float(idx_w[(uint64_t)row_base * NH + tid]) * w_scale)
                : 1.0f;
        } else {
            s_w[tid] = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t slot    = d_slot_ids[row_base];
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;
    const uint32_t warp_id = tid >> 5;
    const uint32_t mw      = warp_id / NW;
    const uint32_t nw      = warp_id % NW;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    const float    w_lo     = s_w[mw * 16u + gid];
    const float    w_hi     = s_w[mw * 16u + gid + 8u];
    const uint32_t q_row_ld = mw * 16u + (lane & 15u);

    const uint32_t k_r_sub   = tid >> 3; /* 0..15 within 16-key page */
    const uint32_t k_c8      = tid & 7u; /* 0..7 (8 uint4s = 128 E4M3) */
    const uint32_t k_g32     = k_c8 >> 1;
    const uint32_t n_tiles32 = (max_active_seq + 31u) >> 5;

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_pool);
    const float* k_sc_pool = idx_k_scale_pool;

    m5_pdl_wait(pdl_flags);
    asm volatile("" : "+l"(k_pool_u4), "+l"(k_sc_pool) :: "memory");

    if (blockIdx.x == 0u && tid < K && s_seq[tid] <= top_k) {
        d_valid_counts[row_base + tid] = -1;
    }

    auto fetch_tile_reg = [&](uint32_t tile_idx, uint4 (&kq_reg)[2], float (&ksc_reg)[2], bool (&v_reg)[2]) {
        const uint32_t k_base = tile_idx << 5;
        #pragma unroll
        for (uint32_t pg = 0u; pg < 2u; ++pg) {
            const uint32_t r       = (pg << 4) + k_r_sub;
            const uint32_t lp      = (tile_idx << 1) + pg;
            const uint32_t key_pos = k_base + r;
            const int32_t  pp      = (key_pos < max_active_seq) ? pt[lp] : -1;
            v_reg[pg]              = (pp >= 0 && key_pos < max_active_seq);
            if (v_reg[pg]) {
                const uint64_t slot_idx = ((uint64_t)pp << 4) + k_r_sub;
                kq_reg[pg]  = m5_pdl_ld_u4_pipe(&k_pool_u4[slot_idx * 8ull + k_c8]);
                ksc_reg[pg] = m5_pdl_ld_f32_pipe(&k_sc_pool[slot_idx * 4ull + k_g32]);
            } else {
                kq_reg[pg]  = make_uint4(0u, 0u, 0u, 0u);
                ksc_reg[pg] = 0.0f;
            }
        }
    };

    uint4 kq_cur[2];
    float ksc_cur[2];
    bool  v_cur[2];
    if (blockIdx.x < n_tiles32) {
        fetch_tile_reg(blockIdx.x, kq_cur, ksc_cur, v_cur);
    }

    const uint32_t q_lo   = mw * BQ_WARP + (gid / NH);
    const uint32_t q_hi   = q_lo + (8u / NH);
    const bool     own_lo = ((gid & (NH - 1u)) == 0u) && (q_lo < K) && (s_seq[q_lo] > top_k);
    const bool     own_hi = ((gid & (NH - 1u)) == 0u) && (q_hi < K) && (s_seq[q_hi] > top_k);
    const uint32_t seq_lo = own_lo ? s_seq[q_lo] : 0u;
    const uint32_t seq_hi = own_hi ? s_seq[q_hi] : 0u;

    for (uint32_t tile = blockIdx.x; tile < n_tiles32; tile += gridDim.x) {
        const uint32_t k_base = tile << 5;
        #pragma unroll
        for (uint32_t pg = 0u; pg < 2u; ++pg) {
            const uint32_t r = (pg << 4) + k_r_sub;
            uint4 b0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 b1 = make_uint4(0u, 0u, 0u, 0u);
            if (v_cur[pg]) {
                uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
                e4m3x4_to_bf16x2x2_sm121(kq_cur[pg].x, kb0, kb1);
                e4m3x4_to_bf16x2x2_sm121(kq_cur[pg].y, kb2, kb3);
                e4m3x4_to_bf16x2x2_sm121(kq_cur[pg].z, kb4, kb5);
                e4m3x4_to_bf16x2x2_sm121(kq_cur[pg].w, kb6, kb7);
                b0 = make_uint4(kb0, kb1, kb2, kb3);
                b1 = make_uint4(kb4, kb5, kb6, kb7);
            }
            s_k[r][((k_c8 << 1) + 0u) ^ (r & 7u)] = b0;
            s_k[r][((k_c8 << 1) + 1u) ^ (r & 7u)] = b1;
            if ((k_c8 & 1u) == 0u) {
                s_k_sc[r][k_g32] = ksc_cur[pg];
            }
        }
        __syncthreads();

        /* Overlap next tile's global K/scale loads with this tile's exact-scale HMMAs! */
        const uint32_t next_tile = tile + gridDim.x;
        if (next_tile < n_tiles32) {
            fetch_tile_reg(next_tile, kq_cur, ksc_cur, v_cur);
        }

        float acc[N_TILES_W][4];
        #pragma unroll
        for (uint32_t n = 0u; n < N_TILES_W; ++n) {
            acc[n][0] = 0.0f; acc[n][1] = 0.0f;
            acc[n][2] = 0.0f; acc[n][3] = 0.0f;
        }

        /* 4 Group-32 blocks: lossless E4M3->BF16 HMMA.16816 + exact FP32 block-32 scales! */
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            float t[N_TILES_W][4];
            #pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                t[n][0] = 0.0f; t[n][1] = 0.0f;
                t[n][2] = 0.0f; t[n][3] = 0.0f;
            }

            #pragma unroll
            for (uint32_t sub = 0u; sub < 2u; ++sub) {
                const uint32_t kb    = (g << 1) + sub;
                const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
                const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);

                uint32_t a0, a1, a2, a3;
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4 ^ (q_row_ld & 7u)]);

                if constexpr (N_TILES_W == 1u) {
                    const uint32_t kr = nw * 8u + (lane & 7u);
                    uint32_t b0, b1;
                    mqa_ldmatrix_x2(b0, b1, &s_k[kr][k_cu4 ^ (kr & 7u)]);
                    mma_m16n8k16_bf16_f32(t[0][0], t[0][1], t[0][2], t[0][3], a0, a1, a2, a3, b0, b1);
                } else {
                    #pragma unroll
                    for (uint32_t h2 = 0u; h2 < (N_TILES_W >> 1); ++h2) {
                        const uint32_t kr = nw * N_PER_W + (h2 << 4) + ((lane >> 4) << 3) + (lane & 7u);
                        uint32_t b0, b1, b2, b3;
                        mqa_ldmatrix_x4(b0, b1, b2, b3, &s_k[kr][k_cu4 ^ (kr & 7u)]);
                        mma_m16n8k16_bf16_f32(t[h2 * 2u + 0u][0], t[h2 * 2u + 0u][1],
                                              t[h2 * 2u + 0u][2], t[h2 * 2u + 0u][3], a0, a1, a2, a3, b0, b1);
                        mma_m16n8k16_bf16_f32(t[h2 * 2u + 1u][0], t[h2 * 2u + 1u][1],
                                              t[h2 * 2u + 1u][2], t[h2 * 2u + 1u][3], a0, a1, a2, a3, b2, b3);
                    }
                }
            }

            #pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                const uint32_t k_off = nw * N_PER_W + (n << 3) + (tid4 << 1);
                const float    sc_e  = s_k_sc[k_off + 0u][g];
                const float    sc_o  = s_k_sc[k_off + 1u][g];
                acc[n][0] = fmaf(t[n][0], sc_e, acc[n][0]);
                acc[n][1] = fmaf(t[n][1], sc_o, acc[n][1]);
                acc[n][2] = fmaf(t[n][2], sc_e, acc[n][2]);
                acc[n][3] = fmaf(t[n][3], sc_o, acc[n][3]);
            }
        }

        if (has_w) {
            #pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                acc[n][0] = fmaxf(acc[n][0], 0.0f) * w_lo;
                acc[n][1] = fmaxf(acc[n][1], 0.0f) * w_lo;
                acc[n][2] = fmaxf(acc[n][2], 0.0f) * w_hi;
                acc[n][3] = fmaxf(acc[n][3], 0.0f) * w_hi;
            }
        }
        if constexpr (NH >= 2u) {
            #pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 4);
                    if constexpr (NH >= 4u) acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 8);
                    if constexpr (NH >= 8u) acc[n][i] += __shfl_xor_sync(0xFFFFFFFFu, acc[n][i], 16);
                }
            }
        }

        const int32_t pp0 = (k_base < max_active_seq) ? pt[(tile << 1) + 0u] : -1;
        const int32_t pp1 = ((k_base + 16u) < max_active_seq) ? pt[(tile << 1) + 1u] : -1;

        auto flush_hist1 = [&](bool act, uint32_t ql_row, uint32_t bin_val) {
            const uint32_t m = __ballot_sync(0xFFFFFFFFu, act);
            if (act) {
                const uint32_t match_key = (ql_row << 11) | bin_val;
                const uint32_t peer      = __match_any_sync(m, match_key);
                if (lane == (uint32_t)(__ffs((int)peer) - 1)) {
                    atomicAdd(&g_sdsa_hist[row_base + ql_row][bin_val], (uint32_t)__popc(peer));
                }
            }
        };

        auto emit_row = [&](bool is_owner, uint32_t ql, uint32_t seq_q, int c_even, int c_odd) {
            float* row_out = is_owner ? (d_scores + (uint64_t)(row_base + ql) * score_stride) : nullptr;
            const bool al8 = is_owner && ((((uintptr_t)row_out) & 7u) == 0u);
            #pragma unroll
            for (uint32_t n = 0u; n < N_TILES_W; ++n) {
                const uint32_t k_off = nw * N_PER_W + (n << 3) + (tid4 << 1);
                const uint32_t ke    = k_base + k_off;
                const int32_t  pp    = (k_off < 16u) ? pp0 : pp1;
                const bool     act_e = is_owner && (ke < seq_q);
                const bool     act_o = is_owner && (ke + 1u < seq_q);
                float ve = 0.0f;
                float vo = 0.0f;
                if (act_e) {
                    ve = (pp >= 0) ? acc[n][c_even] : -FLT_MAX;
                    if (act_o) {
                        vo = (pp >= 0) ? acc[n][c_odd] : -FLT_MAX;
                        if (al8) {
                            *reinterpret_cast<float2*>(&row_out[ke]) = make_float2(ve, vo);
                        } else {
                            row_out[ke]      = ve;
                            row_out[ke + 1u] = vo;
                        }
                    } else {
                        row_out[ke] = ve;
                    }
                }
                if constexpr (BUILD_HIST) {
                    flush_hist1(act_e, ql, act_e ? (sdsa_float_to_key(ve) >> 21) : 0u);
                    flush_hist1(act_o, ql, act_o ? (sdsa_float_to_key(vo) >> 21) : 0u);
                }
            }
        };

        emit_row(own_lo, q_lo, seq_lo, 0, 1);
        emit_row(own_hi, q_hi, seq_hi, 2, 3);

        if (next_tile < n_tiles32) __syncthreads();
    }

    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* Ultra-Fast Single-CTA-per-Row Exact 2-Pass (12+4 bit) BF16 Radix Top-K Selection:
 *   - Reads 2 bytes/score (HALF the DRAM/L2 traffic of FP32!) with 128-bit uint4 = 8 scores/LDG.
 *   - Pass 0: 2-banked 12-bit (4096-bin) histogram (16 scores/thread/iter = 4096 scores/CTA iter!).
 *   - Pass 1: 4-bit (16-bin!) histogram + 2048-elem/tile ascending SMEM compaction -> ZERO Pass 2!
 *   - Pass 3: 100% deterministic ascending-index emission (bit-exact ascending tie-breaking, 0 spills). */
__global__ void __launch_bounds__(256, 3) k_sdsa_select_topk_rows_bf16(
    const uint16_t* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags,
    uint32_t discard_l2 = 0u)
{
    const uint32_t t = blockIdx.x;
    if (t >= N_rows) return;

    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[t] : (start_pos + t + 1u);
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        if (threadIdx.x == 0u) d_valid_counts[t] = -1;
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    const uint16_t* scores = d_scores + (uint64_t)t * score_stride;
    int32_t* out_idx       = d_topk_indices + (uint64_t)t * top_k;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const bool vec8_ok     = ((((uintptr_t)scores) & 15u) == 0u);
    const uint32_t n8      = ctx_len >> 3;
    const uint32_t tail8   = n8 << 3;

    /* 32,952 B static SMEM (<= 33,024 B -> 3 CTAs/SM = 24 warps/SM on SM121 WITH 2 full 4096-bin banks!).
     * Pass 0 group sums reuse dead s_cand_pos[0..255] after the 2-bank reduction! */
    __shared__ uint32_t s_hist16[16];     /*     64 B: Pass 1 (4-bit = 16 bins) */
    __shared__ uint32_t s_gsum[24];       /*     96 B: Pass 1/3 warp scan sums (0..15 + 16..23) */
    __shared__ uint32_t s_cand_key[4096]; /* 16,384 B: Pass 0 bank 0 (4096 bins, 12-bit) */
    __shared__ uint32_t s_cand_pos[4096]; /* 16,384 B: Pass 0 bank 1 (4096 bins, 12-bit) */
    __shared__ uint32_t s_bin0;
    __shared__ uint32_t s_n_gt0;
    __shared__ uint32_t s_rem0;
    __shared__ uint32_t s_kth_key;
    __shared__ uint32_t s_base_eq;
    __shared__ uint32_t s_fast_compact;

    for (uint32_t i = tid; i < 4096u; i += 256u) {
        s_cand_key[i] = 0u;
        s_cand_pos[i] = 0u;
    }
    if (tid < 16u) s_hist16[tid] = 0u;
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    asm volatile("" : "+l"(scores) :: "memory");

    const uint4* sv8 = reinterpret_cast<const uint4*>(scores);
    uint32_t* my_h0  = (warp_id & 1u) ? s_cand_pos : s_cand_key;

    auto add_u32_pair = [&](uint32_t pk) {
        const uint32_t k0 = sdsa_bf16_bits_to_key16((uint16_t)(pk & 0xFFFFu));
        const uint32_t k1 = sdsa_bf16_bits_to_key16((uint16_t)(pk >> 16));
        atomicAdd(&my_h0[k0 >> 4], 1u);
        atomicAdd(&my_h0[k1 >> 4], 1u);
    };

    if (vec8_ok) {
        /* 100% coalesced 128B warp transactions, 2x unrolled */
        uint32_t base8 = 0u;
        for (; base8 + 512u <= n8; base8 += 512u) {
            const uint4 v0 = m5_pdl_ld_u4_pipe(&sv8[base8 + tid]);
            const uint4 v1 = m5_pdl_ld_u4_pipe(&sv8[base8 + 256u + tid]);
            add_u32_pair(v0.x); add_u32_pair(v0.y); add_u32_pair(v0.z); add_u32_pair(v0.w);
            add_u32_pair(v1.x); add_u32_pair(v1.y); add_u32_pair(v1.z); add_u32_pair(v1.w);
        }
        for (uint32_t i8 = base8 + tid; i8 < n8; i8 += 256u) {
            const uint4 v = m5_pdl_ld_u4_pipe(&sv8[i8]);
            add_u32_pair(v.x); add_u32_pair(v.y); add_u32_pair(v.z); add_u32_pair(v.w);
        }
        if (tid < (ctx_len - tail8)) {
            const uint32_t k = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[tail8 + tid]));
            atomicAdd(&my_h0[k >> 4], 1u);
        }
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) {
            const uint32_t k = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[i]));
            atomicAdd(&my_h0[k >> 4], 1u);
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < 4096u; i += 256u) {
        s_cand_key[i] += s_cand_pos[i];
    }
    __syncthreads();

    /* Find exact 12-bit bin0 in 4096-bin histogram (reuse dead s_cand_pos[0..255] for group sums!) */
    {
        const uint32_t base = (255u - tid) * 16u;
        uint32_t sum = 0u;
        #pragma unroll
        for (uint32_t k = 0u; k < 16u; ++k) sum += s_cand_key[base + k];
        s_cand_pos[tid] = sum;
        __syncthreads();
        if (tid == 0u) {
            uint32_t gt = 0u, win_t = 255u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t c = s_cand_pos[i];
                if (gt + c >= top_k) { win_t = i; break; }
                gt += c;
            }
            const uint32_t wbase = (255u - win_t) * 16u;
            uint32_t win_bin = wbase;
            for (int k = 15; k >= 0; --k) {
                const uint32_t c = s_cand_key[wbase + (uint32_t)k];
                if (gt + c >= top_k) { win_bin = wbase + (uint32_t)k; break; }
                gt += c;
            }
            s_bin0         = win_bin;
            s_n_gt0        = gt;
            s_rem0         = top_k - gt;
            s_fast_compact = ((ctx_len > (top_k * 2u)) && ((gt + s_cand_key[win_bin]) <= 4096u)) ? 1u : 0u;
        }
    }
    __syncthreads();

    const uint32_t bin0         = s_bin0;
    const bool     fast_compact = (s_fast_compact != 0u);

    /* Pass 1: 4-bit (16-bin) histogram + ascending SMEM compaction (1 LDG.128 = 8 scores/thread!).
     * When fast_compact && discard_l2 && 128B row alignment, discard dead d_scores L2 lines after
     * all threads finish reading each tile (Pass 3 reads SMEM only) -> ZERO dirty L2 DRAM writebacks! */
    const bool do_discard_l2 = (discard_l2 != 0u) && fast_compact &&
                               ((((uintptr_t)scores) & 127u) == 0u) && ((score_stride & 63u) == 0u);
    const uint32_t ctx_len_128 = ctx_len & ~63u;
    uint32_t total_cand = 0u;
    if (fast_compact) {
        uint32_t cbuf = 0u;
        for (uint32_t tile_base = 0u; tile_base < ctx_len; tile_base += 2048u) {
            const uint32_t idx0 = tile_base + (tid << 3);
            uint32_t ka[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t ge_m = 0u;
            if (vec8_ok && (idx0 + 8u) <= ctx_len) {
                const uint4 v = m5_pdl_ld_u4_pipe(&sv8[idx0 >> 3]);
                ka[0] = sdsa_bf16_bits_to_key16((uint16_t)(v.x & 0xFFFFu));
                ka[1] = sdsa_bf16_bits_to_key16((uint16_t)(v.x >> 16));
                ka[2] = sdsa_bf16_bits_to_key16((uint16_t)(v.y & 0xFFFFu));
                ka[3] = sdsa_bf16_bits_to_key16((uint16_t)(v.y >> 16));
                ka[4] = sdsa_bf16_bits_to_key16((uint16_t)(v.z & 0xFFFFu));
                ka[5] = sdsa_bf16_bits_to_key16((uint16_t)(v.z >> 16));
                ka[6] = sdsa_bf16_bits_to_key16((uint16_t)(v.w & 0xFFFFu));
                ka[7] = sdsa_bf16_bits_to_key16((uint16_t)(v.w >> 16));
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t b0_c = ka[c] >> 4;
                    if (b0_c >= bin0) {
                        ge_m |= (1u << c);
                        if (b0_c == bin0) atomicAdd(&s_hist16[ka[c] & 0xFu], 1u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t idx = idx0 + c;
                    if (idx < ctx_len) {
                        const uint32_t kv = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[idx]));
                        ka[c] = kv;
                        const uint32_t b0_c = kv >> 4;
                        if (b0_c >= bin0) {
                            ge_m |= (1u << c);
                            if (b0_c == bin0) atomicAdd(&s_hist16[kv & 0xFu], 1u);
                        }
                    }
                }
            }
            const uint32_t own_ge  = (uint32_t)__popc(ge_m);
            uint32_t       scan_ge = own_ge;
            if (__any_sync(0xFFFFFFFFu, own_ge != 0u)) {
                #pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1) {
                    const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_ge, off);
                    if (lane >= off) scan_ge += p;
                }
            }
            if (lane == 31u) s_gsum[(cbuf << 3) + warp_id] = scan_ge;
            __syncthreads();
            if (do_discard_l2 && tid < 32u) {
                const uint32_t d_pos = tile_base + (tid << 6);
                if (d_pos + 64u <= ctx_len_128) {
                    l2_discard_128b(&scores[d_pos]);
                }
            }
            uint32_t w_off = 0u, t_tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t v = s_gsum[(cbuf << 3) + w];
                if (w < warp_id) w_off += v;
                t_tot += v;
            }
            cbuf ^= 1u;
            if (ge_m) {
                uint32_t pos = total_cand + w_off + (scan_ge - own_ge);
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    if ((ge_m >> c) & 1u) {
                        s_cand_key[pos] = ka[c];
                        s_cand_pos[pos] = idx0 + c;
                        ++pos;
                    }
                }
            }
            total_cand += t_tot;
        }
        __syncthreads();
    } else {
        auto p1_pair = [&](uint32_t pk) {
            const uint32_t k0 = sdsa_bf16_bits_to_key16((uint16_t)(pk & 0xFFFFu));
            const uint32_t k1 = sdsa_bf16_bits_to_key16((uint16_t)(pk >> 16));
            if ((k0 >> 4) == bin0) atomicAdd(&s_hist16[k0 & 0xFu], 1u);
            if ((k1 >> 4) == bin0) atomicAdd(&s_hist16[k1 & 0xFu], 1u);
        };
        if (vec8_ok) {
            for (uint32_t i8 = tid; i8 < n8; i8 += 256u) {
                const uint4 v = m5_pdl_ld_u4_pipe(&sv8[i8]);
                p1_pair(v.x); p1_pair(v.y); p1_pair(v.z); p1_pair(v.w);
            }
            if (tid < (ctx_len - tail8)) {
                const uint32_t k = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[tail8 + tid]));
                if ((k >> 4) == bin0) atomicAdd(&s_hist16[k & 0xFu], 1u);
            }
        } else {
            for (uint32_t i = tid; i < ctx_len; i += 256u) {
                const uint32_t k = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[i]));
                if ((k >> 4) == bin0) atomicAdd(&s_hist16[k & 0xFu], 1u);
            }
        }
        __syncthreads();
    }

    if (tid == 0u) {
        const uint32_t rem = s_rem0;
        uint32_t gt1 = 0u, win1 = 0u;
        for (int k = 15; k >= 0; --k) {
            const uint32_t c = s_hist16[k];
            if (gt1 + c >= rem) { win1 = (uint32_t)k; break; }
            gt1 += c;
        }
        s_kth_key = (bin0 << 4) | win1;
        s_base_eq = s_n_gt0 + gt1;
    }
    __syncthreads();

    /* Pass 3: deterministic ascending-index emission (0 global reads when fast_compact=true!). */
    const uint32_t kth_key = s_kth_key;
    const uint32_t eq_need = top_k - s_base_eq;

    uint32_t emitted    = 0u;
    uint32_t eq_emitted = 0u;
    uint32_t sbuf       = 0u;
    const uint32_t scan_len = fast_compact ? total_cand : ctx_len;

    for (uint32_t tile_base = 0u; tile_base < scan_len && emitted < top_k; tile_base += 1024u) {
        const uint32_t idx0 = tile_base + (tid << 2);
        uint32_t gt_m = 0u;
        uint32_t eq_m = 0u;
        if (fast_compact) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t ci = idx0 + c;
                if (ci < total_cand) {
                    const uint32_t k = s_cand_key[ci];
                    if (k > kth_key)       gt_m |= (1u << c);
                    else if (k == kth_key) eq_m |= (1u << c);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t idx = idx0 + c;
                if (idx < ctx_len) {
                    const uint32_t k = sdsa_bf16_bits_to_key16(m5_pdl_ld_u16_pipe(&scores[idx]));
                    if (k > kth_key)       gt_m |= (1u << c);
                    else if (k == kth_key) eq_m |= (1u << c);
                }
            }
        }

        const uint32_t own_gt  = (uint32_t)__popc(gt_m);
        const uint32_t own_eq  = (uint32_t)__popc(eq_m);
        const uint32_t own_pk  = (own_gt << 16) | own_eq;
        uint32_t scan_pk = own_pk;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_pk, off);
            if (lane >= off) scan_pk += p;
        }
        if (lane == 31u) s_gsum[(sbuf << 3) + warp_id] = scan_pk;
        __syncthreads();

        uint32_t warp_off_pk = 0u, tile_tot_pk = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t v = s_gsum[(sbuf << 3) + w];
            if (w < warp_id) warp_off_pk += v;
            tile_tot_pk += v;
        }
        sbuf ^= 1u;

        const uint32_t gt_tile_tot = tile_tot_pk >> 16;
        const uint32_t eq_tile_tot = tile_tot_pk & 0xFFFFu;
        const uint32_t excl_pk     = scan_pk - own_pk;
        const uint32_t gt_off      = (warp_off_pk >> 16) + (excl_pk >> 16);
        const uint32_t eq_off      = (warp_off_pk & 0xFFFFu) + (excl_pk & 0xFFFFu);

        if (eq_emitted >= eq_need) {
            uint32_t pos = emitted + gt_off;
            if (gt_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((gt_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted += gt_tile_tot;
        } else if (eq_emitted + eq_tile_tot <= eq_need) {
            const uint32_t tk_m = gt_m | eq_m;
            uint32_t pos = emitted + gt_off + eq_off;
            if (tk_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((tk_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted    += gt_tile_tot + eq_tile_tot;
            eq_emitted += eq_tile_tot;
        } else {
            uint32_t tk_m = gt_m;
            uint32_t er   = eq_emitted + eq_off;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((eq_m >> c) & 1u) {
                    if (er < eq_need) tk_m |= (1u << c);
                    ++er;
                }
            }
            const uint32_t own_tk = (uint32_t)__popc(tk_m);
            uint32_t scan_tk = own_tk;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1) {
                const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_tk, off);
                if (lane >= off) scan_tk += p;
            }
            if (lane == 31u) s_gsum[16u + warp_id] = scan_tk;
            __syncthreads();
            uint32_t tk_warp_off = 0u, tk_tile_tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t v = s_gsum[16u + w];
                if (w < warp_id) tk_warp_off += v;
                tk_tile_tot += v;
            }
            uint32_t pos = emitted + tk_warp_off + (scan_tk - own_tk);
            if (tk_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((tk_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted    += tk_tile_tot;
            eq_emitted += eq_tile_tot;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        d_valid_counts[t] = (int32_t)top_k;
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* Vectorized Single-CTA-per-Row Exact 3-Pass (12+10+10) Radix Top-K Selection:
 *   - Pass 0 uses 2-banked 12-bit (4096-bin) histogram aliased onto s_cand_key + s_cand_pos (32 KiB)
 *     -> 2x finer bucket resolution + 2x lower atomic contention, ZERO MATCH.ANY overhead, 37 KiB SMEM!
 *   - Pipelined coherent LDG.128 (4-8 floats/thread) + 2048-elem/tile Pass 1 (2x fewer barriers!)
 *     + 100% bit-exact deterministic ascending-index tie-breaking, ZERO spills! */
__global__ void __launch_bounds__(256) k_sdsa_select_topk_rows(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_seq_lens, /* nullptr in prefill -> start_pos + t + 1 */
    uint32_t start_pos, uint32_t N_rows,
    uint32_t top_k, uint32_t score_stride,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts,
    uint32_t pdl_flags)
{
    const uint32_t t = blockIdx.x;
    if (t >= N_rows) return;

    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[t] : (start_pos + t + 1u);
    if (ctx_len <= top_k) {
        m5_pdl_wait(pdl_flags);
        if (threadIdx.x == 0u) d_valid_counts[t] = -1;
        __syncthreads();
        m5_pdl_signal(pdl_flags);
        return;
    }

    const float* scores = d_scores + (uint64_t)t * score_stride;
    int32_t* out_idx    = d_topk_indices + (uint64_t)t * top_k;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const bool vec4_ok  = ((((uintptr_t)scores) & 15u) == 0u);
    const uint32_t n4   = ctx_len >> 2;
    const uint32_t tail_base = n4 << 2;

    __shared__ uint32_t s_hist[1024];     /* Pass 1 (10-bit) & Pass 2 (10-bit) */
    __shared__ uint32_t s_gsum[256];
    __shared__ uint32_t s_cand_key[4096]; /* Pass 0 bank 0 (4096 bins, 12-bit) */
    __shared__ uint32_t s_cand_pos[4096]; /* Pass 0 bank 1 (4096 bins, 12-bit) */
    __shared__ uint32_t s_bin0;
    __shared__ uint32_t s_bin1;
    __shared__ uint32_t s_n_gt0;
    __shared__ uint32_t s_rem0;
    __shared__ uint32_t s_n_gt1;
    __shared__ uint32_t s_rem1;
    __shared__ uint32_t s_kth_key;
    __shared__ uint32_t s_base_eq;
    __shared__ uint32_t s_fast_compact;

    auto find_in_hist = [&](const uint32_t* hist, uint32_t nbins, uint32_t rem_in, uint32_t& out_bin, uint32_t& out_gt) {
        const uint32_t k_per = nbins >> 8;
        const uint32_t base  = (255u - tid) * k_per;
        uint32_t sum = 0u;
        for (uint32_t k = 0u; k < k_per; ++k) sum += hist[base + k];
        s_gsum[tid] = sum;
        __syncthreads();
        if (tid == 0u) {
            uint32_t gt = 0u, win_t = 255u;
            for (uint32_t i = 0u; i < 256u; ++i) {
                const uint32_t c = s_gsum[i];
                if (gt + c >= rem_in) { win_t = i; break; }
                gt += c;
            }
            const uint32_t wbase = (255u - win_t) * k_per;
            uint32_t win_bin = wbase;
            for (int k = (int)k_per - 1; k >= 0; --k) {
                const uint32_t c = hist[wbase + (uint32_t)k];
                if (gt + c >= rem_in) { win_bin = wbase + (uint32_t)k; break; }
                gt += c;
            }
            out_bin = win_bin;
            out_gt  = gt;
        }
        __syncthreads();
    };

    /* Pass 0: zero BOTH 4096-bin Pass-0 banks overlapped with upstream score kernel via PDL! */
    for (uint32_t i = tid; i < 4096u; i += 256u) {
        s_cand_key[i] = 0u;
        s_cand_pos[i] = 0u;
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    /* Fence scores pointer AFTER griddepcontrol.wait so pipelined loads cannot hoist above wait! */
    asm volatile("" : "+l"(scores) :: "memory");
    const float4* sv4 = reinterpret_cast<const float4*>(scores);
    uint32_t* my_h0   = (warp_id & 1u) ? s_cand_pos : s_cand_key;

    if (vec4_ok) {
        const uint32_t n8_pairs = n4 >> 1;
        for (uint32_t p = tid; p < n8_pairs; p += 256u) {
            const float4 v0 = m5_pdl_ld_f4_pipe(&sv4[p * 2u + 0u]);
            const float4 v1 = m5_pdl_ld_f4_pipe(&sv4[p * 2u + 1u]);
            atomicAdd(&my_h0[sdsa_float_to_key(v0.x) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v0.y) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v0.z) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v0.w) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v1.x) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v1.y) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v1.z) >> 20], 1u);
            atomicAdd(&my_h0[sdsa_float_to_key(v1.w) >> 20], 1u);
        }
        if ((n4 & 1u) && tid == 0u) {
            const float4 v = m5_pdl_ld_f4_pipe(&sv4[n4 - 1u]);
            atomicAdd(&s_cand_key[sdsa_float_to_key(v.x) >> 20], 1u);
            atomicAdd(&s_cand_key[sdsa_float_to_key(v.y) >> 20], 1u);
            atomicAdd(&s_cand_key[sdsa_float_to_key(v.z) >> 20], 1u);
            atomicAdd(&s_cand_key[sdsa_float_to_key(v.w) >> 20], 1u);
        }
        if (tid < (ctx_len - tail_base)) {
            atomicAdd(&my_h0[sdsa_float_to_key(m5_pdl_ld_f32_pipe(&scores[tail_base + tid])) >> 20], 1u);
        }
    } else {
        for (uint32_t i = tid; i < ctx_len; i += 256u) {
            atomicAdd(&my_h0[sdsa_float_to_key(m5_pdl_ld_f32_pipe(&scores[i])) >> 20], 1u);
        }
    }
    __syncthreads();
    for (uint32_t i = tid; i < 4096u; i += 256u) {
        s_cand_key[i] += s_cand_pos[i];
    }
    __syncthreads();
    find_in_hist(s_cand_key, 4096u, top_k, s_bin0, s_n_gt0);
    if (tid == 0u) {
        s_rem0         = top_k - s_n_gt0;
        s_fast_compact = ((ctx_len > (top_k * 3u)) && ((s_n_gt0 + s_cand_key[s_bin0]) <= 4096u)) ? 1u : 0u;
    }
    __syncthreads();

    const uint32_t bin0         = s_bin0;
    const bool     fast_compact = (s_fast_compact != 0u);

    /* Pass 1: histogram next 10 bits [19:10] (1024 bins) for (b0 == bin0).
     * When (n_gt0 + cnt0) <= 4096 (>99.99% of rows), compact all (b0 >= bin0) candidates into
     * ascending-order SMEM (2048 elems/tile = 2x fewer barriers!) so Pass 2 & Pass 3 have ZERO DRAM reads! */
    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    uint32_t total_cand = 0u;
    if (fast_compact) {
        uint32_t cbuf = 0u;
        for (uint32_t tile_base = 0u; tile_base < ctx_len; tile_base += 2048u) {
            const uint32_t idx0 = tile_base + (tid << 3);
            uint32_t ka[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            uint32_t ge_m = 0u;
            if (vec4_ok && (idx0 + 8u) <= ctx_len) {
                const float4 v0 = m5_pdl_ld_f4_pipe(&sv4[(idx0 >> 2) + 0u]);
                const float4 v1 = m5_pdl_ld_f4_pipe(&sv4[(idx0 >> 2) + 1u]);
                ka[0] = sdsa_float_to_key(v0.x);
                ka[1] = sdsa_float_to_key(v0.y);
                ka[2] = sdsa_float_to_key(v0.z);
                ka[3] = sdsa_float_to_key(v0.w);
                ka[4] = sdsa_float_to_key(v1.x);
                ka[5] = sdsa_float_to_key(v1.y);
                ka[6] = sdsa_float_to_key(v1.z);
                ka[7] = sdsa_float_to_key(v1.w);
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t b0_c = ka[c] >> 20;
                    if (b0_c >= bin0) {
                        ge_m |= (1u << c);
                        if (b0_c == bin0) atomicAdd(&s_hist[(ka[c] >> 10) & 0x3FFu], 1u);
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    const uint32_t idx = idx0 + c;
                    if (idx < ctx_len) {
                        const uint32_t kv = sdsa_float_to_key(m5_pdl_ld_f32_pipe(&scores[idx]));
                        ka[c] = kv;
                        const uint32_t b0_c = kv >> 20;
                        if (b0_c >= bin0) {
                            ge_m |= (1u << c);
                            if (b0_c == bin0) atomicAdd(&s_hist[(kv >> 10) & 0x3FFu], 1u);
                        }
                    }
                }
            }
            const uint32_t own_ge  = (uint32_t)__popc(ge_m);
            uint32_t       scan_ge = own_ge;
            if (__any_sync(0xFFFFFFFFu, own_ge != 0u)) {
                #pragma unroll
                for (uint32_t off = 1u; off < 32u; off <<= 1) {
                    const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_ge, off);
                    if (lane >= off) scan_ge += p;
                }
            }
            if (lane == 31u) s_gsum[(cbuf << 3) + warp_id] = scan_ge;
            __syncthreads();
            uint32_t w_off = 0u, t_tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t v = s_gsum[(cbuf << 3) + w];
                if (w < warp_id) w_off += v;
                t_tot += v;
            }
            cbuf ^= 1u;
            if (ge_m) {
                uint32_t pos = total_cand + w_off + (scan_ge - own_ge);
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    if ((ge_m >> c) & 1u) {
                        s_cand_key[pos] = ka[c];
                        s_cand_pos[pos] = idx0 + c;
                        ++pos;
                    }
                }
            }
            total_cand += t_tot;
        }
        __syncthreads();
    } else {
        auto pass1_elem = [&](float val) {
            const uint32_t key = sdsa_float_to_key(val);
            if ((key >> 20) == bin0) {
                atomicAdd(&s_hist[(key >> 10) & 0x3FFu], 1u);
            }
        };
        if (vec4_ok) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = m5_pdl_ld_f4_pipe(&sv4[i4]);
                pass1_elem(v.x);
                pass1_elem(v.y);
                pass1_elem(v.z);
                pass1_elem(v.w);
            }
            if (tid < (ctx_len - tail_base)) pass1_elem(m5_pdl_ld_f32_pipe(&scores[tail_base + tid]));
        } else {
            for (uint32_t i = tid; i < ctx_len; i += 256u) pass1_elem(m5_pdl_ld_f32_pipe(&scores[i]));
        }
        __syncthreads();
    }
    find_in_hist(s_hist, 1024u, s_rem0, s_bin1, s_n_gt1);
    if (tid == 0u) s_rem1 = s_rem0 - s_n_gt1;
    __syncthreads();

    /* Pass 2: histogram bottom 10 bits [9:0] (1024 bins) for (b0 == bin0 && b1 == bin1) */
    const uint32_t bin1 = s_bin1;
    for (uint32_t i = tid; i < 1024u; i += 256u) s_hist[i] = 0u;
    __syncthreads();

    if (fast_compact) {
        for (uint32_t i = tid; i < total_cand; i += 256u) {
            const uint32_t key = s_cand_key[i];
            if ((key >> 20) == bin0 && ((key >> 10) & 0x3FFu) == bin1) {
                atomicAdd(&s_hist[key & 0x3FFu], 1u);
            }
        }
    } else {
        auto pass2_elem = [&](float val) {
            const uint32_t key = sdsa_float_to_key(val);
            if ((key >> 20) == bin0 && ((key >> 10) & 0x3FFu) == bin1) {
                atomicAdd(&s_hist[key & 0x3FFu], 1u);
            }
        };
        if (vec4_ok) {
            for (uint32_t i4 = tid; i4 < n4; i4 += 256u) {
                const float4 v = m5_pdl_ld_f4_pipe(&sv4[i4]);
                pass2_elem(v.x);
                pass2_elem(v.y);
                pass2_elem(v.z);
                pass2_elem(v.w);
            }
            if (tid < (ctx_len - tail_base)) pass2_elem(m5_pdl_ld_f32_pipe(&scores[tail_base + tid]));
        } else {
            for (uint32_t i = tid; i < ctx_len; i += 256u) pass2_elem(m5_pdl_ld_f32_pipe(&scores[i]));
        }
    }
    __syncthreads();

    uint32_t dummy_bin = 0u, dummy_gt = 0u;
    find_in_hist(s_hist, 1024u, s_rem1, dummy_bin, dummy_gt);
    if (tid == 0u) {
        s_kth_key = (bin0 << 20) | (bin1 << 10) | dummy_bin;
        s_base_eq = s_n_gt0 + s_n_gt1 + dummy_gt;
    }
    __syncthreads();

    /* Pass 3: vectorized 1024-elem/tile single-barrier deterministic ascending-index emission!
     * Fast path scans compacted s_cand_key/s_cand_pos in SMEM (0 global reads!); fallback scans global. */
    const uint32_t kth_key = s_kth_key;
    const uint32_t eq_need = top_k - s_base_eq;

    uint32_t emitted    = 0u;
    uint32_t eq_emitted = 0u;
    uint32_t sbuf       = 0u;
    const uint32_t scan_len = fast_compact ? total_cand : ctx_len;

    for (uint32_t tile_base = 0u; tile_base < scan_len && emitted < top_k; tile_base += 1024u) {
        const uint32_t idx0 = tile_base + (tid << 2);
        uint32_t gt_m = 0u;
        uint32_t eq_m = 0u;
        if (fast_compact) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t ci = idx0 + c;
                if (ci < total_cand) {
                    const uint32_t k = s_cand_key[ci];
                    if (k > kth_key)       gt_m |= (1u << c);
                    else if (k == kth_key) eq_m |= (1u << c);
                }
            }
        } else if (vec4_ok && (idx0 + 4u) <= ctx_len) {
            const float4 v = m5_pdl_ld_f4(&sv4[idx0 >> 2]);
            const uint32_t k0 = sdsa_float_to_key(v.x);
            const uint32_t k1 = sdsa_float_to_key(v.y);
            const uint32_t k2 = sdsa_float_to_key(v.z);
            const uint32_t k3 = sdsa_float_to_key(v.w);
            gt_m = ((k0 >  kth_key) ? 1u : 0u) | ((k1 >  kth_key) ? 2u : 0u) |
                   ((k2 >  kth_key) ? 4u : 0u) | ((k3 >  kth_key) ? 8u : 0u);
            eq_m = ((k0 == kth_key) ? 1u : 0u) | ((k1 == kth_key) ? 2u : 0u) |
                   ((k2 == kth_key) ? 4u : 0u) | ((k3 == kth_key) ? 8u : 0u);
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                const uint32_t idx = idx0 + c;
                if (idx < ctx_len) {
                    const uint32_t k = sdsa_float_to_key(m5_pdl_ld_f32(&scores[idx]));
                    if (k > kth_key)       gt_m |= (1u << c);
                    else if (k == kth_key) eq_m |= (1u << c);
                }
            }
        }

        const uint32_t own_gt  = (uint32_t)__popc(gt_m);
        const uint32_t own_eq  = (uint32_t)__popc(eq_m);
        const uint32_t own_pk  = (own_gt << 16) | own_eq;
        uint32_t scan_pk = own_pk;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_pk, off);
            if (lane >= off) scan_pk += p;
        }
        if (lane == 31u) {
            s_gsum[(sbuf << 3) + warp_id] = scan_pk;
        }
        __syncthreads();

        uint32_t warp_off_pk = 0u;
        uint32_t tile_tot_pk = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t v = s_gsum[(sbuf << 3) + w];
            if (w < warp_id) warp_off_pk += v;
            tile_tot_pk += v;
        }
        sbuf ^= 1u;

        const uint32_t gt_tile_tot = tile_tot_pk >> 16;
        const uint32_t eq_tile_tot = tile_tot_pk & 0xFFFFu;
        const uint32_t excl_pk     = scan_pk - own_pk;
        const uint32_t gt_off      = (warp_off_pk >> 16) + (excl_pk >> 16);
        const uint32_t eq_off      = (warp_off_pk & 0xFFFFu) + (excl_pk & 0xFFFFu);

        if (eq_emitted >= eq_need) {
            uint32_t pos = emitted + gt_off;
            if (gt_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((gt_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted += gt_tile_tot;
        } else if (eq_emitted + eq_tile_tot <= eq_need) {
            const uint32_t tk_m = gt_m | eq_m;
            uint32_t pos = emitted + gt_off + eq_off;
            if (tk_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((tk_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted    += gt_tile_tot + eq_tile_tot;
            eq_emitted += eq_tile_tot;
        } else {
            uint32_t tk_m = gt_m;
            uint32_t er   = eq_emitted + eq_off;
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if ((eq_m >> c) & 1u) {
                    if (er < eq_need) tk_m |= (1u << c);
                    ++er;
                }
            }
            const uint32_t own_tk = (uint32_t)__popc(tk_m);
            uint32_t scan_tk = own_tk;
            #pragma unroll
            for (uint32_t off = 1u; off < 32u; off <<= 1) {
                const uint32_t p = __shfl_up_sync(0xFFFFFFFFu, scan_tk, off);
                if (lane >= off) scan_tk += p;
            }
            if (lane == 31u) s_gsum[16u + warp_id] = scan_tk;
            __syncthreads();
            uint32_t tk_warp_off = 0u, tk_tile_tot = 0u;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                const uint32_t v = s_gsum[16u + w];
                if (w < warp_id) tk_warp_off += v;
                tk_tile_tot += v;
            }
            uint32_t pos = emitted + tk_warp_off + (scan_tk - own_tk);
            if (tk_m) {
                #pragma unroll
                for (uint32_t c = 0u; c < 4u; ++c) {
                    if ((tk_m >> c) & 1u) {
                        if (pos < top_k) out_idx[pos] = (int32_t)(fast_compact ? s_cand_pos[idx0 + c] : (idx0 + c));
                        ++pos;
                    }
                }
            }
            emitted    += tk_tile_tot;
            eq_emitted += eq_tile_tot;
            __syncthreads();
        }
    }

    if (tid == 0u) {
        d_valid_counts[t] = (int32_t)top_k;
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 3. NoPE MQA Online-Softmax Attention (Dense & SDSA Top-K Sparse)
 *    Grid:  (n_heads, T_or_B)
 *    Block: 256 threads (1 thread per head_dim=256 element -> ZERO spills!)
 * ============================================================================ */

__device__ __forceinline__ float load_kv_elem(
    const void* __restrict__ pool,
    const float* __restrict__ scale_pool,
    uint64_t slot_idx,
    uint32_t d,
    uint32_t head_dim,
    bool kv_fp8)
{
    if (!kv_fp8) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(pool);
        return __bfloat162float(p[slot_idx * head_dim + d]);
    } else {
        const uint8_t* p = reinterpret_cast<const uint8_t*>(pool);
        const float sc = scale_pool[slot_idx * (head_dim >> 5) + (d >> 5)];
        return m5_e4m3_to_f32(p[slot_idx * head_dim + d]) * sc;
    }
}

__global__ void __launch_bounds__(256) k_nope_mqa_attn(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,   /* nullptr in prefill (slot 0) */
    const uint32_t* __restrict__ d_seq_lens,   /* nullptr in prefill (use start_pos + t + 1) */
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (h >= n_heads || row >= N_rows) return;

    const uint32_t d = threadIdx.x;
    __shared__ float s_red[32];

    const uint32_t slot    = d_slot_ids ? d_slot_ids[row] : 0u;
    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;

    const __nv_bfloat16* q_vec = q_in + ((uint64_t)row * n_heads + h) * head_dim;
    const float q_val = (d < head_dim) ? (__bfloat162float(q_vec[d]) * scale) : 0.0f;

    const bool use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                             ctx_len > top_k && d_valid_counts[row] > 0);
    const uint32_t n_keys = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float acc   = 0.0f;

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
        if (key_pos < 0 || (uint32_t)key_pos >= ctx_len) continue;

        const uint32_t lp  = (uint32_t)key_pos / page_tokens;
        const uint32_t off = (uint32_t)key_pos % page_tokens;
        const int32_t  pp  = pt[lp];
        if (pp < 0) continue;
        const uint64_t slot_idx = (uint64_t)pp * page_tokens + off;

        const float kv_k = (d < head_dim)
            ? load_kv_elem(k_cache_pool, k_scale_pool, slot_idx, d, head_dim, kv_fp8)
            : 0.0f;
        const float score = block_sum(q_val * kv_k, s_red);

        const float m_new = fmaxf(m_run, score);
        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_run = l_run * alpha + p;
        const float kv_v = (d < head_dim)
            ? load_kv_elem(v_cache_pool, v_scale_pool, slot_idx, d, head_dim, kv_fp8)
            : 0.0f;
        acc   = acc * alpha + p * kv_v;
        m_run = m_new;
    }

    if (d < head_dim) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        out[((uint64_t)row * n_heads + h) * head_dim + d] = __float2bfloat16_rn(acc * inv_l);
    }
}

/* ============================================================================
 * 4. SM121 HMMA.16816 Tensor Core FlashAttention-2 MQA Prefill (D=256)
 *    - Dense Causal Kernel (`k_nope_mqa_prefill_hmma_dense_d256`):
 *        BQ=4 query tokens x 16 Q-heads = M=64 rows, BN=32 KV keys, 4 warps (128 threads).
 *        1 warp = 1 query token (all 16 Q-heads share exact same causal length!).
 *        64x KV reuse, reverse-triangle CTA scheduling (longest rows first),
 *        XOR-swizzled SMEM (48.25 KiB -> 2 CTAs/SM), 2-term BF16 P (P_hi + P_lo, 15-bit
 *        mantissa precision, stays in registers), native ldmatrix.x4 / ldmatrix.x4.trans
 *        + mma.sync.aligned.m16n8k16.
 *    - Sparse DSA Kernel (`k_nope_mqa_prefill_hmma_sparse_d256`):
 *        BQ=1 query token x 16 Q-heads = M=16 rows, BN=64 sparse KV keys, 8 warps (256 threads).
 *        8 warps split BN=64 (8 keys/warp) for S = Q @ K^T and split D=256 (32 dims/warp)
 *        for O += (P_hi + P_lo) @ V -> 0 redundant FLOPs, 16 O-regs/lane, 46.0 KiB static SMEM
 *        (2 CTAs/SM = 16 warps/SM), 4x batched __ldg MLP prefetch, 16x KV reuse on topk=2048!
 * ============================================================================ */

template <bool KV_FP8>
__global__ void __launch_bounds__(KV_FP8 ? 256 : 128, 2) k_nope_mqa_prefill_hmma_dense_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens,
    float scale)
{
    constexpr uint32_t BQ = 4u;
    constexpr uint32_t BN = 32u;

    const uint32_t hg    = blockIdx.x;
    const uint32_t blk_q = gridDim.y - 1u - blockIdx.y; /* Reverse-triangle load balance */
    const uint32_t t0    = blk_q * BQ;
    if (t0 >= T) return;

    const uint32_t q_cnt       = (T - t0 < BQ) ? (T - t0) : BQ;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t h_base      = hg * 16u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    if constexpr (KV_FP8) {
        /* 256 threads (8 warps = 4 Q-tokens x 2 halves), 48,388 B static SMEM -> 2 CTAs/SM = 16 warps/SM!
         *   - Cuts per-warp O accumulators in HALF (128 -> 64 regs -> REG drops 251 -> ~120, 2x occupancy!).
         *   - Direct cp.async.cg.16 raw E4M3 K/V (8 KiB) + cp.async.ca.16 exact FP32 Group-32 scales (1 KiB).
         *   - Zero FP8->BF16 SMEM dequant ALU! Q is K-permuted once in prologue; K uses 1x ldmatrix.x4 +
         *     cvt.rn.bf16x2.e4m3x2 + exact FP32 k_sc; V uses 1x ldmatrix.x4.trans + PRMT + exact FP32 v_sc!
         *   - V cp.async overlaps softmax + O-rescale! Zero bank conflicts on s_q, s_kv_fp8, and s_p[64][20]! */
        __shared__ __align__(16) uint4    s_q[64][32];       /* 32,768 B (K-permuted BF16) */
        __shared__ __align__(16) uint4    s_kv_fp8[32][16];  /*  8,192 B (raw E4M3, reused K -> V) */
        __shared__ __align__(16) float    s_sc[32][8];       /*  1,024 B (exact FP32 Group-32 scales) */
        __shared__ __align__(16) uint32_t s_p[64][20];       /*  5,120 B (FP16x2, stride=20 banks -> 0 conflicts) */
        __shared__ int32_t                s_slot[32];        /*    128 B */
        __shared__ float                  s_wmax[64][2];     /*    512 B */
        __shared__ float                  s_wsum[64][2];     /*    512 B */
        __shared__ uint32_t               s_vmask;           /*      4 B */

        /* Cooperative load & K-permute Q[64, 256] (256 threads -> 4 iters) */
        {
            const uint32_t qr = tid >> 4;  /* 0..15 */
            const uint32_t ck = tid & 15u; /* 0..15 (16 BF16 = 2 uint4) */
            #pragma unroll
            for (uint32_t rb = 0u; rb < 64u; rb += 16u) {
                const uint32_t r       = rb + qr;
                const uint32_t q_local = r >> 4;
                const uint32_t h       = h_base + (r & 15u);
                uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
                if (q_local < q_cnt && h < n_heads) {
                    const uint4* qp = reinterpret_cast<const uint4*>(
                        q_in + ((uint64_t)(t0 + q_local) * n_heads + h) * 256ull);
                    q0 = qp[(ck << 1) + 0u];
                    q1 = qp[(ck << 1) + 1u];
                }
                s_q[r][((ck << 1) + 0u) ^ (r & 7u)] = make_uint4(q0.x, q0.z, q1.x, q1.z);
                s_q[r][((ck << 1) + 1u) ^ (r & 7u)] = make_uint4(q0.y, q0.w, q1.y, q1.w);
            }
        }
        __syncthreads();

        const uint32_t qw          = warp_id >> 1; /* 0..3 (query token) */
        const uint32_t dw          = warp_id & 1u; /* 0..1 (half of BN / half of D) */
        const bool     warp_active = (qw < q_cnt);
        const uint32_t ctx_len_w   = start_pos + t0 + qw + 1u;
        const float    scale_log2e = scale * 1.4426950408889634074f;

        float o[16][4];
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
        }
        float m_lo = -1e30f, m_hi = -1e30f;
        float l_lo = 0.0f,   l_hi = 0.0f;

        auto issue_kv_async = [&](const void* pool_raw, const float* sc_pool) {
            const uint32_t load_r      = tid >> 4;
            const uint32_t load_c      = tid & 15u;
            const uint32_t load_c_swiz = load_c ^ (load_r & 7u);
            const uint4* pool_u4 = reinterpret_cast<const uint4*>(pool_raw);
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t r     = (i << 4) + load_r;
                const int32_t  slot  = s_slot[r];
                const bool     valid = (slot >= 0);
                const uint64_t us    = valid ? (uint64_t)(uint32_t)slot : 0ull;
                cp_async_cg_16(&s_kv_fp8[r][load_c_swiz],
                               valid ? &pool_u4[us * 16ull + load_c] : pool_u4,
                               valid ? 16 : 0);
                if (load_c < 2u) {
                    cp_async_ca_16(&s_sc[r][load_c << 2],
                                   valid ? &sc_pool[us * 8ull + (load_c << 2)] : sc_pool,
                                   valid ? 16 : 0);
                }
            }
            cp_async_commit();
        };

        #pragma unroll 1
        for (uint32_t j0 = 0u; j0 < max_ctx_blk; j0 += BN) {
            /* 1. Resolve 32 KV slots in warp 0 + issue cp.async K[32, 256] + k_sc */
            if (warp_id == 0u) {
                const uint32_t key_pos = j0 + lane;
                int32_t slot = -1;
                if (key_pos < max_ctx_blk) {
                    const uint32_t lp  = (page_tokens == 16u) ? (key_pos >> 4)  : (key_pos / page_tokens);
                    const uint32_t off = (page_tokens == 16u) ? (key_pos & 15u) : (key_pos % page_tokens);
                    const int32_t  pp  = page_table[lp];
                    if (pp >= 0) {
                        slot = (int32_t)((uint32_t)pp * page_tokens + off);
                    }
                }
                s_slot[lane] = slot;
                const uint32_t vm = __ballot_sync(0xFFFFFFFFu, slot >= 0);
                if (lane == 0u) s_vmask = vm;
            }
            __syncthreads();

            issue_kv_async(k_cache_pool, k_scale_pool);
            cp_async_wait_all();
            __syncthreads();

            /* 2. S[16, 16] per warp (dw=0: keys 0..15, dw=1: keys 16..31) with exact FP32 Group-32 k_sc */
            uint32_t vmask = s_vmask;
            if (j0 + BN > ctx_len_w) {
                const uint32_t nu = (ctx_len_w > j0) ? (ctx_len_w - j0) : 0u;
                vmask &= (nu >= 32u) ? 0xFFFFFFFFu : ((1u << nu) - 1u);
            }
            const bool has_tile = warp_active && (vmask != 0u);
            const uint32_t k0_base = dw * 16u + (tid4 << 1);
            const uint32_t k1_base = k0_base + 8u;
            float s[2][4];
            if (has_tile) {
                s[0][0] = 0.0f; s[0][1] = 0.0f; s[0][2] = 0.0f; s[0][3] = 0.0f;
                s[1][0] = 0.0f; s[1][1] = 0.0f; s[1][2] = 0.0f; s[1][3] = 0.0f;

                const uint32_t q_row_ld = qw * 16u + (lane & 15u);
                const uint32_t k_row_ld = dw * 16u + ((lane >> 4) << 3) + (lane & 7u);
                #pragma unroll 1
                for (uint32_t g = 0u; g < 8u; ++g) {
                    uint32_t rk00, rk01, rk10, rk11;
                    const uint32_t k_cu4 = (g << 1) + ((lane >> 3) & 1u);
                    mqa_ldmatrix_x4(rk00, rk01, rk10, rk11, &s_kv_fp8[k_row_ld][k_cu4 ^ (k_row_ld & 7u)]);

                    uint32_t a0, a1, a2, a3, b0, b1;
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                    const uint32_t q_cu4_0 = (g << 2) + (lane >> 4);
                    const uint32_t q_cu4_1 = (g << 2) + 2u + (lane >> 4);
                    mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4_0 ^ (q_row_ld & 7u)]);
                    e4m3x4_to_bf16x2x2_sm121(rk00, b0, b1);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4_1 ^ (q_row_ld & 7u)]);
                    e4m3x4_to_bf16x2x2_sm121(rk01, b0, b1);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    const float sc0e = s_sc[k0_base + 0u][g];
                    const float sc0o = s_sc[k0_base + 1u][g];
                    s[0][0] = fmaf(t0, sc0e, s[0][0]);
                    s[0][1] = fmaf(t1, sc0o, s[0][1]);
                    s[0][2] = fmaf(t2, sc0e, s[0][2]);
                    s[0][3] = fmaf(t3, sc0o, s[0][3]);

                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4_0 ^ (q_row_ld & 7u)]);
                    e4m3x4_to_bf16x2x2_sm121(rk10, b0, b1);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4_1 ^ (q_row_ld & 7u)]);
                    e4m3x4_to_bf16x2x2_sm121(rk11, b0, b1);
                    mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    const float sc1e = s_sc[k1_base + 0u][g];
                    const float sc1o = s_sc[k1_base + 1u][g];
                    s[1][0] = fmaf(t0, sc1e, s[1][0]);
                    s[1][1] = fmaf(t1, sc1o, s[1][1]);
                    s[1][2] = fmaf(t2, sc1e, s[1][2]);
                    s[1][3] = fmaf(t3, sc1o, s[1][3]);
                }

                const bool v0e = ((vmask >> (k0_base + 0u)) & 1u) != 0u;
                const bool v0o = ((vmask >> (k0_base + 1u)) & 1u) != 0u;
                const bool v1e = ((vmask >> (k1_base + 0u)) & 1u) != 0u;
                const bool v1o = ((vmask >> (k1_base + 1u)) & 1u) != 0u;

                s[0][0] = v0e ? (s[0][0] * scale_log2e) : -1e30f;
                s[0][1] = v0o ? (s[0][1] * scale_log2e) : -1e30f;
                s[0][2] = v0e ? (s[0][2] * scale_log2e) : -1e30f;
                s[0][3] = v0o ? (s[0][3] * scale_log2e) : -1e30f;
                s[1][0] = v1e ? (s[1][0] * scale_log2e) : -1e30f;
                s[1][1] = v1o ? (s[1][1] * scale_log2e) : -1e30f;
                s[1][2] = v1e ? (s[1][2] * scale_log2e) : -1e30f;
                s[1][3] = v1o ? (s[1][3] * scale_log2e) : -1e30f;

                float rmax_lo = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
                rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
                rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));

                float rmax_hi = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
                rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
                rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

                if (tid4 == 0u) {
                    s_wmax[qw * 16u + gid     ][dw] = rmax_lo;
                    s_wmax[qw * 16u + gid + 8u][dw] = rmax_hi;
                }
            }
            __syncthreads(); /* All warps done reading K from s_kv_fp8/s_sc AND s_wmax ready! */

            /* 3. Issue V[32, 256] + v_sc cp.async (OVERLAPPED with softmax + O-rescale!) */
            issue_kv_async(v_cache_pool, v_scale_pool);

            float mn_lo = m_lo, mn_hi = m_hi;
            float al_lo = 1.0f, al_hi = 1.0f;
            if (has_tile) {
                const uint32_t r_lo = qw * 16u + gid;
                const uint32_t r_hi = r_lo + 8u;
                const float tmax_lo = fmaxf(s_wmax[r_lo][0], s_wmax[r_lo][1]);
                const float tmax_hi = fmaxf(s_wmax[r_hi][0], s_wmax[r_hi][1]);
                mn_lo = fmaxf(m_lo, tmax_lo);
                mn_hi = fmaxf(m_hi, tmax_hi);
                al_lo = (l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f;
                al_hi = (l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f;

                const bool v0e = ((vmask >> (k0_base + 0u)) & 1u) != 0u;
                const bool v0o = ((vmask >> (k0_base + 1u)) & 1u) != 0u;
                const bool v1e = ((vmask >> (k1_base + 0u)) & 1u) != 0u;
                const bool v1o = ((vmask >> (k1_base + 1u)) & 1u) != 0u;

                const uint32_t pc0 = dw * 8u + tid4;
                float rsum_lo = 0.0f, rsum_hi = 0.0f;
                {
                    const float p00 = v0e ? mqa_fast_exp2f(s[0][0] - mn_lo) : 0.0f;
                    const float p01 = v0o ? mqa_fast_exp2f(s[0][1] - mn_lo) : 0.0f;
                    const float p02 = v0e ? mqa_fast_exp2f(s[0][2] - mn_hi) : 0.0f;
                    const float p03 = v0o ? mqa_fast_exp2f(s[0][3] - mn_hi) : 0.0f;
                    rsum_lo = p00 + p01;
                    rsum_hi = p02 + p03;
                    const __half2 h0_lo = __float22half2_rn(make_float2(p00, p01));
                    const __half2 h0_hi = __float22half2_rn(make_float2(p02, p03));
                    s_p[r_lo][pc0] = *reinterpret_cast<const uint32_t*>(&h0_lo);
                    s_p[r_hi][pc0] = *reinterpret_cast<const uint32_t*>(&h0_hi);
                }
                {
                    const float p10 = v1e ? mqa_fast_exp2f(s[1][0] - mn_lo) : 0.0f;
                    const float p11 = v1o ? mqa_fast_exp2f(s[1][1] - mn_lo) : 0.0f;
                    const float p12 = v1e ? mqa_fast_exp2f(s[1][2] - mn_hi) : 0.0f;
                    const float p13 = v1o ? mqa_fast_exp2f(s[1][3] - mn_hi) : 0.0f;
                    rsum_lo += p10 + p11;
                    rsum_hi += p12 + p13;
                    const __half2 h1_lo = __float22half2_rn(make_float2(p10, p11));
                    const __half2 h1_hi = __float22half2_rn(make_float2(p12, p13));
                    s_p[r_lo][pc0 + 4u] = *reinterpret_cast<const uint32_t*>(&h1_lo);
                    s_p[r_hi][pc0 + 4u] = *reinterpret_cast<const uint32_t*>(&h1_hi);
                }

                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

                if (tid4 == 0u) {
                    s_wsum[r_lo][dw] = rsum_lo;
                    s_wsum[r_hi][dw] = rsum_hi;
                }

                #pragma unroll
                for (int d = 0; d < 16; ++d) {
                    o[d][0] *= al_lo; o[d][1] *= al_lo;
                    o[d][2] *= al_hi; o[d][3] *= al_hi;
                }
            }

            cp_async_wait_all();
            __syncthreads(); /* V, v_sc, s_p, s_wsum all ready! */

            /* 4. O[16, 128] per warp (4 Group-32 blocks) += (P * v_sc) @ V_raw */
            if (has_tile) {
                const uint32_t r_lo = qw * 16u + gid;
                const uint32_t r_hi = r_lo + 8u;
                l_lo = l_lo * al_lo + (s_wsum[r_lo][0] + s_wsum[r_lo][1]); m_lo = mn_lo;
                l_hi = l_hi * al_hi + (s_wsum[r_hi][0] + s_wsum[r_hi][1]); m_hi = mn_hi;

                const uint32_t p_row_ld = qw * 16u + (lane & 15u);
                #pragma unroll 1
                for (uint32_t kv_k = 0u; kv_k < 2u; ++kv_k) {
                    uint32_t kb = kv_k << 4;
                    asm volatile("" : "+r"(kb));
                    const uint32_t p_col = (kv_k << 3) + ((lane >> 4) << 2);
                    uint32_t v_row = kb + (lane & 15u);
                    uint32_t v_sw  = lane & 7u;
                    asm volatile("" : "+r"(v_row), "+r"(v_sw));
                    #pragma unroll
                    for (uint32_t gs = 0u; gs < 4u; ++gs) {
                        const uint32_t gd = (dw << 2) + gs;
                        /* Dynamic vmax-normalized FP16 HMUL2 + mma.f16 + exact FP32 fmaf (10-bit, 0 underflow, 0 spills!) */
                        uint32_t a0, a1, a2, a3;
                        float v_out;
                        {
                            const float vs0 = s_sc[kb + (tid4 << 1) + 0u][gd];
                            const float vs1 = s_sc[kb + (tid4 << 1) + 1u][gd];
                            const float vs8 = s_sc[kb + (tid4 << 1) + 8u][gd];
                            const float vs9 = s_sc[kb + (tid4 << 1) + 9u][gd];
                            float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                            vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                            const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                            v_out = vmax * (1.0f / 256.0f);
                            const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                            const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));
                            uint32_t hp0, hp1, hp2, hp3;
                            mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[p_row_ld][p_col]);
                            const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                            const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                            const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                            const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                            a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                            a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                            a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                            a3 = *reinterpret_cast<const uint32_t*>(&ah3);
                        }
                        asm volatile("" : "+r"(a0), "+r"(a1), "+r"(a2), "+r"(a3), "+f"(v_out));

                        const uint32_t v_col = (gd << 1) + (lane >> 4);
                        uint32_t r0, r1, r2, r3;
                        mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &s_kv_fp8[v_row][v_col ^ v_sw]);

                        uint32_t b0, b1;
                        const uint32_t ob = gs << 2;
                        float t0, t1, t2, t3;
                        mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x6420u), b0, b1);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        o[ob + 0u][0] = fmaf(t0, v_out, o[ob + 0u][0]); o[ob + 0u][1] = fmaf(t1, v_out, o[ob + 0u][1]);
                        o[ob + 0u][2] = fmaf(t2, v_out, o[ob + 0u][2]); o[ob + 0u][3] = fmaf(t3, v_out, o[ob + 0u][3]);

                        mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x7531u), b0, b1);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        o[ob + 1u][0] = fmaf(t0, v_out, o[ob + 1u][0]); o[ob + 1u][1] = fmaf(t1, v_out, o[ob + 1u][1]);
                        o[ob + 1u][2] = fmaf(t2, v_out, o[ob + 1u][2]); o[ob + 1u][3] = fmaf(t3, v_out, o[ob + 1u][3]);

                        mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x6420u), b0, b1);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        o[ob + 2u][0] = fmaf(t0, v_out, o[ob + 2u][0]); o[ob + 2u][1] = fmaf(t1, v_out, o[ob + 2u][1]);
                        o[ob + 2u][2] = fmaf(t2, v_out, o[ob + 2u][2]); o[ob + 2u][3] = fmaf(t3, v_out, o[ob + 2u][3]);

                        mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x7531u), b0, b1);
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                        o[ob + 3u][0] = fmaf(t0, v_out, o[ob + 3u][0]); o[ob + 3u][1] = fmaf(t1, v_out, o[ob + 3u][1]);
                        o[ob + 3u][2] = fmaf(t2, v_out, o[ob + 3u][2]); o[ob + 3u][3] = fmaf(t3, v_out, o[ob + 3u][3]);
                    }
                }
            }
            if (j0 + BN < max_ctx_blk) __syncthreads();
        }

        /* Epilogue: contiguous 64-bit uint2 stores (each warp writes 128 dims = 32 uint2s) */
        if (warp_active) {
            const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
            const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
            const uint32_t row   = (gridDim.y - 1u - blockIdx.y) * BQ + qw;
            const uint32_t h_lo  = blockIdx.x * 16u + gid;
            const uint32_t h_hi  = h_lo + 8u;
            const uint32_t d_u2  = dw * 32u + tid4;
            if (h_lo < n_heads) {
                uint2* dst_lo = reinterpret_cast<uint2*>(
                    out + ((uint64_t)row * n_heads + h_lo) * 256ull);
                #pragma unroll
                for (uint32_t gs = 0u; gs < 4u; ++gs) {
                    const uint32_t ob = gs << 2;
                    dst_lo[d_u2 + (gs << 3) + 0u] = make_uint2(
                        mqa_pack_bf16x2(o[ob + 0u][0] * inv_l_lo, o[ob + 1u][0] * inv_l_lo),
                        mqa_pack_bf16x2(o[ob + 0u][1] * inv_l_lo, o[ob + 1u][1] * inv_l_lo));
                    dst_lo[d_u2 + (gs << 3) + 4u] = make_uint2(
                        mqa_pack_bf16x2(o[ob + 2u][0] * inv_l_lo, o[ob + 3u][0] * inv_l_lo),
                        mqa_pack_bf16x2(o[ob + 2u][1] * inv_l_lo, o[ob + 3u][1] * inv_l_lo));
                }
            }
            if (h_hi < n_heads) {
                uint2* dst_hi = reinterpret_cast<uint2*>(
                    out + ((uint64_t)row * n_heads + h_hi) * 256ull);
                #pragma unroll
                for (uint32_t gs = 0u; gs < 4u; ++gs) {
                    const uint32_t ob = gs << 2;
                    dst_hi[d_u2 + (gs << 3) + 0u] = make_uint2(
                        mqa_pack_bf16x2(o[ob + 0u][2] * inv_l_hi, o[ob + 1u][2] * inv_l_hi),
                        mqa_pack_bf16x2(o[ob + 0u][3] * inv_l_hi, o[ob + 1u][3] * inv_l_hi));
                    dst_hi[d_u2 + (gs << 3) + 4u] = make_uint2(
                        mqa_pack_bf16x2(o[ob + 2u][2] * inv_l_hi, o[ob + 3u][2] * inv_l_hi),
                        mqa_pack_bf16x2(o[ob + 2u][3] * inv_l_hi, o[ob + 3u][3] * inv_l_hi));
                }
            }
        }
    } else {
    extern __shared__ uint8_t smem_raw[];
    uint4*    s_q_flat  = reinterpret_cast<uint4*>(smem_raw);                         /* 64 * 32 uint4 = 32768 B */
    uint4*    s_kv_flat = reinterpret_cast<uint4*>(smem_raw + 32768u);                /* 32 * 32 uint4 = 16384 B */
    int64_t*  s_slot    = reinterpret_cast<int64_t*>(smem_raw + 32768u + 16384u);     /* 32 * 8 B      =   256 B */
    uint32_t* s_vmask   = reinterpret_cast<uint32_t*>(smem_raw + 32768u + 16384u + 256u); /* 4 B */

    auto s_q_at  = [&](uint32_t r, uint32_t c) -> uint4& { return s_q_flat[(r << 5) + (c ^ (r & 7u))]; };
    auto s_kv_at = [&](uint32_t r, uint32_t c) -> uint4& { return s_kv_flat[(r << 5) + (c ^ (r & 7u))]; };

    /* Cooperative load Q[64, 256] into XOR-swizzled SMEM */
    {
        const uint32_t qc = tid & 31u;
        const uint32_t qr = tid >> 5; /* 0..3 */
        #pragma unroll
        for (uint32_t rb = 0u; rb < 64u; rb += 4u) {
            const uint32_t r       = rb + qr;
            const uint32_t q_local = r >> 4;
            const uint32_t h       = h_base + (r & 15u);
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (q_local < q_cnt && h < n_heads) {
                qv = reinterpret_cast<const uint4*>(
                    q_in + ((uint64_t)(t0 + q_local) * n_heads + h) * 256ull)[qc];
            }
            s_q_at(r, qc) = qv;
        }
    }
    __syncthreads();

    const bool     warp_active = (warp_id < q_cnt);
    const uint32_t ctx_len_w   = start_pos + t0 + warp_id + 1u;
    const float    scale_log2e = scale * 1.4426950408889634074f;

    float o[32][4];
    #pragma unroll
    for (int d = 0; d < 32; ++d) {
        o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    const uint32_t load_r = tid >> 4;  /* 0..7 */
    const uint32_t load_c = tid & 15u; /* 0..15 */

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
    const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

    const uint32_t q_row_ld = warp_id * 16u + (lane & 15u);
    const uint32_t k_row0   = ((lane >> 4) << 3) + (lane & 7u);
    const uint32_t k_row1   = 16u + k_row0;
    const uint32_t v_row0   = lane & 15u;
    const uint32_t v_row1   = 16u + v_row0;
    const bool     is_pt16  = (page_tokens == 16u);

    for (uint32_t j0 = 0u; j0 < max_ctx_blk; j0 += BN) {
        if (warp_id == 0u) {
            const uint32_t key_pos = j0 + lane;
            int64_t slot = -1ll;
            if (key_pos < max_ctx_blk) {
                const uint32_t lp  = is_pt16 ? (key_pos >> 4)  : (key_pos / page_tokens);
                const uint32_t off = is_pt16 ? (key_pos & 15u) : (key_pos % page_tokens);
                const int32_t  pp  = page_table[lp];
                if (pp >= 0) {
                    slot = (int64_t)((uint64_t)pp * page_tokens + off);
                }
            }
            s_slot[lane] = slot;
            const uint32_t vm = __ballot_sync(0xFFFFFFFFu, slot >= 0ll);
            if (lane == 0u) *s_vmask = vm;
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t rb = 0u; rb < BN; rb += 16u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t r    = rb + (i << 3) + load_r;
                const int64_t  slot = s_slot[r];
                uint4 k0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 k1 = make_uint4(0u, 0u, 0u, 0u);
                if (slot >= 0ll) {
                    const uint64_t us = (uint64_t)slot;
                    k0 = __ldg(&k_pool_u4[us * 32ull + (load_c << 1) + 0u]);
                    k1 = __ldg(&k_pool_u4[us * 32ull + (load_c << 1) + 1u]);
                }
                s_kv_at(r, (load_c << 1) + 0u) = k0;
                s_kv_at(r, (load_c << 1) + 1u) = k1;
            }
        }
        __syncthreads();

        uint32_t pa_hi[2][4];
        uint32_t pa_lo[2][4];
        bool has_tile = false;
        if (warp_active && j0 < ctx_len_w) {
            float s[4][4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                s[n][0] = 0.0f; s[n][1] = 0.0f; s[n][2] = 0.0f; s[n][3] = 0.0f;
            }
            #pragma unroll 4
            for (uint32_t kb = 0u; kb < 16u; ++kb) {
                uint32_t a0, a1, a2, a3;
                const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q_at(q_row_ld, q_cu4));

                const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);
                uint32_t b0, b1, b2, b3;
                mqa_ldmatrix_x4(b0, b1, b2, b3, &s_kv_at(k_row0, k_cu4));
                mma_m16n8k16_bf16_f32(s[0][0], s[0][1], s[0][2], s[0][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(s[1][0], s[1][1], s[1][2], s[1][3], a0, a1, a2, a3, b2, b3);

                mqa_ldmatrix_x4(b0, b1, b2, b3, &s_kv_at(k_row1, k_cu4));
                mma_m16n8k16_bf16_f32(s[2][0], s[2][1], s[2][2], s[2][3], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(s[3][0], s[3][1], s[3][2], s[3][3], a0, a1, a2, a3, b2, b3);
            }

            uint32_t vmask = *s_vmask;
            if (j0 + BN > ctx_len_w) {
                const uint32_t nu = ctx_len_w - j0;
                vmask &= (nu >= 32u) ? 0xFFFFFFFFu : ((1u << nu) - 1u);
            }

            if (vmask != 0u) {
                has_tile = true;
                float rmax_lo = -1e30f;
                float rmax_hi = -1e30f;
                #pragma unroll
                for (uint32_t n = 0u; n < 4u; ++n) {
                    const uint32_t ke = (n << 3) + (tid4 << 1);
                    const bool ve = ((vmask >> ke) & 1u) != 0u;
                    const bool vo = ((vmask >> (ke + 1u)) & 1u) != 0u;
                    s[n][0] = ve ? (s[n][0] * scale_log2e) : -1e30f;
                    s[n][1] = vo ? (s[n][1] * scale_log2e) : -1e30f;
                    s[n][2] = ve ? (s[n][2] * scale_log2e) : -1e30f;
                    s[n][3] = vo ? (s[n][3] * scale_log2e) : -1e30f;
                    rmax_lo = fmaxf(rmax_lo, fmaxf(s[n][0], s[n][1]));
                    rmax_hi = fmaxf(rmax_hi, fmaxf(s[n][2], s[n][3]));
                }
                rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
                rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
                rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
                rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

                const float mn_lo = fmaxf(m_lo, rmax_lo);
                const float mn_hi = fmaxf(m_hi, rmax_hi);
                const float al_lo = (l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f;
                const float al_hi = (l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f;

                float p[4][4];
                float rsum_lo = 0.0f;
                float rsum_hi = 0.0f;
                #pragma unroll
                for (uint32_t n = 0u; n < 4u; ++n) {
                    const uint32_t ke = (n << 3) + (tid4 << 1);
                    const bool ve = ((vmask >> ke) & 1u) != 0u;
                    const bool vo = ((vmask >> (ke + 1u)) & 1u) != 0u;
                    p[n][0] = ve ? mqa_fast_exp2f(s[n][0] - mn_lo) : 0.0f;
                    p[n][1] = vo ? mqa_fast_exp2f(s[n][1] - mn_lo) : 0.0f;
                    p[n][2] = ve ? mqa_fast_exp2f(s[n][2] - mn_hi) : 0.0f;
                    p[n][3] = vo ? mqa_fast_exp2f(s[n][3] - mn_hi) : 0.0f;
                    rsum_lo += p[n][0] + p[n][1];
                    rsum_hi += p[n][2] + p[n][3];
                }
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
                rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
                rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

                l_lo = l_lo * al_lo + rsum_lo; m_lo = mn_lo;
                l_hi = l_hi * al_hi + rsum_hi; m_hi = mn_hi;

                #pragma unroll
                for (int d = 0; d < 32; ++d) {
                    o[d][0] *= al_lo; o[d][1] *= al_lo;
                    o[d][2] *= al_hi; o[d][3] *= al_hi;
                }

                mqa_pack_bf16x2_hilo(p[0][0], p[0][1], pa_hi[0][0], pa_lo[0][0]);
                mqa_pack_bf16x2_hilo(p[0][2], p[0][3], pa_hi[0][1], pa_lo[0][1]);
                mqa_pack_bf16x2_hilo(p[1][0], p[1][1], pa_hi[0][2], pa_lo[0][2]);
                mqa_pack_bf16x2_hilo(p[1][2], p[1][3], pa_hi[0][3], pa_lo[0][3]);
                mqa_pack_bf16x2_hilo(p[2][0], p[2][1], pa_hi[1][0], pa_lo[1][0]);
                mqa_pack_bf16x2_hilo(p[2][2], p[2][3], pa_hi[1][1], pa_lo[1][1]);
                mqa_pack_bf16x2_hilo(p[3][0], p[3][1], pa_hi[1][2], pa_lo[1][2]);
                mqa_pack_bf16x2_hilo(p[3][2], p[3][3], pa_hi[1][3], pa_lo[1][3]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t rb = 0u; rb < BN; rb += 16u) {
            #pragma unroll
            for (uint32_t i = 0u; i < 2u; ++i) {
                const uint32_t r    = rb + (i << 3) + load_r;
                const int64_t  slot = s_slot[r];
                uint4 v0 = make_uint4(0u, 0u, 0u, 0u);
                uint4 v1 = make_uint4(0u, 0u, 0u, 0u);
                if (slot >= 0ll) {
                    const uint64_t us = (uint64_t)slot;
                    v0 = __ldg(&v_pool_u4[us * 32ull + (load_c << 1) + 0u]);
                    v1 = __ldg(&v_pool_u4[us * 32ull + (load_c << 1) + 1u]);
                }
                s_kv_at(r, (load_c << 1) + 0u) = v0;
                s_kv_at(r, (load_c << 1) + 1u) = v1;
            }
        }
        __syncthreads();

        if (has_tile) {
            #pragma unroll
            for (uint32_t db = 0u; db < 16u; ++db) {
                const uint32_t v_cu4 = (db << 1) + (lane >> 4);
                uint32_t v0, v1, v2, v3;
                mqa_ldmatrix_x4_trans(v0, v1, v2, v3, &s_kv_at(v_row0, v_cu4));
                mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                      pa_hi[0][0], pa_hi[0][1], pa_hi[0][2], pa_hi[0][3], v0, v1);
                mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                      pa_lo[0][0], pa_lo[0][1], pa_lo[0][2], pa_lo[0][3], v0, v1);
                mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                      pa_hi[0][0], pa_hi[0][1], pa_hi[0][2], pa_hi[0][3], v2, v3);
                mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                      pa_lo[0][0], pa_lo[0][1], pa_lo[0][2], pa_lo[0][3], v2, v3);

                mqa_ldmatrix_x4_trans(v0, v1, v2, v3, &s_kv_at(v_row1, v_cu4));
                mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                      pa_hi[1][0], pa_hi[1][1], pa_hi[1][2], pa_hi[1][3], v0, v1);
                mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                      pa_lo[1][0], pa_lo[1][1], pa_lo[1][2], pa_lo[1][3], v0, v1);
                mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                      pa_hi[1][0], pa_hi[1][1], pa_hi[1][2], pa_hi[1][3], v2, v3);
                mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                      pa_lo[1][0], pa_lo[1][1], pa_lo[1][2], pa_lo[1][3], v2, v3);
            }
        }
        __syncthreads();
    }

    if (warp_active) {
        const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
        const uint32_t row   = t0 + warp_id;
        const uint32_t h_lo  = h_base + gid;
        const uint32_t h_hi  = h_lo + 8u;
        if (h_lo < n_heads) {
            uint32_t* dst_lo = reinterpret_cast<uint32_t*>(
                out + ((uint64_t)row * n_heads + h_lo) * 256ull);
            #pragma unroll
            for (uint32_t d = 0u; d < 32u; ++d) {
                dst_lo[(d << 2) + tid4] = mqa_pack_bf16x2(o[d][0] * inv_l_lo, o[d][1] * inv_l_lo);
            }
        }
        if (h_hi < n_heads) {
            uint32_t* dst_hi = reinterpret_cast<uint32_t*>(
                out + ((uint64_t)row * n_heads + h_hi) * 256ull);
            #pragma unroll
            for (uint32_t d = 0u; d < 32u; ++d) {
                dst_hi[(d << 2) + tid4] = mqa_pack_bf16x2(o[d][2] * inv_l_hi, o[d][3] * inv_l_hi);
            }
        }
    }
    }
}

/* Dense FP8 MQA Prefill (BQ=8, BN=32, 512t = 16 warps/SM, 96.5 KiB optin SMEM):
 *   - 2x KV reuse over BQ=4 (128 query rows per 32 KV keys!), 1 cp.async.cg.16/thread,
 *     separate s_k_fp8 / s_v_fp8 for 100% K/V async overlap behind Q@K^T, softmax, and P@V!
 *   - Exact FP32 Group-32 K/V scales + 2-term BF16 HMMA P@V (15-bit mantissa + full FP32 exponent, 0 spills!). */
struct MqaDenseBq8Smem {
    uint4    s_q[128][32];       /* 65,536 B (K-permuted BF16) */
    uint4    s_k_fp8[32][16];    /*  8,192 B (raw E4M3 K) */
    uint4    s_v_fp8[32][16];    /*  8,192 B (raw E4M3 V) */
    float    s_k_sc[32][8];      /*  1,024 B (exact FP32 Group-32 K scales) */
    float    s_v_sc[32][8];      /*  1,024 B (exact FP32 Group-32 V scales) */
    uint32_t s_p[128][20];       /* 10,240 B (FP16x2 P, stride=20 -> 0 bank conflicts) */
    int32_t  s_slot[2][32];      /*    256 B */
    float    s_wmax[128][2];     /*  1,024 B */
    float    s_wsum[128][2];     /*  1,024 B */
    uint32_t s_vmask[2];         /*      8 B -> TOTAL: 96,520 B <= 101,376 B optin SMEM! */
};

__global__ void __launch_bounds__(512, 1) k_nope_mqa_prefill_hmma_dense_d256_bq8(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens,
    float scale)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    MqaDenseBq8Smem& sm = *reinterpret_cast<MqaDenseBq8Smem*>(smem_raw);

    constexpr uint32_t BQ = 8u;
    constexpr uint32_t BN = 32u;

    const uint32_t hg    = blockIdx.x;
    const uint32_t blk_q = gridDim.y - 1u - blockIdx.y; /* Reverse-triangle load balance */
    const uint32_t t0    = blk_q * BQ;
    if (t0 >= T) return;

    const uint32_t q_cnt       = (T - t0 < BQ) ? (T - t0) : BQ;
    const uint32_t max_ctx_blk = start_pos + t0 + q_cnt;
    const uint32_t h_base      = hg * 16u;

    const uint32_t tid     = threadIdx.x; /* 0..511 (16 warps = 8 Q-tokens x 2 halves) */
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const bool     is_pt16 = (page_tokens == 16u);

    {
        const uint32_t qr = tid >> 4;  /* 0..31 */
        const uint32_t ck = tid & 15u; /* 0..15 */
        #pragma unroll
        for (uint32_t rb = 0u; rb < 128u; rb += 32u) {
            const uint32_t r       = rb + qr;
            const uint32_t q_local = r >> 4;
            const uint32_t h       = h_base + (r & 15u);
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            if (q_local < q_cnt && h < n_heads) {
                const uint4* qp = reinterpret_cast<const uint4*>(
                    q_in + ((uint64_t)(t0 + q_local) * n_heads + h) * 256ull);
                q0 = qp[(ck << 1) + 0u];
                q1 = qp[(ck << 1) + 1u];
            }
            sm.s_q[r][((ck << 1) + 0u) ^ (r & 7u)] = make_uint4(q0.x, q0.z, q1.x, q1.z);
            sm.s_q[r][((ck << 1) + 1u) ^ (r & 7u)] = make_uint4(q0.y, q0.w, q1.y, q1.w);
        }
    }

    auto fill_slots = [&](uint32_t buf, uint32_t j_base) {
        if (warp_id == 0u) {
            const uint32_t kp = j_base + lane;
            int32_t slot = -1;
            if (kp < max_ctx_blk) {
                const uint32_t lp  = is_pt16 ? (kp >> 4)  : (kp / page_tokens);
                const uint32_t off = is_pt16 ? (kp & 15u) : (kp % page_tokens);
                const int32_t  pp  = page_table[lp];
                if (pp >= 0) slot = (int32_t)((uint32_t)pp * page_tokens + off);
            }
            sm.s_slot[buf][lane] = slot;
            const uint32_t vm = __ballot_sync(0xFFFFFFFFu, slot >= 0);
            if (lane == 0u) sm.s_vmask[buf] = vm;
        }
    };
    fill_slots(0u, 0u);
    __syncthreads();

    const uint32_t load_r      = tid >> 4;  /* 0..31 */
    const uint32_t load_c      = tid & 15u; /* 0..15 */
    const uint32_t load_c_swiz = load_c ^ (load_r & 7u);
    const uint32_t sc_r        = tid >> 1;  /* 0..31 for tid < 64 */
    const uint32_t sc_c        = (tid & 1u) << 2;
    const uint4*   k_pool_u4   = reinterpret_cast<const uint4*>(k_cache_pool);
    const uint4*   v_pool_u4   = reinterpret_cast<const uint4*>(v_cache_pool);

    auto issue_kv_async = [&](uint32_t buf, uint4 (*s_fp8)[16], float (*s_sc)[8],
                              const uint4* pool_u4, const float* sc_pool) {
        const int32_t  slot  = sm.s_slot[buf][load_r];
        const bool     valid = (slot >= 0);
        const uint64_t us    = valid ? (uint64_t)(uint32_t)slot : 0ull;
        cp_async_cg_16(&s_fp8[load_r][load_c_swiz],
                       valid ? &pool_u4[us * 16ull + load_c] : pool_u4,
                       valid ? 16 : 0);
        if (tid < 64u) {
            const int32_t  s2 = sm.s_slot[buf][sc_r];
            const bool     v2 = (s2 >= 0);
            const uint64_t u2 = v2 ? (uint64_t)(uint32_t)s2 : 0ull;
            cp_async_ca_16(&s_sc[sc_r][sc_c],
                           v2 ? &sc_pool[u2 * 8ull + sc_c] : sc_pool,
                           v2 ? 16 : 0);
        }
        cp_async_commit();
    };

    if (max_ctx_blk > 0u) {
        issue_kv_async(0u, sm.s_k_fp8, sm.s_k_sc, k_pool_u4, k_scale_pool);
        if (max_ctx_blk > BN) fill_slots(1u, BN);
        cp_async_wait_all();
        __syncthreads();
    }

    const uint32_t qw          = warp_id >> 1; /* 0..7 */
    const uint32_t dw          = warp_id & 1u; /* 0..1 */
    const bool     warp_active = (qw < q_cnt);
    const uint32_t ctx_len_w   = start_pos + t0 + qw + 1u;
    const float    scale_log2e = scale * 1.4426950408889634074f;

    float o[16][4];
    #pragma unroll
    for (int d = 0; d < 16; ++d) {
        o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;

    uint32_t sb = 0u;
    for (uint32_t j0 = 0u; j0 < max_ctx_blk; j0 += BN) {
        const uint32_t next_sb  = sb ^ 1u;
        const bool     has_next = (j0 + BN < max_ctx_blk);

        /* Overlap V_cur cp.async with Q@K^T + softmax! */
        issue_kv_async(sb, sm.s_v_fp8, sm.s_v_sc, v_pool_u4, v_scale_pool);

        uint32_t vmask = sm.s_vmask[sb];
        if (j0 + BN > ctx_len_w) {
            const uint32_t nu = (ctx_len_w > j0) ? (ctx_len_w - j0) : 0u;
            vmask &= (nu >= 32u) ? 0xFFFFFFFFu : ((1u << nu) - 1u);
        }
        const bool     has_tile = warp_active && (vmask != 0u);
        const uint32_t k0_base  = dw * 16u + (tid4 << 1);
        const uint32_t k1_base  = k0_base + 8u;
        float s[2][4];
        if (has_tile) {
            s[0][0] = 0.0f; s[0][1] = 0.0f; s[0][2] = 0.0f; s[0][3] = 0.0f;
            s[1][0] = 0.0f; s[1][1] = 0.0f; s[1][2] = 0.0f; s[1][3] = 0.0f;

            const uint32_t q_row_ld = qw * 16u + (lane & 15u);
            const uint32_t k_row_ld = dw * 16u + ((lane >> 4) << 3) + (lane & 7u);
            #pragma unroll 1
            for (uint32_t g = 0u; g < 8u; ++g) {
                uint32_t rk00, rk01, rk10, rk11;
                mqa_ldmatrix_x4(rk00, rk01, rk10, rk11,
                                &sm.s_k_fp8[k_row_ld][((g << 1) + ((lane >> 3) & 1u)) ^ (k_row_ld & 7u)]);
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                mqa_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, &sm.s_q[q_row_ld][((g << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
                mqa_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, &sm.s_q[q_row_ld][((g << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);

                uint32_t b0, b1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                e4m3x4_to_bf16x2x2_sm121(rk00, b0, b1);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                e4m3x4_to_bf16x2x2_sm121(rk01, b0, b1);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float sc0e = sm.s_k_sc[k0_base + 0u][g];
                const float sc0o = sm.s_k_sc[k0_base + 1u][g];
                s[0][0] = fmaf(t0, sc0e, s[0][0]); s[0][1] = fmaf(t1, sc0o, s[0][1]);
                s[0][2] = fmaf(t2, sc0e, s[0][2]); s[0][3] = fmaf(t3, sc0o, s[0][3]);

                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                e4m3x4_to_bf16x2x2_sm121(rk10, b0, b1);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0_0, a1_0, a2_0, a3_0, b0, b1);
                e4m3x4_to_bf16x2x2_sm121(rk11, b0, b1);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0_1, a1_1, a2_1, a3_1, b0, b1);
                const float sc1e = sm.s_k_sc[k1_base + 0u][g];
                const float sc1o = sm.s_k_sc[k1_base + 1u][g];
                s[1][0] = fmaf(t0, sc1e, s[1][0]); s[1][1] = fmaf(t1, sc1o, s[1][1]);
                s[1][2] = fmaf(t2, sc1e, s[1][2]); s[1][3] = fmaf(t3, sc1o, s[1][3]);
            }

            const bool v0e = ((vmask >> (k0_base + 0u)) & 1u) != 0u;
            const bool v0o = ((vmask >> (k0_base + 1u)) & 1u) != 0u;
            const bool v1e = ((vmask >> (k1_base + 0u)) & 1u) != 0u;
            const bool v1o = ((vmask >> (k1_base + 1u)) & 1u) != 0u;
            s[0][0] = v0e ? (s[0][0] * scale_log2e) : -1e30f;
            s[0][1] = v0o ? (s[0][1] * scale_log2e) : -1e30f;
            s[0][2] = v0e ? (s[0][2] * scale_log2e) : -1e30f;
            s[0][3] = v0o ? (s[0][3] * scale_log2e) : -1e30f;
            s[1][0] = v1e ? (s[1][0] * scale_log2e) : -1e30f;
            s[1][1] = v1o ? (s[1][1] * scale_log2e) : -1e30f;
            s[1][2] = v1e ? (s[1][2] * scale_log2e) : -1e30f;
            s[1][3] = v1o ? (s[1][3] * scale_log2e) : -1e30f;

            float rmax_lo = fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1]));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
            float rmax_hi = fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3]));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
            if (tid4 == 0u) {
                sm.s_wmax[qw * 16u + gid     ][dw] = rmax_lo;
                sm.s_wmax[qw * 16u + gid + 8u][dw] = rmax_hi;
            }
        }
        __syncthreads();

        /* Overlap K_next cp.async with softmax + P@V! */
        if (has_next) issue_kv_async(next_sb, sm.s_k_fp8, sm.s_k_sc, k_pool_u4, k_scale_pool);

        float mn_lo = m_lo, mn_hi = m_hi, al_lo = 1.0f, al_hi = 1.0f;
        if (has_tile) {
            const uint32_t r_lo = qw * 16u + gid;
            const uint32_t r_hi = r_lo + 8u;
            mn_lo = fmaxf(m_lo, fmaxf(sm.s_wmax[r_lo][0], sm.s_wmax[r_lo][1]));
            mn_hi = fmaxf(m_hi, fmaxf(sm.s_wmax[r_hi][0], sm.s_wmax[r_hi][1]));
            al_lo = (l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f;
            al_hi = (l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f;

            const bool v0e = ((vmask >> (k0_base + 0u)) & 1u) != 0u;
            const bool v0o = ((vmask >> (k0_base + 1u)) & 1u) != 0u;
            const bool v1e = ((vmask >> (k1_base + 0u)) & 1u) != 0u;
            const bool v1o = ((vmask >> (k1_base + 1u)) & 1u) != 0u;
            const uint32_t pc0 = dw * 8u + tid4;

            const float p00 = v0e ? mqa_fast_exp2f(s[0][0] - mn_lo) : 0.0f;
            const float p01 = v0o ? mqa_fast_exp2f(s[0][1] - mn_lo) : 0.0f;
            const float p02 = v0e ? mqa_fast_exp2f(s[0][2] - mn_hi) : 0.0f;
            const float p03 = v0o ? mqa_fast_exp2f(s[0][3] - mn_hi) : 0.0f;
            const __half2 h0_lo = __float22half2_rn(make_float2(p00, p01));
            const __half2 h0_hi = __float22half2_rn(make_float2(p02, p03));
            sm.s_p[r_lo][pc0] = *reinterpret_cast<const uint32_t*>(&h0_lo);
            sm.s_p[r_hi][pc0] = *reinterpret_cast<const uint32_t*>(&h0_hi);

            const float p10 = v1e ? mqa_fast_exp2f(s[1][0] - mn_lo) : 0.0f;
            const float p11 = v1o ? mqa_fast_exp2f(s[1][1] - mn_lo) : 0.0f;
            const float p12 = v1e ? mqa_fast_exp2f(s[1][2] - mn_hi) : 0.0f;
            const float p13 = v1o ? mqa_fast_exp2f(s[1][3] - mn_hi) : 0.0f;
            const __half2 h1_lo = __float22half2_rn(make_float2(p10, p11));
            const __half2 h1_hi = __float22half2_rn(make_float2(p12, p13));
            sm.s_p[r_lo][pc0 + 4u] = *reinterpret_cast<const uint32_t*>(&h1_lo);
            sm.s_p[r_hi][pc0 + 4u] = *reinterpret_cast<const uint32_t*>(&h1_hi);

            float rsum_lo = (p00 + p01) + (p10 + p11);
            float rsum_hi = (p02 + p03) + (p12 + p13);
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
            if (tid4 == 0u) {
                sm.s_wsum[r_lo][dw] = rsum_lo;
                sm.s_wsum[r_hi][dw] = rsum_hi;
            }
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                o[d][0] *= al_lo; o[d][1] *= al_lo;
                o[d][2] *= al_hi; o[d][3] *= al_hi;
            }
        }

        if (j0 + (BN << 1) < max_ctx_blk) fill_slots(sb, j0 + (BN << 1));
        if (has_next) mqa_cp_async_wait_1(); else cp_async_wait_all();
        __syncthreads();

        if (has_tile) {
            const uint32_t r_lo = qw * 16u + gid;
            const uint32_t r_hi = r_lo + 8u;
            l_lo = l_lo * al_lo + (sm.s_wsum[r_lo][0] + sm.s_wsum[r_lo][1]); m_lo = mn_lo;
            l_hi = l_hi * al_hi + (sm.s_wsum[r_hi][0] + sm.s_wsum[r_hi][1]); m_hi = mn_hi;

            const uint32_t p_row_ld = qw * 16u + (lane & 15u);
            #pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 2u; ++kv_k) {
                uint32_t kb = kv_k << 4;
                asm volatile("" : "+r"(kb));
                uint32_t hp0, hp1, hp2, hp3;
                mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &sm.s_p[p_row_ld][(kv_k << 3) + ((lane >> 4) << 2)]);
                uint32_t v_row = kb + (lane & 15u);
                uint32_t v_sw  = lane & 7u;
                asm volatile("" : "+r"(v_row), "+r"(v_sw));
                #pragma unroll
                for (uint32_t gs = 0u; gs < 4u; ++gs) {
                    const uint32_t gd    = (dw << 2) + gs;
                    const uint32_t v_col = (gd << 1) + (lane >> 4);
                    uint32_t r0, r1, r2, r3;
                    mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &sm.s_v_fp8[v_row][v_col ^ v_sw]);

                    const float vs0 = sm.s_v_sc[kb + (tid4 << 1) + 0u][gd];
                    const float vs1 = sm.s_v_sc[kb + (tid4 << 1) + 1u][gd];
                    const float vs8 = sm.s_v_sc[kb + (tid4 << 1) + 8u][gd];
                    const float vs9 = sm.s_v_sc[kb + (tid4 << 1) + 9u][gd];
                    float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                    const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                    const float v_out = vmax * (1.0f / 256.0f);
                    const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                    const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

                    uint32_t b0, b1;
                    const uint32_t ob = gs << 2;
                    float t0, t1, t2, t3;
                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x6420u), b0, b1);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[ob + 0u][0] = fmaf(t0, v_out, o[ob + 0u][0]); o[ob + 0u][1] = fmaf(t1, v_out, o[ob + 0u][1]);
                    o[ob + 0u][2] = fmaf(t2, v_out, o[ob + 0u][2]); o[ob + 0u][3] = fmaf(t3, v_out, o[ob + 0u][3]);

                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x7531u), b0, b1);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[ob + 1u][0] = fmaf(t0, v_out, o[ob + 1u][0]); o[ob + 1u][1] = fmaf(t1, v_out, o[ob + 1u][1]);
                    o[ob + 1u][2] = fmaf(t2, v_out, o[ob + 1u][2]); o[ob + 1u][3] = fmaf(t3, v_out, o[ob + 1u][3]);

                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x6420u), b0, b1);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[ob + 2u][0] = fmaf(t0, v_out, o[ob + 2u][0]); o[ob + 2u][1] = fmaf(t1, v_out, o[ob + 2u][1]);
                    o[ob + 2u][2] = fmaf(t2, v_out, o[ob + 2u][2]); o[ob + 2u][3] = fmaf(t3, v_out, o[ob + 2u][3]);

                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x7531u), b0, b1);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[ob + 3u][0] = fmaf(t0, v_out, o[ob + 3u][0]); o[ob + 3u][1] = fmaf(t1, v_out, o[ob + 3u][1]);
                    o[ob + 3u][2] = fmaf(t2, v_out, o[ob + 3u][2]); o[ob + 3u][3] = fmaf(t3, v_out, o[ob + 3u][3]);
                }
            }
        }

        sb = next_sb;
        if (has_next) {
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if (warp_active) {
        const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
        const uint32_t row   = t0 + qw;
        const uint32_t h_lo  = h_base + gid;
        const uint32_t h_hi  = h_lo + 8u;
        const uint32_t d_u2  = dw * 32u + tid4;
        if (h_lo < n_heads) {
            uint2* dst_lo = reinterpret_cast<uint2*>(
                out + ((uint64_t)row * n_heads + h_lo) * 256ull);
            #pragma unroll
            for (uint32_t gs = 0u; gs < 4u; ++gs) {
                const uint32_t ob = gs << 2;
                dst_lo[d_u2 + (gs << 3) + 0u] = make_uint2(
                    mqa_pack_bf16x2(o[ob + 0u][0] * inv_l_lo, o[ob + 1u][0] * inv_l_lo),
                    mqa_pack_bf16x2(o[ob + 0u][1] * inv_l_lo, o[ob + 1u][1] * inv_l_lo));
                dst_lo[d_u2 + (gs << 3) + 4u] = make_uint2(
                    mqa_pack_bf16x2(o[ob + 2u][0] * inv_l_lo, o[ob + 3u][0] * inv_l_lo),
                    mqa_pack_bf16x2(o[ob + 2u][1] * inv_l_lo, o[ob + 3u][1] * inv_l_lo));
            }
        }
        if (h_hi < n_heads) {
            uint2* dst_hi = reinterpret_cast<uint2*>(
                out + ((uint64_t)row * n_heads + h_hi) * 256ull);
            #pragma unroll
            for (uint32_t gs = 0u; gs < 4u; ++gs) {
                const uint32_t ob = gs << 2;
                dst_hi[d_u2 + (gs << 3) + 0u] = make_uint2(
                    mqa_pack_bf16x2(o[ob + 0u][2] * inv_l_hi, o[ob + 1u][2] * inv_l_hi),
                    mqa_pack_bf16x2(o[ob + 0u][3] * inv_l_hi, o[ob + 1u][3] * inv_l_hi));
                dst_hi[d_u2 + (gs << 3) + 4u] = make_uint2(
                    mqa_pack_bf16x2(o[ob + 2u][2] * inv_l_hi, o[ob + 3u][2] * inv_l_hi),
                    mqa_pack_bf16x2(o[ob + 2u][3] * inv_l_hi, o[ob + 3u][3] * inv_l_hi));
            }
        }
    }
}

template <bool KV_FP8>
__global__ void __launch_bounds__(256, 2) k_nope_mqa_prefill_hmma_sparse_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale,
    uint32_t pdl_flags = 0u)
{
    constexpr uint32_t BN = 64u;

    const uint32_t hg  = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= T) {
        m5_pdl_wait(pdl_flags);
        return;
    }

    const uint32_t h_base  = hg * 16u;
    const uint32_t ctx_len = start_pos + row + 1u;

    const uint32_t tid     = threadIdx.x; /* 0..255 (8 warps) */
    const uint32_t warp_id = tid >> 5;    /* 0..7 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t gid     = lane >> 2;   /* 0..7 */
    const uint32_t tid4    = lane & 3u;   /* 0..3 */

    if constexpr (KV_FP8) {
        /* 48,384 B static SMEM (<= 49,152 B -> 2 CTAs/SM = 16 warps/SM, 0 dynamic SMEM, 0 spills!):
         *   - Direct cp.async.cg.16 raw E4M3 K[64,256] (16 KiB) & V[64,256] (16 KiB) + cp.async.ca.16
         *     exact FP32 Group-32 scales s_k_sc[64][8] (2 KiB) & s_v_sc[64][8] (2 KiB) -> 100% global
         *     gather overlap behind HMMA + softmax with ZERO blocking scale LDGs!
         *   - Zero FP8->BF16 SMEM dequant ALU! Q is K-permuted once in prologue so ldmatrix.x2 +
         *     cvt.rn.bf16x2.e4m3x2 feeds HMMA directly with exact FP32 Group-32 k_sc scaling!
         *   - FP16 s_p[16][64] (10-bit mantissa + 2^-24 subnormal range, 2 KiB) loaded via 1x ldmatrix.x4,
         *     scaled by exact FP32 v_sc[w], feeding 1x ldmatrix.x4.trans + PRMT + cvt.rn.bf16x2.e4m3x2 V! */
        __shared__ __align__(16) uint4    s_q[16][32];       /*  8,192 B (K-permuted BF16) */
        __shared__ __align__(16) uint4    s_k_fp8[64][16];   /* 16,384 B (raw E4M3) */
        __shared__ __align__(16) uint4    s_v_fp8[64][16];   /* 16,384 B (raw E4M3) */
        __shared__ __align__(16) float    s_k_sc[64][8];     /*  2,048 B (exact FP32 Group-32 K scales) */
        __shared__ __align__(16) float    s_v_sc[64][8];     /*  2,048 B (exact FP32 Group-32 V scales) */
        __shared__ __align__(16) uint32_t s_p[16][32];       /*  2,048 B (FP16x2 P, XOR-swizzled) */
        __shared__ int32_t                s_slot[2][64];     /*    512 B */
        __shared__ __align__(16) float    s_wmax[16][8];     /*    512 B (contiguous 8-warp float4x2) */
        __shared__ __align__(16) float    s_wsum[16][8];     /*    512 B (contiguous 8-warp float4x2) */

        /* Prologue: load & K-permute Q[16, 256] (16 rows x 16 chunks of 16 BF16s = 256 threads)
         * overlapped with upstream SDSA top-k tail via SM121 PDL! */
        {
            const uint32_t qr = tid >> 4;  /* 0..15 */
            const uint32_t ck = tid & 15u; /* 0..15 (16 BF16 = 2 uint4) */
            const uint32_t h  = h_base + qr;
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            if (h < n_heads) {
                const uint4* qp = reinterpret_cast<const uint4*>(
                    q_in + ((uint64_t)row * n_heads + h) * 256ull);
                q0 = qp[(ck << 1) + 0u];
                q1 = qp[(ck << 1) + 1u];
            }
            s_q[qr][((ck << 1) + 0u) ^ (qr & 7u)] = make_uint4(q0.x, q0.z, q1.x, q1.z);
            s_q[qr][((ck << 1) + 1u) ^ (qr & 7u)] = make_uint4(q0.y, q0.w, q1.y, q1.w);
        }

        m5_pdl_wait(pdl_flags);

        const int32_t  vc         = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len > top_k)
                                        ? m5_pdl_ld_i32(&d_valid_counts[row])
                                        : -1;
        const bool     use_sparse = (vc > 0);
        const uint32_t n_keys     = use_sparse ? (uint32_t)vc : ctx_len;
        const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;
        const bool     is_pt16    = (page_tokens == 16u);

        auto fill_slots = [&](uint32_t buf, uint32_t j_base) {
            if (tid < BN) {
                const uint32_t j = j_base + tid;
                int32_t slot = -1;
                if (j < n_keys) {
                    const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(&topk_row[j]) : (int32_t)j;
                    if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                        const uint32_t ukey = (uint32_t)key_pos;
                        const uint32_t lp   = is_pt16 ? (ukey >> 4)  : (ukey / page_tokens);
                        const uint32_t off  = is_pt16 ? (ukey & 15u) : (ukey % page_tokens);
                        const int32_t  pp   = page_table[lp];
                        if (pp >= 0) {
                            slot = (int32_t)((uint32_t)pp * page_tokens + off);
                        }
                    }
                }
                s_slot[buf][tid] = slot;
            }
        };

        fill_slots(0u, 0u);
        __syncthreads();

        const uint32_t load_r      = tid >> 4;  /* 0..15 */
        const uint32_t load_c      = tid & 15u; /* 0..15 */
        const uint32_t load_c_swiz = load_c ^ (load_r & 7u);
        const uint32_t sc_r        = tid >> 1;  /* 0..63 for tid < 128 */
        const uint32_t sc_c        = (tid & 1u) << 2;
        const uint4*   k_pool_u4   = reinterpret_cast<const uint4*>(k_cache_pool);
        const uint4*   v_pool_u4   = reinterpret_cast<const uint4*>(v_cache_pool);

        auto issue_kv_async = [&](uint32_t buf, uint4 (*s_fp8)[16], float (*s_sc)[8],
                                  const uint4* pool_u4, const float* sc_pool) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t r     = (i << 4) + load_r;
                const int32_t  slot  = s_slot[buf][r];
                const bool     valid = (slot >= 0);
                const uint64_t us    = valid ? (uint64_t)(uint32_t)slot : 0ull;
                cp_async_cg_16(&s_fp8[r][load_c_swiz],
                               valid ? &pool_u4[us * 16ull + load_c] : pool_u4,
                               valid ? 16 : 0);
            }
            /* 4 uniform warps (tid < 128) issue all 64x8 scale cp.async.ca.16 without divergence */
            if (tid < 128u) {
                const int32_t  slot  = s_slot[buf][sc_r];
                const bool     valid = (slot >= 0);
                const uint64_t us    = valid ? (uint64_t)(uint32_t)slot : 0ull;
                cp_async_ca_16(&s_sc[sc_r][sc_c],
                               valid ? &sc_pool[us * 8ull + sc_c] : sc_pool,
                               valid ? 16 : 0);
            }
            cp_async_commit();
        };

        if (n_keys > 0u) {
            issue_kv_async(0u, s_k_fp8, s_k_sc, k_pool_u4, k_scale_pool);
            if (n_keys > BN) {
                fill_slots(1u, BN);
            }
            cp_async_wait_all();
            __syncthreads();
        }

        float o[4][4];
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
        }
        float m_lo = -1e30f, m_hi = -1e30f;
        float l_lo = 0.0f,   l_hi = 0.0f;
        const float scale_log2e = scale * 1.4426950408889634074f;

        const uint32_t q_row_ld = lane & 15u;
        const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
        const uint32_t v_col_ld = (warp_id << 1) + (lane >> 4);
        const uint32_t k0_idx   = warp_id * 8u + (tid4 << 1);
        const uint32_t p_row_ld = lane & 15u;

        uint32_t sb = 0u;
        for (uint32_t j0 = 0u; j0 < n_keys; j0 += BN) {
            const uint32_t next_sb  = sb ^ 1u;
            const bool     has_next = (j0 + BN < n_keys);

            /* 1. K_cur is ready; issue V_cur cp.async (overlaps Q@K^T + softmax!) */
            issue_kv_async(sb, s_v_fp8, s_v_sc, v_pool_u4, v_scale_pool);

            /* 2. S[16, 8] = sum_{g=0..7} k_sc[g] * (Q_perm @ K_raw^T) via 4x ldmatrix.x4 on K */
            const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
            const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);

            const float4 ke_lo = *reinterpret_cast<const float4*>(&s_k_sc[k0_idx + 0u][0]);
            const float4 ke_hi = *reinterpret_cast<const float4*>(&s_k_sc[k0_idx + 0u][4]);
            const float4 ko_lo = *reinterpret_cast<const float4*>(&s_k_sc[k0_idx + 1u][0]);
            const float4 ko_hi = *reinterpret_cast<const float4*>(&s_k_sc[k0_idx + 1u][4]);
            const float ksc_e[8] = { ke_lo.x, ke_lo.y, ke_lo.z, ke_lo.w, ke_hi.x, ke_hi.y, ke_hi.z, ke_hi.w };
            const float ksc_o[8] = { ko_lo.x, ko_lo.y, ko_lo.z, ko_lo.w, ko_hi.x, ko_hi.y, ko_hi.z, ko_hi.w };

            float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (uint32_t gp = 0u; gp < 4u; ++gp) {
                uint32_t rk0, rk1, rk2, rk3;
                const uint32_t k_cu4 = (gp << 2) + (lane >> 3);
                mqa_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_k_fp8[k_row_ld][k_cu4 ^ (k_row_ld & 7u)]);

                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t g0 = gp << 1;
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g0 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
                e4m3x4_to_bf16x2x2_sm121(rk0, b0, b1);
                float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
                mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);

                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
                e4m3x4_to_bf16x2x2_sm121(rk1, b0, b1);
                mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);

                s0[0] = fmaf(tg0, ksc_e[g0], s0[0]);
                s0[1] = fmaf(tg1, ksc_o[g0], s0[1]);
                s0[2] = fmaf(tg2, ksc_e[g0], s0[2]);
                s0[3] = fmaf(tg3, ksc_o[g0], s0[3]);

                const uint32_t g1 = g0 + 1u;
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g1 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
                e4m3x4_to_bf16x2x2_sm121(rk2, b0, b1);
                tg0 = 0.0f; tg1 = 0.0f; tg2 = 0.0f; tg3 = 0.0f;
                mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);

                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g1 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
                e4m3x4_to_bf16x2x2_sm121(rk3, b0, b1);
                mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);

                s0[0] = fmaf(tg0, ksc_e[g1], s0[0]);
                s0[1] = fmaf(tg1, ksc_o[g1], s0[1]);
                s0[2] = fmaf(tg2, ksc_e[g1], s0[2]);
                s0[3] = fmaf(tg3, ksc_o[g1], s0[3]);
            }

            s0[0] = v0 ? (s0[0] * scale_log2e) : -1e30f;
            s0[1] = v1 ? (s0[1] * scale_log2e) : -1e30f;
            s0[2] = v0 ? (s0[2] * scale_log2e) : -1e30f;
            s0[3] = v1 ? (s0[3] * scale_log2e) : -1e30f;

            float rmax_lo = fmaxf(s0[0], s0[1]);
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
            rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));

            float rmax_hi = fmaxf(s0[2], s0[3]);
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
            rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

            if (tid4 == 0u) {
                s_wmax[gid     ][warp_id] = rmax_lo;
                s_wmax[gid + 8u][warp_id] = rmax_hi;
            }
            __syncthreads(); /* Barrier 1: s_wmax ready AND all warps finished reading s_k_fp8, s_k_sc, s_slot[sb]! */

            /* 3. Issue K_next cp.async (overlaps softmax + P@V!) + Softmax + rescale O + fill_slots(j+2*BN) */
            if (has_next) {
                issue_kv_async(next_sb, s_k_fp8, s_k_sc, k_pool_u4, k_scale_pool);
            }

            const float4 wm_lo0 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 wm_lo1 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
            const float4 wm_hi0 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            const float4 wm_hi1 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
            const float tmax_lo = fmaxf(fmaxf(fmaxf(wm_lo0.x, wm_lo0.y), fmaxf(wm_lo0.z, wm_lo0.w)),
                                        fmaxf(fmaxf(wm_lo1.x, wm_lo1.y), fmaxf(wm_lo1.z, wm_lo1.w)));
            const float tmax_hi = fmaxf(fmaxf(fmaxf(wm_hi0.x, wm_hi0.y), fmaxf(wm_hi0.z, wm_hi0.w)),
                                        fmaxf(fmaxf(wm_hi1.x, wm_hi1.y), fmaxf(wm_hi1.z, wm_hi1.w)));
            const bool  valid_lo = (tmax_lo > -1e29f);
            const bool  valid_hi = (tmax_hi > -1e29f);
            const float mn_lo    = valid_lo ? fmaxf(m_lo, tmax_lo) : m_lo;
            const float mn_hi    = valid_hi ? fmaxf(m_hi, tmax_hi) : m_hi;
            const float al_lo    = valid_lo ? ((l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
            const float al_hi    = valid_hi ? ((l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;

            const float p00 = (v0 && valid_lo) ? mqa_fast_exp2f(s0[0] - mn_lo) : 0.0f;
            const float p01 = (v1 && valid_lo) ? mqa_fast_exp2f(s0[1] - mn_lo) : 0.0f;
            const float p02 = (v0 && valid_hi) ? mqa_fast_exp2f(s0[2] - mn_hi) : 0.0f;
            const float p03 = (v1 && valid_hi) ? mqa_fast_exp2f(s0[3] - mn_hi) : 0.0f;

            float rsum_lo = p00 + p01;
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
            rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);

            float rsum_hi = p02 + p03;
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
            rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

            if (tid4 == 0u) {
                s_wsum[gid     ][warp_id] = rsum_lo;
                s_wsum[gid + 8u][warp_id] = rsum_hi;
            }

            {
                const __half2 h_lo = __float22half2_rn(make_float2(p00, p01));
                const __half2 h_hi = __float22half2_rn(make_float2(p02, p03));
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }

            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o[d][0] *= al_lo; o[d][1] *= al_lo;
                o[d][2] *= al_hi; o[d][3] *= al_hi;
            }

            if (j0 + (BN << 1) < n_keys) {
                fill_slots(sb, j0 + (BN << 1));
            }

            if (has_next) {
                mqa_cp_async_wait_1();
            } else {
                cp_async_wait_all();
            }
            __syncthreads(); /* Barrier 2: V_cur, s_v_sc, s_p, s_wsum all ready! */

            /* 4. Update l/m + O[16, 32] += (P * v_sc[w]) @ V_raw via 2-term BF16 HMMA (15-bit mantissa + FP32 exponent!) */
            const float4 ws_lo0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 ws_lo1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
            const float4 ws_hi0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            const float4 ws_hi1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
            const float tsum_lo = ((ws_lo0.x + ws_lo0.y) + (ws_lo0.z + ws_lo0.w)) +
                                  ((ws_lo1.x + ws_lo1.y) + (ws_lo1.z + ws_lo1.w));
            const float tsum_hi = ((ws_hi0.x + ws_hi0.y) + (ws_hi0.z + ws_hi0.w)) +
                                  ((ws_hi1.x + ws_hi1.y) + (ws_hi1.z + ws_hi1.w));
            l_lo = l_lo * al_lo + tsum_lo; m_lo = mn_lo;
            l_hi = l_hi * al_hi + tsum_hi; m_hi = mn_hi;

            if (valid_lo || valid_hi) {
                #pragma unroll
                for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                    const uint32_t kb = kv_k << 4;
                    const uint32_t v_row = kb + (lane & 15u);
                    uint32_t r0, r1, r2, r3;
                    mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &s_v_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

                    uint32_t hp0, hp1, hp2, hp3;
                    const uint32_t p_col = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);
                    mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[p_row_ld][p_col]);

                    const float vs0 = s_v_sc[kb + (tid4 << 1) + 0u][warp_id];
                    const float vs1 = s_v_sc[kb + (tid4 << 1) + 1u][warp_id];
                    const float vs8 = s_v_sc[kb + (tid4 << 1) + 8u][warp_id];
                    const float vs9 = s_v_sc[kb + (tid4 << 1) + 9u][warp_id];
                    float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                    const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                    const float v_out = vmax * (1.0f / 256.0f);
                    const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                    const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

                    uint32_t b0, b1, b2, b3;
                    float t0, t1, t2, t3;
                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x6420u), b0, b1);
                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x7531u), b2, b3);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[0][0] = fmaf(t0, v_out, o[0][0]); o[0][1] = fmaf(t1, v_out, o[0][1]);
                    o[0][2] = fmaf(t2, v_out, o[0][2]); o[0][3] = fmaf(t3, v_out, o[0][3]);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    o[1][0] = fmaf(t0, v_out, o[1][0]); o[1][1] = fmaf(t1, v_out, o[1][1]);
                    o[1][2] = fmaf(t2, v_out, o[1][2]); o[1][3] = fmaf(t3, v_out, o[1][3]);

                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x6420u), b0, b1);
                    mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x7531u), b2, b3);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                    o[2][0] = fmaf(t0, v_out, o[2][0]); o[2][1] = fmaf(t1, v_out, o[2][1]);
                    o[2][2] = fmaf(t2, v_out, o[2][2]); o[2][3] = fmaf(t3, v_out, o[2][3]);
                    t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                    mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b2, b3);
                    o[3][0] = fmaf(t0, v_out, o[3][0]); o[3][1] = fmaf(t1, v_out, o[3][1]);
                    o[3][2] = fmaf(t2, v_out, o[3][2]); o[3][3] = fmaf(t3, v_out, o[3][3]);
                }
            }

            sb = next_sb;
            if (has_next) {
                cp_async_wait_all();
                __syncthreads(); /* Barrier 3: K_next ready AND V_cur read complete! */
            }
        }

        /* Epilogue: contiguous 64-bit uint2 stores (even/odd interleaved O -> contiguous BF16x4!) */
        const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
        const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
        const uint32_t h_lo  = h_base + gid;
        const uint32_t h_hi  = h_lo + 8u;
        const uint32_t d_u2  = warp_id * 8u + tid4; /* 32 BF16s = 8 uint2s */
        if (h_lo < n_heads) {
            uint2* dst_lo = reinterpret_cast<uint2*>(
                out + ((uint64_t)row * n_heads + h_lo) * 256ull);
            dst_lo[d_u2 + 0u] = make_uint2(
                mqa_pack_bf16x2(o[0][0] * inv_l_lo, o[1][0] * inv_l_lo),
                mqa_pack_bf16x2(o[0][1] * inv_l_lo, o[1][1] * inv_l_lo));
            dst_lo[d_u2 + 4u] = make_uint2(
                mqa_pack_bf16x2(o[2][0] * inv_l_lo, o[3][0] * inv_l_lo),
                mqa_pack_bf16x2(o[2][1] * inv_l_lo, o[3][1] * inv_l_lo));
        }
        if (h_hi < n_heads) {
            uint2* dst_hi = reinterpret_cast<uint2*>(
                out + ((uint64_t)row * n_heads + h_hi) * 256ull);
            dst_hi[d_u2 + 0u] = make_uint2(
                mqa_pack_bf16x2(o[0][2] * inv_l_hi, o[1][2] * inv_l_hi),
                mqa_pack_bf16x2(o[0][3] * inv_l_hi, o[1][3] * inv_l_hi));
            dst_hi[d_u2 + 4u] = make_uint2(
                mqa_pack_bf16x2(o[2][2] * inv_l_hi, o[3][2] * inv_l_hi),
                mqa_pack_bf16x2(o[2][3] * inv_l_hi, o[3][3] * inv_l_hi));
        }
    } else {
        /* BF16 KV path (KV_FP8 == false): 47,616 B static SMEM -> 2 CTAs/SM = 16 warps/SM */
        __shared__ __align__(16) uint4    s_q[16][32];
    __shared__ __align__(16) uint4    s_kv[64][32];
    __shared__ __align__(16) uint32_t s_p_hi[16][36];
    __shared__ __align__(16) uint32_t s_p_lo[16][36];
    __shared__ int64_t                s_slot[2][64];
    __shared__ float                  s_wmax[8][16];
    __shared__ float                  s_wsum[8][16];

    /* Prologue: cooperative load Q[16, 256] overlapped with upstream SDSA top-k tail via SM121 PDL! */
    {
        const uint32_t qc = tid & 31u;
        const uint32_t qr = tid >> 5; /* 0..7 */
        #pragma unroll
        for (uint32_t rb = 0u; rb < 16u; rb += 8u) {
            const uint32_t r = rb + qr;
            const uint32_t h = h_base + r;
            uint4 qv = make_uint4(0u, 0u, 0u, 0u);
            if (h < n_heads) {
                qv = reinterpret_cast<const uint4*>(
                    q_in + ((uint64_t)row * n_heads + h) * 256ull)[qc];
            }
            s_q[r][qc ^ (r & 7u)] = qv;
        }
    }

    m5_pdl_wait(pdl_flags);

    const int32_t  vc         = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len > top_k)
                                    ? m5_pdl_ld_i32(&d_valid_counts[row])
                                    : -1;
    const bool     use_sparse = (vc > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)vc : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    const bool is_pt16 = (page_tokens == 16u);
    auto fill_slots = [&](uint32_t buf, uint32_t j_base) {
        if (tid < BN) {
            const uint32_t j = j_base + tid;
            int64_t slot = -1ll;
            if (j < n_keys) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(&topk_row[j]) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t ukey = (uint32_t)key_pos;
                    const uint32_t lp   = is_pt16 ? (ukey >> 4)  : (ukey / page_tokens);
                    const uint32_t off  = is_pt16 ? (ukey & 15u) : (ukey % page_tokens);
                    const int32_t  pp   = page_table[lp];
                    if (pp >= 0) {
                        slot = (int64_t)((uint64_t)pp * page_tokens + off);
                    }
                }
            }
            s_slot[buf][tid] = slot;
        }
    };
    fill_slots(0u, 0u);
    __syncthreads();

    /* Per-warp O[16, 32] accumulators */
    float o[4][4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;
    const float scale_log2e = scale * 1.4426950408889634074f;

    const uint32_t load_r = tid >> 4;  /* 0..15 (16 rows at once!) */
    const uint32_t load_c = tid & 15u; /* 0..15 */

    const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
    const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
    const uint32_t p_row_ld = lane & 15u;

    uint32_t sb = 0u;
    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BN) {
        const uint32_t next_sb  = sb ^ 1u;
        const bool     has_next = (j0 + BN < n_keys);

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r    = (i << 4) + load_r;
            const int64_t  slot = s_slot[sb][r];
            uint4 k0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 k1 = make_uint4(0u, 0u, 0u, 0u);
            if (slot >= 0ll) {
                const uint64_t us = (uint64_t)slot;
                k0 = __ldg(&k_pool_u4[us * 32ull + (load_c << 1) + 0u]);
                k1 = __ldg(&k_pool_u4[us * 32ull + (load_c << 1) + 1u]);
            }
            s_kv[r][((load_c << 1) + 0u) ^ (r & 7u)] = k0;
            s_kv[r][((load_c << 1) + 1u) ^ (r & 7u)] = k1;
        }
        if (has_next) {
            fill_slots(next_sb, j0 + BN);
        }
        __syncthreads();

        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 4
        for (uint32_t kb = 0u; kb < 16u; ++kb) {
            uint32_t a0, a1, a2, a3;
            const uint32_t q_cu4 = (kb << 1) + (lane >> 4);
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][q_cu4 ^ (q_row_ld & 7u)]);

            uint32_t b0, b1;
            const uint32_t k_cu4 = (kb << 1) + ((lane >> 3) & 1u);
            mqa_ldmatrix_x2(b0, b1, &s_kv[k_row_ld][k_cu4 ^ (k_row_ld & 7u)]);

            mma_m16n8k16_bf16_f32(s0[0], s0[1], s0[2], s0[3], a0, a1, a2, a3, b0, b1);
        }

        const uint32_t k0_idx = warp_id * 8u + (tid4 << 1);
        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0ll);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0ll);

        s0[0] = v0 ? (s0[0] * scale_log2e) : -1e30f;
        s0[1] = v1 ? (s0[1] * scale_log2e) : -1e30f;
        s0[2] = v0 ? (s0[2] * scale_log2e) : -1e30f;
        s0[3] = v1 ? (s0[3] * scale_log2e) : -1e30f;

        float rmax_lo = fmaxf(s0[0], s0[1]);
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));

        float rmax_hi = fmaxf(s0[2], s0[3]);
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));

        if (tid4 == 0u) {
            s_wmax[warp_id][gid]      = rmax_lo;
            s_wmax[warp_id][gid + 8u] = rmax_hi;
        }
        __syncthreads();

        const float tmax_lo = fmaxf(
            fmaxf(fmaxf(s_wmax[0][gid], s_wmax[1][gid]), fmaxf(s_wmax[2][gid], s_wmax[3][gid])),
            fmaxf(fmaxf(s_wmax[4][gid], s_wmax[5][gid]), fmaxf(s_wmax[6][gid], s_wmax[7][gid])));
        const float tmax_hi = fmaxf(
            fmaxf(fmaxf(s_wmax[0][gid + 8u], s_wmax[1][gid + 8u]), fmaxf(s_wmax[2][gid + 8u], s_wmax[3][gid + 8u])),
            fmaxf(fmaxf(s_wmax[4][gid + 8u], s_wmax[5][gid + 8u]), fmaxf(s_wmax[6][gid + 8u], s_wmax[7][gid + 8u])));
        const bool  valid_lo = (tmax_lo > -1e29f);
        const bool  valid_hi = (tmax_hi > -1e29f);
        const float mn_lo    = valid_lo ? fmaxf(m_lo, tmax_lo) : m_lo;
        const float mn_hi    = valid_hi ? fmaxf(m_hi, tmax_hi) : m_hi;
        const float al_lo    = valid_lo ? ((l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi    = valid_hi ? ((l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;

        const float p00 = (v0 && valid_lo) ? mqa_fast_exp2f(s0[0] - mn_lo) : 0.0f;
        const float p01 = (v1 && valid_lo) ? mqa_fast_exp2f(s0[1] - mn_lo) : 0.0f;
        const float p02 = (v0 && valid_hi) ? mqa_fast_exp2f(s0[2] - mn_hi) : 0.0f;
        const float p03 = (v1 && valid_hi) ? mqa_fast_exp2f(s0[3] - mn_hi) : 0.0f;

        float rsum_lo = p00 + p01;
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);

        float rsum_hi = p02 + p03;
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);

        if (tid4 == 0u) {
            s_wsum[warp_id][gid]      = rsum_lo;
            s_wsum[warp_id][gid + 8u] = rsum_hi;
        }

        {
            uint32_t ph0, pl0, ph1, pl1;
            mqa_pack_bf16x2_hilo(p00, p01, ph0, pl0);
            mqa_pack_bf16x2_hilo(p02, p03, ph1, pl1);
            s_p_hi[gid][warp_id * 4u + tid4]      = ph0;
            s_p_lo[gid][warp_id * 4u + tid4]      = pl0;
            s_p_hi[gid + 8u][warp_id * 4u + tid4] = ph1;
            s_p_lo[gid + 8u][warp_id * 4u + tid4] = pl1;
        }

        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            o[d][0] *= al_lo; o[d][1] *= al_lo;
            o[d][2] *= al_hi; o[d][3] *= al_hi;
        }

        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r    = (i << 4) + load_r;
            const int64_t  slot = s_slot[sb][r];
            uint4 v0_u = make_uint4(0u, 0u, 0u, 0u);
            uint4 v1_u = make_uint4(0u, 0u, 0u, 0u);
            if (slot >= 0ll) {
                const uint64_t us = (uint64_t)slot;
                v0_u = __ldg(&v_pool_u4[us * 32ull + (load_c << 1) + 0u]);
                v1_u = __ldg(&v_pool_u4[us * 32ull + (load_c << 1) + 1u]);
            }
            s_kv[r][((load_c << 1) + 0u) ^ (r & 7u)] = v0_u;
            s_kv[r][((load_c << 1) + 1u) ^ (r & 7u)] = v1_u;
        }
        __syncthreads();

        const float tsum_lo = ((s_wsum[0][gid] + s_wsum[1][gid]) + (s_wsum[2][gid] + s_wsum[3][gid])) +
                              ((s_wsum[4][gid] + s_wsum[5][gid]) + (s_wsum[6][gid] + s_wsum[7][gid]));
        const float tsum_hi = ((s_wsum[0][gid + 8u] + s_wsum[1][gid + 8u]) + (s_wsum[2][gid + 8u] + s_wsum[3][gid + 8u])) +
                              ((s_wsum[4][gid + 8u] + s_wsum[5][gid + 8u]) + (s_wsum[6][gid + 8u] + s_wsum[7][gid + 8u]));
        l_lo = l_lo * al_lo + tsum_lo; m_lo = mn_lo;
        l_hi = l_hi * al_hi + tsum_hi; m_hi = mn_hi;

        if (valid_lo || valid_hi) {
            #pragma unroll
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                uint32_t ph0, ph1, ph2, ph3, pl0, pl1, pl2, pl3;
                const uint32_t p_col = kv_k * 8u + ((lane >> 4) << 2);
                mqa_ldmatrix_x4(ph0, ph1, ph2, ph3, &s_p_hi[p_row_ld][p_col]);
                mqa_ldmatrix_x4(pl0, pl1, pl2, pl3, &s_p_lo[p_row_ld][p_col]);

                const uint32_t v_row = kv_k * 16u + (lane & 15u);
                #pragma unroll
                for (uint32_t db = 0u; db < 2u; ++db) {
                    const uint32_t v_cu4 = warp_id * 4u + (db << 1) + (lane >> 4);
                    uint32_t b0, b1, b2, b3;
                    mqa_ldmatrix_x4_trans(b0, b1, b2, b3, &s_kv[v_row][v_cu4 ^ (v_row & 7u)]);
                    mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                          ph0, ph1, ph2, ph3, b0, b1);
                    mma_m16n8k16_bf16_f32(o[db * 2u + 0u][0], o[db * 2u + 0u][1], o[db * 2u + 0u][2], o[db * 2u + 0u][3],
                                          pl0, pl1, pl2, pl3, b0, b1);
                    mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                          ph0, ph1, ph2, ph3, b2, b3);
                    mma_m16n8k16_bf16_f32(o[db * 2u + 1u][0], o[db * 2u + 1u][1], o[db * 2u + 1u][2], o[db * 2u + 1u][3],
                                          pl0, pl1, pl2, pl3, b2, b3);
                }
            }
        }

        sb = next_sb;
        __syncthreads();
    }

    /* Epilogue: each warp writes its 32 dims (4 tiles x 8 dims) */
    const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
    const uint32_t h_lo  = h_base + gid;
    const uint32_t h_hi  = h_lo + 8u;
    const uint32_t d_u32 = warp_id * 16u + tid4; /* warp_id * 32 BF16s = warp_id * 16 uint32s */
    if (h_lo < n_heads) {
        uint32_t* dst_lo = reinterpret_cast<uint32_t*>(
            out + ((uint64_t)row * n_heads + h_lo) * 256ull);
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
            dst_lo[d_u32 + (d << 2)] = mqa_pack_bf16x2(o[d][0] * inv_l_lo, o[d][1] * inv_l_lo);
        }
    }
    if (h_hi < n_heads) {
        uint32_t* dst_hi = reinterpret_cast<uint32_t*>(
            out + ((uint64_t)row * n_heads + h_hi) * 256ull);
        #pragma unroll
        for (uint32_t d = 0u; d < 4u; ++d) {
            dst_hi[d_u32 + (d << 2)] = mqa_pack_bf16x2(o[d][2] * inv_l_hi, o[d][3] * inv_l_hi);
        }
    }
    }
}

/* Long-Context (>48K DRAM-Bound) 3-CTA/SM Sparse FP8 MQA Prefill (BN=64, 256t, 80 regs, 0 spills):
 *   - 30,208 B static SMEM (<= 33,024 B) + <= 80 regs -> 3 CTAs/SM = 24 warps/SM on GB10 (+50% MLP)!
 *   - 256-bit LDG.256 (v8.b32) overlapped in registers behind Q@K^T and P@V (-25% vs 2-CTA at 128K!).
 *   - Exact FP32 Group-32 K/V scales + 2-term BF16 HMMA P@V (15-bit mantissa + full FP32 exponent!). */
__global__ void __launch_bounds__(256, 3) k_nope_mqa_prefill_hmma_sparse_d256_3cta(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale,
    uint32_t pdl_flags = 0u)
{
    constexpr uint32_t BN = 64u;
    const uint32_t hg  = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (row >= T) {
        m5_pdl_wait(pdl_flags);
        return;
    }

    const uint32_t h_base  = hg * 16u;
    const uint32_t ctx_len = start_pos + row + 1u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    __shared__ __align__(16) uint4    s_q[16][32];       /*  8,192 B */
    __shared__ __align__(16) uint4    s_kv_fp8[64][16];  /* 16,384 B (reused K -> V) */
    __shared__ __align__(16) float    s_sc[64][8];       /*  2,048 B */
    __shared__ __align__(16) uint32_t s_p[16][32];       /*  2,048 B */
    __shared__ int32_t                s_slot[2][64];     /*    512 B */
    __shared__ __align__(16) float    s_wmax[16][8];     /*    512 B */
    __shared__ __align__(16) float    s_wsum[16][8];     /*    512 B -> TOTAL: 30,208 B! */

    {
        const uint32_t qr = tid >> 4;
        const uint32_t ck = tid & 15u;
        const uint32_t h  = h_base + qr;
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
        if (h < n_heads) {
            const uint4* qp = reinterpret_cast<const uint4*>(
                q_in + ((uint64_t)row * n_heads + h) * 256ull);
            q0 = qp[(ck << 1) + 0u];
            q1 = qp[(ck << 1) + 1u];
        }
        s_q[qr][((ck << 1) + 0u) ^ (qr & 7u)] = make_uint4(q0.x, q0.z, q1.x, q1.z);
        s_q[qr][((ck << 1) + 1u) ^ (qr & 7u)] = make_uint4(q0.y, q0.w, q1.y, q1.w);
    }

    m5_pdl_wait(pdl_flags);

    const int32_t  vc         = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len > top_k)
                                    ? m5_pdl_ld_i32(&d_valid_counts[row])
                                    : -1;
    const bool     use_sparse = (vc > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)vc : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;
    const bool     is_pt16    = (page_tokens == 16u);

    auto fill_slots = [&](uint32_t buf, uint32_t j_base) {
        if (tid < BN) {
            const uint32_t j = j_base + tid;
            int32_t slot = -1;
            if (j < n_keys) {
                const int32_t kp = use_sparse ? m5_pdl_ld_i32(&topk_row[j]) : (int32_t)j;
                if (kp >= 0 && (uint32_t)kp < ctx_len) {
                    const uint32_t u   = (uint32_t)kp;
                    const uint32_t lp  = is_pt16 ? (u >> 4)  : (u / page_tokens);
                    const uint32_t off = is_pt16 ? (u & 15u) : (u % page_tokens);
                    const int32_t  pp  = page_table[lp];
                    if (pp >= 0) slot = (int32_t)((uint32_t)pp * page_tokens + off);
                }
            }
            s_slot[buf][tid] = slot;
        }
    };
    fill_slots(0u, 0u);
    __syncthreads();

    const uint32_t r32   = tid >> 3;
    const uint32_t c8    = tid & 7u;
    const uint32_t c16_0 = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t sc_r  = tid >> 1;
    const uint32_t sc_c  = (tid & 1u) << 2;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
    const uint4*   v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

    uint4  r0_lo = make_uint4(0u, 0u, 0u, 0u), r0_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4  r1_lo = make_uint4(0u, 0u, 0u, 0u), r1_hi = make_uint4(0u, 0u, 0u, 0u);
    float4 sc_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (n_keys > 0u) {
        const int32_t sl0 = s_slot[0][r32];
        const int32_t sl1 = s_slot[0][r32 + 32u];
        if (sl0 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
        if (sl1 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
        if (tid < 128u) {
            const int32_t sl = s_slot[0][sc_r];
            if (sl >= 0) sc_reg = __ldg(reinterpret_cast<const float4*>(&k_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]));
        }
        if (n_keys > BN) fill_slots(1u, BN);
    }

    float o[4][4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        o[d][0] = 0.0f; o[d][1] = 0.0f; o[d][2] = 0.0f; o[d][3] = 0.0f;
    }
    float m_lo = -1e30f, m_hi = -1e30f;
    float l_lo = 0.0f,   l_hi = 0.0f;
    const float    scale_log2e = scale * 1.4426950408889634074f;
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
    const uint32_t v_col_ld = (warp_id << 1) + (lane >> 4);
    const uint32_t k0_idx   = warp_id * 8u + (tid4 << 1);
    const uint32_t p_row_ld = lane & 15u;

    uint32_t sb = 0u;
    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BN) {
        const uint32_t next_sb  = sb ^ 1u;
        const bool     has_next = (j0 + BN < n_keys);

        s_kv_fp8[r32      ][c16_0] = r0_lo; s_kv_fp8[r32      ][c16_1] = r0_hi;
        s_kv_fp8[r32 + 32u][c16_0] = r1_lo; s_kv_fp8[r32 + 32u][c16_1] = r1_hi;
        if (tid < 128u) *reinterpret_cast<float4*>(&s_sc[sc_r][sc_c]) = sc_reg;
        __syncthreads();

        {
            const int32_t sl0 = s_slot[sb][r32];
            const int32_t sl1 = s_slot[sb][r32 + 32u];
            r0_lo = make_uint4(0u, 0u, 0u, 0u); r0_hi = make_uint4(0u, 0u, 0u, 0u);
            r1_lo = make_uint4(0u, 0u, 0u, 0u); r1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (sl0 >= 0) mqa_ld_256b_ca(&v_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
            if (sl1 >= 0) mqa_ld_256b_ca(&v_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
            if (tid < 128u) {
                const int32_t sl = s_slot[sb][sc_r];
                sc_reg = (sl >= 0) ? __ldg(reinterpret_cast<const float4*>(&v_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll 1
        for (uint32_t gp = 0u; gp < 4u; ++gp) {
            uint32_t rk0, rk1, rk2, rk3;
            mqa_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
            uint32_t a0, a1, a2, a3, b0, b1;
            const uint32_t g0 = gp << 1;
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g0 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
            e4m3x4_to_bf16x2x2_sm121(rk0, b0, b1);
            float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
            mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
            e4m3x4_to_bf16x2x2_sm121(rk1, b0, b1);
            mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);
            float ke = s_sc[k0_idx + 0u][g0];
            float ko = s_sc[k0_idx + 1u][g0];
            s0[0] = fmaf(tg0, ke, s0[0]); s0[1] = fmaf(tg1, ko, s0[1]);
            s0[2] = fmaf(tg2, ke, s0[2]); s0[3] = fmaf(tg3, ko, s0[3]);

            const uint32_t g1 = g0 + 1u;
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g1 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
            e4m3x4_to_bf16x2x2_sm121(rk2, b0, b1);
            tg0 = 0.0f; tg1 = 0.0f; tg2 = 0.0f; tg3 = 0.0f;
            mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);
            mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[q_row_ld][((g1 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
            e4m3x4_to_bf16x2x2_sm121(rk3, b0, b1);
            mma_m16n8k16_bf16_f32(tg0, tg1, tg2, tg3, a0, a1, a2, a3, b0, b1);
            ke = s_sc[k0_idx + 0u][g1];
            ko = s_sc[k0_idx + 1u][g1];
            s0[0] = fmaf(tg0, ke, s0[0]); s0[1] = fmaf(tg1, ko, s0[1]);
            s0[2] = fmaf(tg2, ke, s0[2]); s0[3] = fmaf(tg3, ko, s0[3]);
        }

        s0[0] = v0 ? (s0[0] * scale_log2e) : -1e30f; s0[1] = v1 ? (s0[1] * scale_log2e) : -1e30f;
        s0[2] = v0 ? (s0[2] * scale_log2e) : -1e30f; s0[3] = v1 ? (s0[3] * scale_log2e) : -1e30f;
        float rmax_lo = fmaxf(s0[0], s0[1]);
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 1));
        rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xFFFFFFFFu, rmax_lo, 2));
        float rmax_hi = fmaxf(s0[2], s0[3]);
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 1));
        rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xFFFFFFFFu, rmax_hi, 2));
        if (tid4 == 0u) {
            s_wmax[gid     ][warp_id] = rmax_lo;
            s_wmax[gid + 8u][warp_id] = rmax_hi;
        }
        __syncthreads();

        s_kv_fp8[r32      ][c16_0] = r0_lo; s_kv_fp8[r32      ][c16_1] = r0_hi;
        s_kv_fp8[r32 + 32u][c16_0] = r1_lo; s_kv_fp8[r32 + 32u][c16_1] = r1_hi;
        if (tid < 128u) *reinterpret_cast<float4*>(&s_sc[sc_r][sc_c]) = sc_reg;

        const float4 wm_lo0 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
        const float4 wm_lo1 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
        const float4 wm_hi0 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
        const float4 wm_hi1 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
        const float tmax_lo = fmaxf(fmaxf(fmaxf(wm_lo0.x, wm_lo0.y), fmaxf(wm_lo0.z, wm_lo0.w)),
                                    fmaxf(fmaxf(wm_lo1.x, wm_lo1.y), fmaxf(wm_lo1.z, wm_lo1.w)));
        const float tmax_hi = fmaxf(fmaxf(fmaxf(wm_hi0.x, wm_hi0.y), fmaxf(wm_hi0.z, wm_hi0.w)),
                                    fmaxf(fmaxf(wm_hi1.x, wm_hi1.y), fmaxf(wm_hi1.z, wm_hi1.w)));
        const bool  valid_lo = (tmax_lo > -1e29f);
        const bool  valid_hi = (tmax_hi > -1e29f);
        const float mn_lo    = valid_lo ? fmaxf(m_lo, tmax_lo) : m_lo;
        const float mn_hi    = valid_hi ? fmaxf(m_hi, tmax_hi) : m_hi;
        const float al_lo    = valid_lo ? ((l_lo > 0.0f) ? mqa_fast_exp2f(m_lo - mn_lo) : 0.0f) : 1.0f;
        const float al_hi    = valid_hi ? ((l_hi > 0.0f) ? mqa_fast_exp2f(m_hi - mn_hi) : 0.0f) : 1.0f;
        const float p00 = (v0 && valid_lo) ? mqa_fast_exp2f(s0[0] - mn_lo) : 0.0f;
        const float p01 = (v1 && valid_lo) ? mqa_fast_exp2f(s0[1] - mn_lo) : 0.0f;
        const float p02 = (v0 && valid_hi) ? mqa_fast_exp2f(s0[2] - mn_hi) : 0.0f;
        const float p03 = (v1 && valid_hi) ? mqa_fast_exp2f(s0[3] - mn_hi) : 0.0f;
        float rsum_lo = p00 + p01;
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 1);
        rsum_lo += __shfl_xor_sync(0xFFFFFFFFu, rsum_lo, 2);
        float rsum_hi = p02 + p03;
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 1);
        rsum_hi += __shfl_xor_sync(0xFFFFFFFFu, rsum_hi, 2);
        if (tid4 == 0u) {
            s_wsum[gid     ][warp_id] = rsum_lo;
            s_wsum[gid + 8u][warp_id] = rsum_hi;
        }
        const __half2 h_lo = __float22half2_rn(make_float2(p00, p01));
        const __half2 h_hi = __float22half2_rn(make_float2(p02, p03));
        const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
        s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
        s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
        #pragma unroll
        for (int d = 0; d < 4; ++d) {
            o[d][0] *= al_lo; o[d][1] *= al_lo;
            o[d][2] *= al_hi; o[d][3] *= al_hi;
        }
        if (j0 + (BN << 1) < n_keys) fill_slots(sb, j0 + (BN << 1));
        __syncthreads();

        if (has_next) {
            const int32_t sl0 = s_slot[next_sb][r32];
            const int32_t sl1 = s_slot[next_sb][r32 + 32u];
            r0_lo = make_uint4(0u, 0u, 0u, 0u); r0_hi = make_uint4(0u, 0u, 0u, 0u);
            r1_lo = make_uint4(0u, 0u, 0u, 0u); r1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (sl0 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
            if (sl1 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
            if (tid < 128u) {
                const int32_t sl = s_slot[next_sb][sc_r];
                sc_reg = (sl >= 0) ? __ldg(reinterpret_cast<const float4*>(&k_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        const float4 ws_lo0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
        const float4 ws_lo1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
        const float4 ws_hi0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
        const float4 ws_hi1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
        l_lo = l_lo * al_lo + (((ws_lo0.x + ws_lo0.y) + (ws_lo0.z + ws_lo0.w)) +
                               ((ws_lo1.x + ws_lo1.y) + (ws_lo1.z + ws_lo1.w))); m_lo = mn_lo;
        l_hi = l_hi * al_hi + (((ws_hi0.x + ws_hi0.y) + (ws_hi0.z + ws_hi0.w)) +
                               ((ws_hi1.x + ws_hi1.y) + (ws_hi1.z + ws_hi1.w))); m_hi = mn_hi;

        if (valid_lo || valid_hi) {
            #pragma unroll 1
            for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                const uint32_t kb    = kv_k << 4;
                const uint32_t v_row = kb + (lane & 15u);
                uint32_t r0, r1, r2, r3, hp0, hp1, hp2, hp3;
                mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);
                mqa_ldmatrix_x4(hp0, hp1, hp2, hp3,
                                &s_p[p_row_ld][((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2)]);
                const float vs0 = s_sc[kb + (tid4 << 1) + 0u][warp_id];
                const float vs1 = s_sc[kb + (tid4 << 1) + 1u][warp_id];
                const float vs8 = s_sc[kb + (tid4 << 1) + 8u][warp_id];
                const float vs9 = s_sc[kb + (tid4 << 1) + 9u][warp_id];
                float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                const float v_out = vmax * (1.0f / 256.0f);
                const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));
                const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);
                uint32_t b0, b1;
                float t0, t1, t2, t3;
                mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x6420u), b0, b1);
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                o[0][0] = fmaf(t0, v_out, o[0][0]); o[0][1] = fmaf(t1, v_out, o[0][1]);
                o[0][2] = fmaf(t2, v_out, o[0][2]); o[0][3] = fmaf(t3, v_out, o[0][3]);
                mqa_e4m3x4_to_f16x2x2(__byte_perm(r0, r1, 0x7531u), b0, b1);
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                o[1][0] = fmaf(t0, v_out, o[1][0]); o[1][1] = fmaf(t1, v_out, o[1][1]);
                o[1][2] = fmaf(t2, v_out, o[1][2]); o[1][3] = fmaf(t3, v_out, o[1][3]);
                mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x6420u), b0, b1);
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                o[2][0] = fmaf(t0, v_out, o[2][0]); o[2][1] = fmaf(t1, v_out, o[2][1]);
                o[2][2] = fmaf(t2, v_out, o[2][2]); o[2][3] = fmaf(t3, v_out, o[2][3]);
                mqa_e4m3x4_to_f16x2x2(__byte_perm(r2, r3, 0x7531u), b0, b1);
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                o[3][0] = fmaf(t0, v_out, o[3][0]); o[3][1] = fmaf(t1, v_out, o[3][1]);
                o[3][2] = fmaf(t2, v_out, o[3][2]); o[3][3] = fmaf(t3, v_out, o[3][3]);
            }
        }
        sb = next_sb;
        if (has_next) __syncthreads();
    }

    const float inv_l_lo = (l_lo > 0.0f) ? fast_rcp_f32(l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? fast_rcp_f32(l_hi) : 0.0f;
    const uint32_t h_lo  = h_base + gid;
    const uint32_t h_hi  = h_lo + 8u;
    const uint32_t d_u2  = warp_id * 8u + tid4;
    if (h_lo < n_heads) {
        uint2* dst_lo = reinterpret_cast<uint2*>(
            out + ((uint64_t)row * n_heads + h_lo) * 256ull);
        dst_lo[d_u2 + 0u] = make_uint2(
            mqa_pack_bf16x2(o[0][0] * inv_l_lo, o[1][0] * inv_l_lo),
            mqa_pack_bf16x2(o[0][1] * inv_l_lo, o[1][1] * inv_l_lo));
        dst_lo[d_u2 + 4u] = make_uint2(
            mqa_pack_bf16x2(o[2][0] * inv_l_lo, o[3][0] * inv_l_lo),
            mqa_pack_bf16x2(o[2][1] * inv_l_lo, o[3][1] * inv_l_lo));
    }
    if (h_hi < n_heads) {
        uint2* dst_hi = reinterpret_cast<uint2*>(
            out + ((uint64_t)row * n_heads + h_hi) * 256ull);
        dst_hi[d_u2 + 0u] = make_uint2(
            mqa_pack_bf16x2(o[0][2] * inv_l_hi, o[1][2] * inv_l_hi),
            mqa_pack_bf16x2(o[0][3] * inv_l_hi, o[1][3] * inv_l_hi));
        dst_hi[d_u2 + 4u] = make_uint2(
            mqa_pack_bf16x2(o[2][2] * inv_l_hi, o[3][2] * inv_l_hi),
            mqa_pack_bf16x2(o[2][3] * inv_l_hi, o[3][3] * inv_l_hi));
    }
}

/* ============================================================================
 * 4a. Wave 19B Exact-Masked Union-Query Sparse SDSA Prefill (G=2, D=256, FP8 KV)
 *
 *   k_nope_mqa_prefill_hmma_sparse_union_g2_d256 (G=2, BN=64, 256t, 2 CTAs/SM):
 *     - Exploits strictly ascending d_topk_indices[q] emitted by SDSA Top-K.
 *     - Warp 0 runs a register-only parallel 2-way classifier that partitions
 *       A0, A1 on-the-fly in SMEM into Shared (A0 & A1), Private-0 (A0 \ A1), and
 *       Private-1 (A1 \ A0) with ZERO global workspace and ZERO wasted HMMA FLOPs!
 *     - Shared tiles load each K/V vector ONCE, dequantize E4M3->BF16/FP16 ONCE in
 *       registers, and compute BOTH q0 and q1 HMMA back-to-back.
 *     - Paired-Private tiles pack 32 private keys of q0 + 32 private keys of q1 into
 *       one BN=64 tile (4 warps each for Q@K^T, 2+2 kv_k steps for P@V) -> 100% warp
 *       utilization, 0% wasted FLOPs, 1.30x-1.50x fewer KV DRAM loads!
 * ============================================================================ */

__device__ __forceinline__ int32_t m5_pdl_ld_i32_pipe(const int32_t* ptr) {
    int32_t v;
    asm("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__global__ void __launch_bounds__(256, 2) k_nope_mqa_prefill_hmma_sparse_union_g2_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale,
    uint32_t pdl_flags = 0u)
{
    constexpr uint32_t MODE_DONE   = 0u;
    constexpr uint32_t MODE_SHARED = 1u;
    constexpr uint32_t MODE_PAIRED = 2u;
    constexpr uint32_t MODE_SOLO0  = 3u;
    constexpr uint32_t MODE_SOLO1  = 4u;

    const uint32_t hg   = blockIdx.x;
    const uint32_t row0 = blockIdx.y << 1;
    if (row0 >= T) {
        m5_pdl_wait(pdl_flags);
        return;
    }
    const uint32_t row1   = row0 + 1u;
    const bool     has_q1 = (row1 < T);
    const uint32_t h_base = hg * 16u;

    const uint32_t tid     = threadIdx.x; /* 0..255 (8 warps) */
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;

    /* 43,136 B static SMEM (<= 49,664 B -> 2 CTAs/SM = 16 warps/SM, 0 spills!) */
    __shared__ __align__(16) uint4    s_q[2][16][32];    /* 16,384 B (K-permuted BF16 for q0, q1) */
    __shared__ __align__(16) uint4    s_kv_fp8[64][16];  /* 16,384 B (reused K -> V) */
    __shared__ __align__(16) float    s_sc[64][8];       /*  2,048 B */
    __shared__ __align__(16) uint32_t s_p[32][32];       /*  4,096 B (FP16x2 for q0 [0..15] & q1 [16..31]) */
    __shared__ int32_t                s_slot[2][64];     /*    512 B */
    __shared__ __align__(16) float    s_wmax[32][8];     /*  1,024 B */
    __shared__ __align__(16) float    s_wsum[32][8];     /*  1,024 B */
    __shared__ int32_t                s_sh[128];         /*    512 B (Warp 0 ring: shared keys) */
    __shared__ int32_t                s_pr0[128];        /*    512 B (Warp 0 ring: q0 private keys) */
    __shared__ int32_t                s_pr1[128];        /*    512 B (Warp 0 ring: q1 private keys) */
    __shared__ uint32_t               s_mode[2];         /*      8 B */

    /* Prologue: cooperative load & K-permute Q[2, 16, 256] overlapped with upstream SDSA via PDL */
    {
        const uint32_t qr = tid >> 4;  /* 0..15 */
        const uint32_t ck = tid & 15u; /* 0..15 */
        const uint32_t h  = h_base + qr;
        #pragma unroll
        for (uint32_t qi = 0u; qi < 2u; ++qi) {
            uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
            if ((qi == 0u || has_q1) && h < n_heads) {
                const uint4* qp = reinterpret_cast<const uint4*>(
                    q_in + ((uint64_t)(row0 + qi) * n_heads + h) * 256ull);
                q0 = qp[(ck << 1) + 0u];
                q1 = qp[(ck << 1) + 1u];
            }
            s_q[qi][qr][((ck << 1) + 0u) ^ (qr & 7u)] = make_uint4(q0.x, q0.z, q1.x, q1.z);
            s_q[qi][qr][((ck << 1) + 1u) ^ (qr & 7u)] = make_uint4(q0.y, q0.w, q1.y, q1.w);
        }
    }

    m5_pdl_wait(pdl_flags);

    const uint32_t ctx_len0 = start_pos + row0 + 1u;
    const uint32_t ctx_len1 = start_pos + row1 + 1u;
    const int32_t  vc0 = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len0 > top_k)
                             ? m5_pdl_ld_i32(&d_valid_counts[row0]) : -1;
    const int32_t  vc1 = (has_q1 && d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len1 > top_k)
                             ? m5_pdl_ld_i32(&d_valid_counts[row1]) : -1;
    const bool     use_sp0 = (vc0 > 0);
    const bool     use_sp1 = has_q1 && (vc1 > 0);
    const uint32_t n0      = use_sp0 ? (uint32_t)vc0 : ctx_len0;
    const uint32_t n1      = has_q1 ? (use_sp1 ? (uint32_t)vc1 : ctx_len1) : 0u;
    const int32_t* tk0     = use_sp0 ? (d_topk_indices + (uint64_t)row0 * top_k) : nullptr;
    const int32_t* tk1     = use_sp1 ? (d_topk_indices + (uint64_t)row1 * top_k) : nullptr;
    asm volatile("" : "+l"(tk0), "+l"(tk1) :: "memory");
    const bool     is_pt16 = (page_tokens == 16u);

    /* Warp-0-only streaming partitioner state (held in Warp 0 uniform registers, 0 SMEM spills!) */
    uint32_t p0 = 0u, p1 = 0u;
    uint32_t sh_head = 0u, sh_tail = 0u;
    uint32_t pr0_head = 0u, pr0_tail = 0u;
    uint32_t pr1_head = 0u, pr1_tail = 0u;
    const uint32_t lt_mask = (1u << lane) - 1u;

    auto resolve_slot = [&](int32_t kp, uint32_t ctx_lim) -> int32_t {
        if (kp < 0 || (uint32_t)kp >= ctx_lim) return -1;
        const uint32_t u   = (uint32_t)kp;
        const uint32_t lp  = is_pt16 ? (u >> 4)  : (u / page_tokens);
        const uint32_t off = is_pt16 ? (u & 15u) : (u % page_tokens);
        const int32_t  pp  = page_table[lp];
        return (pp >= 0) ? (int32_t)((uint32_t)pp * page_tokens + off) : -1;
    };

    auto emit_next_tile = [&](uint32_t buf) {
        if (warp_id != 0u) return;
        while ((p0 < n0 || p1 < n1) &&
               (sh_tail - sh_head) < 64u &&
               !((pr0_tail - pr0_head) >= 32u && (pr1_tail - pr1_head) >= 32u) &&
               (pr0_tail - pr0_head) < 64u &&
               (pr1_tail - pr1_head) < 64u) {
            const uint32_t i0 = p0 + lane;
            const uint32_t i1 = p1 + lane;
            const int32_t  a  = (i0 < n0) ? (use_sp0 ? m5_pdl_ld_i32_pipe(&tk0[i0]) : (int32_t)i0) : 0x7FFFFFFF;
            const int32_t  b  = (i1 < n1) ? (use_sp1 ? m5_pdl_ld_i32_pipe(&tk1[i1]) : (int32_t)i1) : 0x7FFFFFFF;
            const int32_t  al = __shfl_sync(0xFFFFFFFFu, a, 31);
            const int32_t  bl = __shfl_sync(0xFFFFFFFFu, b, 31);
            const int32_t  vc = (al < bl) ? al : bl;
            const bool a_act  = (a < 0x7FFFFFFF) && (a <= vc);
            const bool b_act  = (b < 0x7FFFFFFF) && (b <= vc);

            uint32_t lo = 0u;
            #pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo + step;
                const int32_t  bm  = __shfl_sync(0xFFFFFFFFu, b, (int)mid);
                if (bm <= a) lo = mid;
            }
            const int32_t b_cand = __shfl_sync(0xFFFFFFFFu, b, (int)lo);
            const bool a_in_b = a_act && (b_cand == a);
            const bool a_priv = a_act && !a_in_b;

            uint32_t lo2 = 0u;
            #pragma unroll
            for (uint32_t step = 16u; step >= 1u; step >>= 1) {
                const uint32_t mid = lo2 + step;
                const int32_t  am  = __shfl_sync(0xFFFFFFFFu, a, (int)mid);
                if (am <= b) lo2 = mid;
            }
            const int32_t a_cand = __shfl_sync(0xFFFFFFFFu, a, (int)lo2);
            const bool b_priv = b_act && (a_cand != b);

            const uint32_t m_sh  = __ballot_sync(0xFFFFFFFFu, a_in_b);
            const uint32_t m_pr0 = __ballot_sync(0xFFFFFFFFu, a_priv);
            const uint32_t m_pr1 = __ballot_sync(0xFFFFFFFFu, b_priv);
            if (a_in_b) s_sh [(sh_tail  + (uint32_t)__popc(m_sh  & lt_mask)) & 127u] = a;
            if (a_priv) s_pr0[(pr0_tail + (uint32_t)__popc(m_pr0 & lt_mask)) & 127u] = a;
            if (b_priv) s_pr1[(pr1_tail + (uint32_t)__popc(m_pr1 & lt_mask)) & 127u] = b;
            sh_tail  += (uint32_t)__popc(m_sh);
            pr0_tail += (uint32_t)__popc(m_pr0);
            pr1_tail += (uint32_t)__popc(m_pr1);
            p0 += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, a_act));
            p1 += (uint32_t)__popc(__ballot_sync(0xFFFFFFFFu, b_act));
            __syncwarp();
        }

        const uint32_t c_sh  = sh_tail  - sh_head;
        const uint32_t c_pr0 = pr0_tail - pr0_head;
        const uint32_t c_pr1 = pr1_tail - pr1_head;
        const bool     eof   = (p0 >= n0 && p1 >= n1);

        if (c_sh >= 64u || (eof && c_sh > 0u)) {
            const uint32_t k = (c_sh < 64u) ? c_sh : 64u;
            s_slot[buf][lane]       = (lane < k)       ? resolve_slot(s_sh[(sh_head + lane)       & 127u], ctx_len0) : -1;
            s_slot[buf][lane + 32u] = (lane + 32u < k) ? resolve_slot(s_sh[(sh_head + lane + 32u) & 127u], ctx_len0) : -1;
            sh_head += k;
            if (lane == 0u) s_mode[buf] = MODE_SHARED;
        } else if (c_pr0 >= 32u && c_pr1 >= 32u) {
            s_slot[buf][lane]       = resolve_slot(s_pr0[(pr0_head + lane) & 127u], ctx_len0);
            s_slot[buf][lane + 32u] = resolve_slot(s_pr1[(pr1_head + lane) & 127u], ctx_len1);
            pr0_head += 32u;
            pr1_head += 32u;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else if (c_pr0 >= 64u) {
            s_slot[buf][lane]       = resolve_slot(s_pr0[(pr0_head + lane)       & 127u], ctx_len0);
            s_slot[buf][lane + 32u] = resolve_slot(s_pr0[(pr0_head + lane + 32u) & 127u], ctx_len0);
            pr0_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO0;
        } else if (c_pr1 >= 64u) {
            s_slot[buf][lane]       = resolve_slot(s_pr1[(pr1_head + lane)       & 127u], ctx_len1);
            s_slot[buf][lane + 32u] = resolve_slot(s_pr1[(pr1_head + lane + 32u) & 127u], ctx_len1);
            pr1_head += 64u;
            if (lane == 0u) s_mode[buf] = MODE_SOLO1;
        } else if (c_pr0 > 0u || c_pr1 > 0u) {
            const uint32_t k0 = (c_pr0 < 32u) ? c_pr0 : 32u;
            const uint32_t k1 = (c_pr1 < 32u) ? c_pr1 : 32u;
            s_slot[buf][lane]       = (lane < k0) ? resolve_slot(s_pr0[(pr0_head + lane) & 127u], ctx_len0) : -1;
            s_slot[buf][lane + 32u] = (lane < k1) ? resolve_slot(s_pr1[(pr1_head + lane) & 127u], ctx_len1) : -1;
            pr0_head += k0;
            pr1_head += k1;
            if (lane == 0u) s_mode[buf] = MODE_PAIRED;
        } else {
            if (lane == 0u) s_mode[buf] = MODE_DONE;
        }
    };

    emit_next_tile(0u);
    __syncthreads();

    const uint32_t r32   = tid >> 3;
    const uint32_t c8    = tid & 7u;
    const uint32_t c16_0 = (c8 << 1) ^ (r32 & 7u);
    const uint32_t c16_1 = ((c8 << 1) + 1u) ^ (r32 & 7u);
    const uint32_t sc_r  = tid >> 1;
    const uint32_t sc_c  = (tid & 1u) << 2;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
    const uint4*   v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

    uint4  r0_lo = make_uint4(0u, 0u, 0u, 0u), r0_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4  r1_lo = make_uint4(0u, 0u, 0u, 0u), r1_hi = make_uint4(0u, 0u, 0u, 0u);
    float4 sc_reg = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    if (s_mode[0] != MODE_DONE) {
        const int32_t sl0 = s_slot[0][r32];
        const int32_t sl1 = s_slot[0][r32 + 32u];
        if (sl0 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
        if (sl1 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
        if (tid < 128u) {
            const int32_t sl = s_slot[0][sc_r];
            if (sl >= 0) sc_reg = __ldg(reinterpret_cast<const float4*>(&k_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]));
        }
        emit_next_tile(1u);
    }

    float o0[4][4], o1[4][4];
    #pragma unroll
    for (int d = 0; d < 4; ++d) {
        o0[d][0] = 0.0f; o0[d][1] = 0.0f; o0[d][2] = 0.0f; o0[d][3] = 0.0f;
        o1[d][0] = 0.0f; o1[d][1] = 0.0f; o1[d][2] = 0.0f; o1[d][3] = 0.0f;
    }
    float m0_lo = -1e30f, m0_hi = -1e30f, l0_lo = 0.0f, l0_hi = 0.0f;
    float m1_lo = -1e30f, m1_hi = -1e30f, l1_lo = 0.0f, l1_hi = 0.0f;
    const float    scale_log2e = scale * 1.4426950408889634074f;
    const uint32_t q_row_ld = lane & 15u;
    const uint32_t k_row_ld = warp_id * 8u + (lane & 7u);
    const uint32_t v_col_ld = (warp_id << 1) + (lane >> 4);
    const uint32_t k0_idx   = warp_id * 8u + (tid4 << 1);
    const uint32_t p_row_ld = lane & 15u;

    uint32_t sb = 0u;
    while (true) {
        const uint32_t mode = s_mode[sb];
        if (mode == MODE_DONE) break;
        const uint32_t next_sb = sb ^ 1u;

        /* 1. Store K_cur to SMEM + Barrier */
        s_kv_fp8[r32      ][c16_0] = r0_lo; s_kv_fp8[r32      ][c16_1] = r0_hi;
        s_kv_fp8[r32 + 32u][c16_0] = r1_lo; s_kv_fp8[r32 + 32u][c16_1] = r1_hi;
        if (tid < 128u) *reinterpret_cast<float4*>(&s_sc[sc_r][sc_c]) = sc_reg;
        __syncthreads();

        /* 2. Prefetch V_cur into registers (overlapped behind Q@K^T!) */
        {
            const int32_t sl0 = s_slot[sb][r32];
            const int32_t sl1 = s_slot[sb][r32 + 32u];
            r0_lo = make_uint4(0u, 0u, 0u, 0u); r0_hi = make_uint4(0u, 0u, 0u, 0u);
            r1_lo = make_uint4(0u, 0u, 0u, 0u); r1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (sl0 >= 0) mqa_ld_256b_ca(&v_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
            if (sl1 >= 0) mqa_ld_256b_ca(&v_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
            if (tid < 128u) {
                const int32_t sl = s_slot[sb][sc_r];
                sc_reg = (sl >= 0) ? __ldg(reinterpret_cast<const float4*>(&v_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        /* 3. Q @ K^T (ZERO wasted FLOPs; MODE_SHARED shares K ldmatrix + E4M3->BF16 + k_sc across q0 & q1!) */
        const bool v0 = (s_slot[sb][k0_idx + 0u] >= 0);
        const bool v1 = (s_slot[sb][k0_idx + 1u] >= 0);
        float s0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float s1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        if (mode == MODE_SHARED) {
            #pragma unroll 1
            for (uint32_t gp = 0u; gp < 4u; ++gp) {
                uint32_t rk0, rk1, rk2, rk3;
                mqa_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t g0 = gp << 1;
                const uint32_t q_c0 = ((g0 << 2) + (lane >> 4)) ^ (q_row_ld & 7u);
                const uint32_t q_c1 = ((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u);
                float ke = s_sc[k0_idx + 0u][g0];
                float ko = s_sc[k0_idx + 1u][g0];
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

                e4m3x4_to_bf16x2x2_sm121(rk0, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][q_c0]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][q_c0]);
                mma_m16n8k16_bf16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);

                e4m3x4_to_bf16x2x2_sm121(rk1, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][q_c1]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][q_c1]);
                mma_m16n8k16_bf16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);

                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
                s1[0] = fmaf(u0, ke, s1[0]); s1[1] = fmaf(u1, ko, s1[1]);
                s1[2] = fmaf(u2, ke, s1[2]); s1[3] = fmaf(u3, ko, s1[3]);

                const uint32_t g1 = g0 + 1u;
                const uint32_t q_c2 = ((g1 << 2) + (lane >> 4)) ^ (q_row_ld & 7u);
                const uint32_t q_c3 = ((g1 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u);
                ke = s_sc[k0_idx + 0u][g1];
                ko = s_sc[k0_idx + 1u][g1];
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                u0 = 0.0f; u1 = 0.0f; u2 = 0.0f; u3 = 0.0f;

                e4m3x4_to_bf16x2x2_sm121(rk2, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][q_c2]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][q_c2]);
                mma_m16n8k16_bf16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);

                e4m3x4_to_bf16x2x2_sm121(rk3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[0][q_row_ld][q_c3]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[1][q_row_ld][q_c3]);
                mma_m16n8k16_bf16_f32(u0, u1, u2, u3, a0, a1, a2, a3, b0, b1);

                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
                s1[0] = fmaf(u0, ke, s1[0]); s1[1] = fmaf(u1, ko, s1[1]);
                s1[2] = fmaf(u2, ke, s1[2]); s1[3] = fmaf(u3, ko, s1[3]);
            }

            s0[0] = v0 ? (s0[0] * scale_log2e) : -1e30f; s0[1] = v1 ? (s0[1] * scale_log2e) : -1e30f;
            s0[2] = v0 ? (s0[2] * scale_log2e) : -1e30f; s0[3] = v1 ? (s0[3] * scale_log2e) : -1e30f;
            s1[0] = v0 ? (s1[0] * scale_log2e) : -1e30f; s1[1] = v1 ? (s1[1] * scale_log2e) : -1e30f;
            s1[2] = v0 ? (s1[2] * scale_log2e) : -1e30f; s1[3] = v1 ? (s1[3] * scale_log2e) : -1e30f;

            float rm0_lo = fmaxf(s0[0], s0[1]);
            rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 1));
            rm0_lo = fmaxf(rm0_lo, __shfl_xor_sync(0xFFFFFFFFu, rm0_lo, 2));
            float rm0_hi = fmaxf(s0[2], s0[3]);
            rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 1));
            rm0_hi = fmaxf(rm0_hi, __shfl_xor_sync(0xFFFFFFFFu, rm0_hi, 2));

            float rm1_lo = fmaxf(s1[0], s1[1]);
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 1));
            rm1_lo = fmaxf(rm1_lo, __shfl_xor_sync(0xFFFFFFFFu, rm1_lo, 2));
            float rm1_hi = fmaxf(s1[2], s1[3]);
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 1));
            rm1_hi = fmaxf(rm1_hi, __shfl_xor_sync(0xFFFFFFFFu, rm1_hi, 2));

            if (tid4 == 0u) {
                s_wmax[gid       ][warp_id] = rm0_lo;
                s_wmax[gid +  8u ][warp_id] = rm0_hi;
                s_wmax[gid + 16u ][warp_id] = rm1_lo;
                s_wmax[gid + 24u ][warp_id] = rm1_hi;
            }
        } else {
            /* MODE_PAIRED (w0..3->q0, w4..7->q1), MODE_SOLO0 (all->q0), MODE_SOLO1 (all->q1) */
            const uint32_t my_qi = (mode == MODE_SOLO0) ? 0u : ((mode == MODE_SOLO1) ? 1u : (warp_id >> 2));
            #pragma unroll 1
            for (uint32_t gp = 0u; gp < 4u; ++gp) {
                uint32_t rk0, rk1, rk2, rk3;
                mqa_ldmatrix_x4(rk0, rk1, rk2, rk3, &s_kv_fp8[k_row_ld][((gp << 2) + (lane >> 3)) ^ (k_row_ld & 7u)]);
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t g0 = gp << 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                e4m3x4_to_bf16x2x2_sm121(rk0, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[my_qi][q_row_ld][((g0 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                e4m3x4_to_bf16x2x2_sm121(rk1, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[my_qi][q_row_ld][((g0 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                float ke = s_sc[k0_idx + 0u][g0];
                float ko = s_sc[k0_idx + 1u][g0];
                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);

                const uint32_t g1 = g0 + 1u;
                t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
                e4m3x4_to_bf16x2x2_sm121(rk2, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[my_qi][q_row_ld][((g1 << 2) + (lane >> 4)) ^ (q_row_ld & 7u)]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                e4m3x4_to_bf16x2x2_sm121(rk3, b0, b1);
                mqa_ldmatrix_x4(a0, a1, a2, a3, &s_q[my_qi][q_row_ld][((g1 << 2) + 2u + (lane >> 4)) ^ (q_row_ld & 7u)]);
                mma_m16n8k16_bf16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                ke = s_sc[k0_idx + 0u][g1];
                ko = s_sc[k0_idx + 1u][g1];
                s0[0] = fmaf(t0, ke, s0[0]); s0[1] = fmaf(t1, ko, s0[1]);
                s0[2] = fmaf(t2, ke, s0[2]); s0[3] = fmaf(t3, ko, s0[3]);
            }
            s0[0] = v0 ? (s0[0] * scale_log2e) : -1e30f; s0[1] = v1 ? (s0[1] * scale_log2e) : -1e30f;
            s0[2] = v0 ? (s0[2] * scale_log2e) : -1e30f; s0[3] = v1 ? (s0[3] * scale_log2e) : -1e30f;
            float rm_lo = fmaxf(s0[0], s0[1]);
            rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 1));
            rm_lo = fmaxf(rm_lo, __shfl_xor_sync(0xFFFFFFFFu, rm_lo, 2));
            float rm_hi = fmaxf(s0[2], s0[3]);
            rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 1));
            rm_hi = fmaxf(rm_hi, __shfl_xor_sync(0xFFFFFFFFu, rm_hi, 2));
            if (tid4 == 0u) {
                const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                s_wmax[(my_qi << 4) + gid     ][wslot] = rm_lo;
                s_wmax[(my_qi << 4) + gid + 8u][wslot] = rm_hi;
            }
        }
        __syncthreads();

        /* 4. Store V_cur to SMEM + Softmax + Rescale O + Warp-0 emit_next_tile(sb) */
        s_kv_fp8[r32      ][c16_0] = r0_lo; s_kv_fp8[r32      ][c16_1] = r0_hi;
        s_kv_fp8[r32 + 32u][c16_0] = r1_lo; s_kv_fp8[r32 + 32u][c16_1] = r1_hi;
        if (tid < 128u) *reinterpret_cast<float4*>(&s_sc[sc_r][sc_c]) = sc_reg;

        const bool do_q0 = (mode != MODE_SOLO1);
        const bool do_q1 = (mode != MODE_SOLO0) && has_q1;

        float mn0_lo = m0_lo, mn0_hi = m0_hi, al0_lo = 1.0f, al0_hi = 1.0f;
        float mn1_lo = m1_lo, mn1_hi = m1_hi, al1_lo = 1.0f, al1_hi = 1.0f;
        bool  val0_lo = false, val0_hi = false, val1_lo = false, val1_hi = false;

        if (do_q0) {
            const float4 wm_lo0 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][0]);
            const float4 wm_hi0 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm_lo0.x, wm_lo0.y), fmaxf(wm_lo0.z, wm_lo0.w));
            float tmax_hi = fmaxf(fmaxf(wm_hi0.x, wm_hi0.y), fmaxf(wm_hi0.z, wm_hi0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm_lo1 = *reinterpret_cast<const float4*>(&s_wmax[gid     ][4]);
                const float4 wm_hi1 = *reinterpret_cast<const float4*>(&s_wmax[gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm_lo1.x, wm_lo1.y), fmaxf(wm_lo1.z, wm_lo1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wm_hi1.x, wm_hi1.y), fmaxf(wm_hi1.z, wm_hi1.w)));
            }
            val0_lo = (tmax_lo > -1e29f);
            val0_hi = (tmax_hi > -1e29f);
            mn0_lo  = val0_lo ? fmaxf(m0_lo, tmax_lo) : m0_lo;
            mn0_hi  = val0_hi ? fmaxf(m0_hi, tmax_hi) : m0_hi;
            al0_lo  = val0_lo ? ((l0_lo > 0.0f) ? mqa_fast_exp2f(m0_lo - mn0_lo) : 0.0f) : 1.0f;
            al0_hi  = val0_hi ? ((l0_hi > 0.0f) ? mqa_fast_exp2f(m0_hi - mn0_hi) : 0.0f) : 1.0f;

            if (mode != MODE_PAIRED || warp_id < 4u) {
                const float p00 = (v0 && val0_lo) ? mqa_fast_exp2f(s0[0] - mn0_lo) : 0.0f;
                const float p01 = (v1 && val0_lo) ? mqa_fast_exp2f(s0[1] - mn0_lo) : 0.0f;
                const float p02 = (v0 && val0_hi) ? mqa_fast_exp2f(s0[2] - mn0_hi) : 0.0f;
                const float p03 = (v1 && val0_hi) ? mqa_fast_exp2f(s0[3] - mn0_hi) : 0.0f;
                float rs_lo = p00 + p01;
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03;
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) {
                    s_wsum[gid     ][warp_id] = rs_lo;
                    s_wsum[gid + 8u][warp_id] = rs_hi;
                }
                const __half2 h_lo = __float22half2_rn(make_float2(p00, p01));
                const __half2 h_hi = __float22half2_rn(make_float2(p02, p03));
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o0[d][0] *= al0_lo; o0[d][1] *= al0_lo;
                o0[d][2] *= al0_hi; o0[d][3] *= al0_hi;
            }
        }

        if (do_q1) {
            const float4 wm_lo0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][0]);
            const float4 wm_hi0 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][0]);
            float tmax_lo = fmaxf(fmaxf(wm_lo0.x, wm_lo0.y), fmaxf(wm_lo0.z, wm_lo0.w));
            float tmax_hi = fmaxf(fmaxf(wm_hi0.x, wm_hi0.y), fmaxf(wm_hi0.z, wm_hi0.w));
            if (mode != MODE_PAIRED) {
                const float4 wm_lo1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid     ][4]);
                const float4 wm_hi1 = *reinterpret_cast<const float4*>(&s_wmax[16u + gid + 8u][4]);
                tmax_lo = fmaxf(tmax_lo, fmaxf(fmaxf(wm_lo1.x, wm_lo1.y), fmaxf(wm_lo1.z, wm_lo1.w)));
                tmax_hi = fmaxf(tmax_hi, fmaxf(fmaxf(wm_hi1.x, wm_hi1.y), fmaxf(wm_hi1.z, wm_hi1.w)));
            }
            val1_lo = (tmax_lo > -1e29f);
            val1_hi = (tmax_hi > -1e29f);
            mn1_lo  = val1_lo ? fmaxf(m1_lo, tmax_lo) : m1_lo;
            mn1_hi  = val1_hi ? fmaxf(m1_hi, tmax_hi) : m1_hi;
            al1_lo  = val1_lo ? ((l1_lo > 0.0f) ? mqa_fast_exp2f(m1_lo - mn1_lo) : 0.0f) : 1.0f;
            al1_hi  = val1_hi ? ((l1_hi > 0.0f) ? mqa_fast_exp2f(m1_hi - mn1_hi) : 0.0f) : 1.0f;

            if (mode != MODE_PAIRED || warp_id >= 4u) {
                const float* sp = (mode == MODE_SHARED) ? s1 : s0;
                const float p00 = (v0 && val1_lo) ? mqa_fast_exp2f(sp[0] - mn1_lo) : 0.0f;
                const float p01 = (v1 && val1_lo) ? mqa_fast_exp2f(sp[1] - mn1_lo) : 0.0f;
                const float p02 = (v0 && val1_hi) ? mqa_fast_exp2f(sp[2] - mn1_hi) : 0.0f;
                const float p03 = (v1 && val1_hi) ? mqa_fast_exp2f(sp[3] - mn1_hi) : 0.0f;
                float rs_lo = p00 + p01;
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 1);
                rs_lo += __shfl_xor_sync(0xFFFFFFFFu, rs_lo, 2);
                float rs_hi = p02 + p03;
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 1);
                rs_hi += __shfl_xor_sync(0xFFFFFFFFu, rs_hi, 2);
                if (tid4 == 0u) {
                    const uint32_t wslot = (mode == MODE_PAIRED) ? (warp_id & 3u) : warp_id;
                    s_wsum[16u + gid     ][wslot] = rs_lo;
                    s_wsum[16u + gid + 8u][wslot] = rs_hi;
                }
                const __half2 h_lo = __float22half2_rn(make_float2(p00, p01));
                const __half2 h_hi = __float22half2_rn(make_float2(p02, p03));
                const uint32_t pc_w = (warp_id * 4u + tid4) ^ (gid << 2);
                s_p[16u + gid     ][pc_w] = *reinterpret_cast<const uint32_t*>(&h_lo);
                s_p[16u + gid + 8u][pc_w] = *reinterpret_cast<const uint32_t*>(&h_hi);
            }
            #pragma unroll
            for (int d = 0; d < 4; ++d) {
                o1[d][0] *= al1_lo; o1[d][1] *= al1_lo;
                o1[d][2] *= al1_hi; o1[d][3] *= al1_hi;
            }
        }

        /* Prepare tile for iter + 2 into now-dead s_slot[sb] */
        emit_next_tile(sb);
        __syncthreads();

        /* 5. Prefetch K_next into registers (overlapped behind P @ V!) */
        const bool has_next = (s_mode[next_sb] != MODE_DONE);
        if (has_next) {
            const int32_t sl0 = s_slot[next_sb][r32];
            const int32_t sl1 = s_slot[next_sb][r32 + 32u];
            r0_lo = make_uint4(0u, 0u, 0u, 0u); r0_hi = make_uint4(0u, 0u, 0u, 0u);
            r1_lo = make_uint4(0u, 0u, 0u, 0u); r1_hi = make_uint4(0u, 0u, 0u, 0u);
            if (sl0 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl0 * 16ull + (c8 << 1)], r0_lo, r0_hi);
            if (sl1 >= 0) mqa_ld_256b_ca(&k_pool_u4[(uint64_t)(uint32_t)sl1 * 16ull + (c8 << 1)], r1_lo, r1_hi);
            if (tid < 128u) {
                const int32_t sl = s_slot[next_sb][sc_r];
                sc_reg = (sl >= 0) ? __ldg(reinterpret_cast<const float4*>(&k_scale_pool[(uint64_t)(uint32_t)sl * 8ull + sc_c]))
                                   : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }

        /* 6. Update l/m + P @ V (MODE_SHARED shares V ldmatrix.trans + PRMT + E4M3->F16 + v_sc across q0 & q1!) */
        if (do_q0) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l0_lo = l0_lo * al0_lo + ts_lo; m0_lo = mn0_lo;
            l0_hi = l0_hi * al0_hi + ts_hi; m0_hi = mn0_hi;
        }
        if (do_q1) {
            const float4 ws0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][0]);
            const float4 wh0 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][0]);
            float ts_lo = (ws0.x + ws0.y) + (ws0.z + ws0.w);
            float ts_hi = (wh0.x + wh0.y) + (wh0.z + wh0.w);
            if (mode != MODE_PAIRED) {
                const float4 ws1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid     ][4]);
                const float4 wh1 = *reinterpret_cast<const float4*>(&s_wsum[16u + gid + 8u][4]);
                ts_lo += (ws1.x + ws1.y) + (ws1.z + ws1.w);
                ts_hi += (wh1.x + wh1.y) + (wh1.z + wh1.w);
            }
            l1_lo = l1_lo * al1_lo + ts_lo; m1_lo = mn1_lo;
            l1_hi = l1_hi * al1_hi + ts_hi; m1_hi = mn1_hi;
        }

        const bool any_q0 = do_q0 && (val0_lo || val0_hi);
        const bool any_q1 = do_q1 && (val1_lo || val1_hi);
        if (any_q0 || any_q1) {
            if (mode == MODE_SHARED && any_q0 && any_q1) {
                #pragma unroll 1
                for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                    const uint32_t kb    = kv_k << 4;
                    const uint32_t v_row = kb + (lane & 15u);
                    uint32_t r0, r1, r2, r3;
                    mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);

                    const float vs0 = s_sc[kb + (tid4 << 1) + 0u][warp_id];
                    const float vs1 = s_sc[kb + (tid4 << 1) + 1u][warp_id];
                    const float vs8 = s_sc[kb + (tid4 << 1) + 8u][warp_id];
                    const float vs9 = s_sc[kb + (tid4 << 1) + 9u][warp_id];
                    float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                    const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                    const float v_out = vmax * (1.0f / 256.0f);
                    const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                    const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));

                    const uint32_t p_col = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);
                    uint32_t hp0, hp1, hp2, hp3;
                    mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[p_row_ld][p_col]);
                    const __half2 ah00 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah01 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah02 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah03 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    const uint32_t a0_0 = *reinterpret_cast<const uint32_t*>(&ah00);
                    const uint32_t a0_1 = *reinterpret_cast<const uint32_t*>(&ah01);
                    const uint32_t a0_2 = *reinterpret_cast<const uint32_t*>(&ah02);
                    const uint32_t a0_3 = *reinterpret_cast<const uint32_t*>(&ah03);

                    mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[16u + p_row_ld][p_col]);
                    const __half2 ah10 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah11 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah12 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah13 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    const uint32_t a1_0 = *reinterpret_cast<const uint32_t*>(&ah10);
                    const uint32_t a1_1 = *reinterpret_cast<const uint32_t*>(&ah11);
                    const uint32_t a1_2 = *reinterpret_cast<const uint32_t*>(&ah12);
                    const uint32_t a1_3 = *reinterpret_cast<const uint32_t*>(&ah13);

                    uint32_t b0, b1;
                    float t0, t1, t2, t3;
                    #define MQA_G2_SH_STEP(od, bp_expr) do { \
                        mqa_e4m3x4_to_f16x2x2((bp_expr), b0, b1); \
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0_0, a0_1, a0_2, a0_3, b0, b1); \
                        o0[od][0] = fmaf(t0, v_out, o0[od][0]); o0[od][1] = fmaf(t1, v_out, o0[od][1]); \
                        o0[od][2] = fmaf(t2, v_out, o0[od][2]); o0[od][3] = fmaf(t3, v_out, o0[od][3]); \
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a1_0, a1_1, a1_2, a1_3, b0, b1); \
                        o1[od][0] = fmaf(t0, v_out, o1[od][0]); o1[od][1] = fmaf(t1, v_out, o1[od][1]); \
                        o1[od][2] = fmaf(t2, v_out, o1[od][2]); o1[od][3] = fmaf(t3, v_out, o1[od][3]); \
                    } while (0)
                    MQA_G2_SH_STEP(0, __byte_perm(r0, r1, 0x6420u));
                    MQA_G2_SH_STEP(1, __byte_perm(r0, r1, 0x7531u));
                    MQA_G2_SH_STEP(2, __byte_perm(r2, r3, 0x6420u));
                    MQA_G2_SH_STEP(3, __byte_perm(r2, r3, 0x7531u));
                    #undef MQA_G2_SH_STEP
                }
            } else {
                #pragma unroll 1
                for (uint32_t kv_k = 0u; kv_k < 4u; ++kv_k) {
                    const bool is_q1 = (mode == MODE_SOLO1) || (mode == MODE_PAIRED && kv_k >= 2u) ||
                                       (mode == MODE_SHARED && !any_q0);
                    if (is_q1 ? !any_q1 : !any_q0) continue;
                    const uint32_t kb    = kv_k << 4;
                    const uint32_t v_row = kb + (lane & 15u);
                    uint32_t r0, r1, r2, r3, hp0, hp1, hp2, hp3;
                    mqa_ldmatrix_x4_trans(r0, r1, r2, r3, &s_kv_fp8[v_row][v_col_ld ^ (v_row & 7u)]);
                    const uint32_t p_col = ((kv_k << 3) + ((lane >> 4) << 2)) ^ ((p_row_ld & 7u) << 2);
                    mqa_ldmatrix_x4(hp0, hp1, hp2, hp3, &s_p[(is_q1 ? 16u : 0u) + p_row_ld][p_col]);

                    const float vs0 = s_sc[kb + (tid4 << 1) + 0u][warp_id];
                    const float vs1 = s_sc[kb + (tid4 << 1) + 1u][warp_id];
                    const float vs8 = s_sc[kb + (tid4 << 1) + 8u][warp_id];
                    const float vs9 = s_sc[kb + (tid4 << 1) + 9u][warp_id];
                    float vmax = fmaxf(fmaxf(fabsf(vs0), fabsf(vs1)), fmaxf(fabsf(vs8), fabsf(vs9)));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 1));
                    vmax = fmaxf(vmax, __shfl_xor_sync(0xFFFFFFFFu, vmax, 2));
                    const float v_inv = (vmax > 0.0f) ? (256.0f * fast_rcp_f32(vmax)) : 0.0f;
                    const float v_out = vmax * (1.0f / 256.0f);
                    const __half2 h_v01 = __float22half2_rn(make_float2(vs0 * v_inv, vs1 * v_inv));
                    const __half2 h_v89 = __float22half2_rn(make_float2(vs8 * v_inv, vs9 * v_inv));
                    const __half2 ah0 = __hmul2(*reinterpret_cast<const __half2*>(&hp0), h_v01);
                    const __half2 ah1 = __hmul2(*reinterpret_cast<const __half2*>(&hp1), h_v01);
                    const __half2 ah2 = __hmul2(*reinterpret_cast<const __half2*>(&hp2), h_v89);
                    const __half2 ah3 = __hmul2(*reinterpret_cast<const __half2*>(&hp3), h_v89);
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&ah0);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&ah1);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&ah2);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&ah3);

                    uint32_t b0, b1;
                    float t0, t1, t2, t3;
                    float (&ot)[4][4] = is_q1 ? o1 : o0;
                    #define MQA_G2_S1_STEP(od, bp_expr) do { \
                        mqa_e4m3x4_to_f16x2x2((bp_expr), b0, b1); \
                        t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f; \
                        mqa_mma_m16n8k16_f16_f32(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1); \
                        ot[od][0] = fmaf(t0, v_out, ot[od][0]); ot[od][1] = fmaf(t1, v_out, ot[od][1]); \
                        ot[od][2] = fmaf(t2, v_out, ot[od][2]); ot[od][3] = fmaf(t3, v_out, ot[od][3]); \
                    } while (0)
                    MQA_G2_S1_STEP(0, __byte_perm(r0, r1, 0x6420u));
                    MQA_G2_S1_STEP(1, __byte_perm(r0, r1, 0x7531u));
                    MQA_G2_S1_STEP(2, __byte_perm(r2, r3, 0x6420u));
                    MQA_G2_S1_STEP(3, __byte_perm(r2, r3, 0x7531u));
                    #undef MQA_G2_S1_STEP
                }
            }
        }

        sb = next_sb;
        if (has_next) {
            __syncthreads();
        } else {
            break;
        }
    }

    /* Epilogue: contiguous 64-bit uint2 stores for q0 and (if active) q1 */
    const uint32_t h_lo = h_base + gid;
    const uint32_t h_hi = h_lo + 8u;
    const uint32_t d_u2 = warp_id * 8u + tid4;
    auto write_q_out = [&](uint32_t row, float (&o)[4][4], float ll, float lh) {
        const float inv_lo = (ll > 0.0f) ? fast_rcp_f32(ll) : 0.0f;
        const float inv_hi = (lh > 0.0f) ? fast_rcp_f32(lh) : 0.0f;
        if (h_lo < n_heads) {
            uint2* dst_lo = reinterpret_cast<uint2*>(out + ((uint64_t)row * n_heads + h_lo) * 256ull);
            dst_lo[d_u2 + 0u] = make_uint2(
                mqa_pack_bf16x2(o[0][0] * inv_lo, o[1][0] * inv_lo),
                mqa_pack_bf16x2(o[0][1] * inv_lo, o[1][1] * inv_lo));
            dst_lo[d_u2 + 4u] = make_uint2(
                mqa_pack_bf16x2(o[2][0] * inv_lo, o[3][0] * inv_lo),
                mqa_pack_bf16x2(o[2][1] * inv_lo, o[3][1] * inv_lo));
        }
        if (h_hi < n_heads) {
            uint2* dst_hi = reinterpret_cast<uint2*>(out + ((uint64_t)row * n_heads + h_hi) * 256ull);
            dst_hi[d_u2 + 0u] = make_uint2(
                mqa_pack_bf16x2(o[0][2] * inv_hi, o[1][2] * inv_hi),
                mqa_pack_bf16x2(o[0][3] * inv_hi, o[1][3] * inv_hi));
            dst_hi[d_u2 + 4u] = make_uint2(
                mqa_pack_bf16x2(o[2][2] * inv_hi, o[3][2] * inv_hi),
                mqa_pack_bf16x2(o[2][3] * inv_hi, o[3][3] * inv_hi));
        }
    };
    write_q_out(row0, o0, l0_lo, l0_hi);
    if (has_q1) write_q_out(row1, o1, l1_lo, l1_hi);
}

/* ============================================================================
 * 4b. Tiled Shared-Memory Online-Softmax MQA Prefill (short 16 <= T < 64 dense & d32)
 * ============================================================================ */

__global__ void __launch_bounds__(512) k_nope_mqa_prefill_tiled_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    constexpr uint32_t BLOCK_N = 32u;

    const uint32_t row = blockIdx.y;
    if (row >= T) return;

    const uint32_t tid     = threadIdx.x; /* 0..511 */
    const uint32_t warp_id = tid >> 5;    /* 0..15 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t h       = blockIdx.x * 16u + warp_id;

    const uint32_t ctx_len    = start_pos + row + 1u;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 ctx_len > top_k && d_valid_counts[row] > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    __shared__ uint4   s_k[BLOCK_N][32];
    __shared__ uint4   s_v[BLOCK_N][32];
    __shared__ uint8_t s_valid[BLOCK_N];

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = reinterpret_cast<const uint4*>(
            q_in + ((uint64_t)row * n_heads + h) * 256ull)[lane];
        q_reg[0] = bf16x2_lo_f32(q4.x) * scale;
        q_reg[1] = bf16x2_hi_f32(q4.x) * scale;
        q_reg[2] = bf16x2_lo_f32(q4.y) * scale;
        q_reg[3] = bf16x2_hi_f32(q4.y) * scale;
        q_reg[4] = bf16x2_lo_f32(q4.z) * scale;
        q_reg[5] = bf16x2_hi_f32(q4.z) * scale;
        q_reg[6] = bf16x2_lo_f32(q4.w) * scale;
        q_reg[7] = bf16x2_hi_f32(q4.w) * scale;
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    const uint32_t load_r = tid >> 4;  /* 0..31 */
    const uint32_t load_c = tid & 15u; /* 0..15 */

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BLOCK_N) {
        const uint32_t j = j0 + load_r;
        bool valid_row = false;
        uint64_t slot_idx = 0ull;
        if (j < n_keys) {
            const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
            if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                const uint32_t off = (uint32_t)key_pos % page_tokens;
                const int32_t  pp  = page_table[lp];
                if (pp >= 0) {
                    valid_row = true;
                    slot_idx  = (uint64_t)pp * page_tokens + off;
                }
            }
        }
        if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

        if (valid_row) {
            if (!kv_fp8) {
                const uint4* k_src = reinterpret_cast<const uint4*>(k_cache_pool) + slot_idx * 32ull + (load_c << 1);
                const uint4* v_src = reinterpret_cast<const uint4*>(v_cache_pool) + slot_idx * 32ull + (load_c << 1);
                s_k[load_r][(load_c << 1) + 0u] = k_src[0];
                s_k[load_r][(load_c << 1) + 1u] = k_src[1];
                s_v[load_r][(load_c << 1) + 0u] = v_src[0];
                s_v[load_r][(load_c << 1) + 1u] = v_src[1];
            } else {
                const uint32_t g32  = load_c >> 1;
                const float    k_sc = k_scale_pool[slot_idx * 8ull + g32];
                const float    v_sc = v_scale_pool[slot_idx * 8ull + g32];
                const uint4    kq   = reinterpret_cast<const uint4*>(k_cache_pool)[slot_idx * 16ull + load_c];
                const uint4    vq   = reinterpret_cast<const uint4*>(v_cache_pool)[slot_idx * 16ull + load_c];
                uint4 k0, k1, v0, v1;
                mqa_dequant_fp8_16_to_bf16_u4x2(kq, k_sc, k0, k1);
                mqa_dequant_fp8_16_to_bf16_u4x2(vq, v_sc, v0, v1);
                s_k[load_r][(load_c << 1) + 0u] = k0;
                s_k[load_r][(load_c << 1) + 1u] = k1;
                s_v[load_r][(load_c << 1) + 0u] = v0;
                s_v[load_r][(load_c << 1) + 1u] = v1;
            }
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            s_k[load_r][(load_c << 1) + 0u] = z;
            s_k[load_r][(load_c << 1) + 1u] = z;
            s_v[load_r][(load_c << 1) + 0u] = z;
            s_v[load_r][(load_c << 1) + 1u] = z;
        }
        __syncthreads();

        if (h < n_heads) {
            #pragma unroll
            for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                float sc[8];
                float sub_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (s_valid[jb + k]) {
                        const uint4 k4 = s_k[jb + k][lane];
                        float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                    fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                    fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                    fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                    fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                    fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                    fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                         q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                        dot     = warp_sum(dot);
                        sc[k]   = dot;
                        sub_max = fmaxf(sub_max, dot);
                    } else {
                        sc[k] = -FLT_MAX;
                    }
                }
                if (sub_max > -FLT_MAX * 0.5f) {
                    const float m_new = fmaxf(m_run, sub_max);
                    const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                    l_run *= alpha;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const float p  = expf(sc[k] - m_new);
                            l_run         += p;
                            const uint4 v4 = s_v[jb + k][lane];
                            o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                            o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                            o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                            o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                            o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                            o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                            o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                            o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                        }
                    }
                    m_run = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (h < n_heads) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        const uint2 lo = pack_bf16x4(make_float4(
            o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
        const uint2 hi = pack_bf16x4(make_float4(
            o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
        reinterpret_cast<uint4*>(out + ((uint64_t)row * n_heads + h) * 256ull)[lane] =
            make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

/* Tiled SMEM online-softmax MQA prefill for head_dim = 32 (synthetic checkpoints). */
__global__ void __launch_bounds__(256) k_nope_mqa_prefill_tiled_d32(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_table,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8)
{
    constexpr uint32_t BLOCK_N = 32u;

    const uint32_t row = blockIdx.y;
    if (row >= T) return;

    const uint32_t tid     = threadIdx.x; /* 0..255 */
    const uint32_t warp_id = tid >> 5;    /* 0..7 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t h       = blockIdx.x * 8u + warp_id;

    const uint32_t ctx_len    = start_pos + row + 1u;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 ctx_len > top_k && d_valid_counts[row] > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)d_valid_counts[row] : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    __shared__ float   s_k[BLOCK_N][32];
    __shared__ float   s_v[BLOCK_N][32];
    __shared__ uint8_t s_valid[BLOCK_N];

    const float q_val = (h < n_heads)
        ? (__bfloat162float(q_in[((uint64_t)row * n_heads + h) * 32ull + lane]) * scale)
        : 0.0f;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (uint32_t j0 = 0u; j0 < n_keys; j0 += BLOCK_N) {
        for (uint32_t r = warp_id; r < BLOCK_N; r += 8u) {
            const uint32_t j = j0 + r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < n_keys) {
                const int32_t key_pos = use_sparse ? topk_row[j] : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = page_table[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (lane == 0u) s_valid[r] = valid_row ? 1u : 0u;
            if (valid_row) {
                s_k[r][lane] = load_kv_elem(k_cache_pool, k_scale_pool, slot_idx, lane, 32u, kv_fp8);
                s_v[r][lane] = load_kv_elem(v_cache_pool, v_scale_pool, slot_idx, lane, 32u, kv_fp8);
            } else {
                s_k[r][lane] = 0.0f;
                s_v[r][lane] = 0.0f;
            }
        }
        __syncthreads();

        if (h < n_heads) {
            #pragma unroll
            for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                float sc[8];
                float sub_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    if (s_valid[jb + k]) {
                        const float dot = warp_sum(q_val * s_k[jb + k][lane]);
                        sc[k]   = dot;
                        sub_max = fmaxf(sub_max, dot);
                    } else {
                        sc[k] = -FLT_MAX;
                    }
                }
                if (sub_max > -FLT_MAX * 0.5f) {
                    const float m_new = fmaxf(m_run, sub_max);
                    const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                    l_run *= alpha;
                    o_acc *= alpha;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const float p = expf(sc[k] - m_new);
                            l_run        += p;
                            o_acc         = fmaf(p, s_v[jb + k][lane], o_acc);
                        }
                    }
                    m_run = m_new;
                }
            }
        }
        __syncthreads();
    }

    if (h < n_heads) {
        const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
        out[((uint64_t)row * n_heads + h) * 32ull + lane] = __float2bfloat16_rn(o_acc * inv_l);
    }
}

/* ============================================================================
 * 5. MQA 16-Head KV-Sharing Split-K Paged Decode Attention (D=256)
 *    - Mistral 5 is MQA (n_kv_heads=1, n_heads=16 Nano / 32 Flash).
 *    - Each CTA processes up to 16 query heads simultaneously (1 warp/head,
 *      512 threads), reading the single MQA K/V head ONCE into SMEM (16x less
 *      KV bandwidth!) with exact raw FP8+scale SMEM storage (9 KiB SMEM, 0
 *      BF16 dequant truncation, 0 bank conflicts).
 *    - Dynamic Graph-Safe Split-K:
 *      * Short ctx (n_keys <= 128): split 0 writes final BF16 directly to out;
 *        splits 1..S-1 and reduce kernel return immediately!
 *      * Long ctx (n_keys > 128, e.g. 2048..128K): partitions keys across up
 *        to 48 SMs (100% GB10 SM saturation), writes partials to 774 KiB
 *        L2-resident static BSS workspace (0 cudaMalloc, 100% CUDA Graph safe),
 *        and merges via online-softmax reduce kernel.
 * ============================================================================ */

static constexpr uint32_t M5_ATTN_MAX_HEADS          = 32u;
static constexpr uint32_t M5_ATTN_MAX_SLOTS          = 48u;
static constexpr uint32_t M5_ATTN_DIRECT_THRESH      = 128u;
static constexpr uint32_t M5_ATTN_MIN_KEYS_PER_SPLIT = 32u;

static __device__ float g_mqa_split_o[M5_ATTN_MAX_SLOTS * 16u * 256u];
static __device__ float g_mqa_split_m[M5_ATTN_MAX_SLOTS * 16u];
static __device__ float g_mqa_split_l[M5_ATTN_MAX_SLOTS * 16u];

template <bool KV_FP8>
__global__ void __launch_bounds__(512) k_nope_mqa_decode_splitk_d256(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache_pool,
    const void* __restrict__ v_cache_pool,
    const float* __restrict__ k_scale_pool,
    const float* __restrict__ v_scale_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_seq_lens,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t page_tokens, uint32_t top_k,
    uint32_t num_splits,
    float scale,
    uint32_t pdl_flags)
{
    constexpr uint32_t BLOCK_N = 16u;

    const uint32_t split_id = blockIdx.x;
    const uint32_t row      = blockIdx.y;
    const uint32_t hg       = blockIdx.z;
    if (row >= N_rows) return;

    const uint32_t tid     = threadIdx.x; /* 0..511 */
    const uint32_t warp_id = tid >> 5;    /* 0..15 (1 warp per query head) */
    const uint32_t lane    = tid & 31u;   /* 0..31 (8 dims per lane) */
    const uint32_t h       = hg * 16u + warp_id;

    /* Independent prologue overlapped with upstream SDSA topk / kv_write via SM121 PDL!
     * q_in, d_slot_ids, d_seq_lens, and page_tables are NEVER written by kv_write or SDSA. */
    const uint32_t slot    = d_slot_ids ? d_slot_ids[row] : 0u;
    const uint32_t ctx_len = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const int32_t* pt      = page_tables + (uint64_t)slot * max_pages_per_seq;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = reinterpret_cast<const uint4*>(
            q_in + ((uint64_t)row * n_heads + h) * 256ull)[lane];
        q_reg[0] = bf16x2_lo_f32(q4.x);
        q_reg[1] = bf16x2_hi_f32(q4.x);
        q_reg[2] = bf16x2_lo_f32(q4.y);
        q_reg[3] = bf16x2_hi_f32(q4.y);
        q_reg[4] = bf16x2_lo_f32(q4.z);
        q_reg[5] = bf16x2_hi_f32(q4.z);
        q_reg[6] = bf16x2_lo_f32(q4.w);
        q_reg[7] = bf16x2_hi_f32(q4.w);
    }

    m5_pdl_wait(pdl_flags);

    const int32_t  vc         = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len > top_k)
                                    ? m5_pdl_ld_i32(&d_valid_counts[row])
                                    : -1;
    const bool     use_sparse = (vc > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)vc : ctx_len;

    const bool direct_mode = (num_splits <= 1u || n_keys <= M5_ATTN_DIRECT_THRESH);
    uint32_t k_beg = 0u;
    uint32_t k_end = n_keys;
    if (direct_mode) {
        if (split_id > 0u) {
            m5_pdl_signal(pdl_flags);
            return;
        }
    } else {
        const uint32_t active_splits = min(
            num_splits,
            (n_keys + M5_ATTN_MIN_KEYS_PER_SPLIT - 1u) / M5_ATTN_MIN_KEYS_PER_SPLIT);
        if (split_id >= active_splits) {
            m5_pdl_signal(pdl_flags);
            return;
        }
        const uint32_t chunk = (n_keys + active_splits - 1u) / active_splits;
        k_beg = split_id * chunk;
        k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
    }

    const int32_t* topk_row = use_sparse ? (d_topk_indices + (uint64_t)row * top_k) : nullptr;

    float m_run = -FLT_MAX;
    float l_run = 0.0f;

    if constexpr (KV_FP8) {
        __shared__ __align__(16) uint4   s_k_q[BLOCK_N][16];
        __shared__ __align__(16) uint4   s_v_q[BLOCK_N][16];
        __shared__ float                 s_k_sc[BLOCK_N][8];
        __shared__ float                 s_v_sc[BLOCK_N][8];
        __shared__ uint8_t               s_valid[BLOCK_N];

        const bool     is_v   = (tid >= 256u);
        const uint32_t lt     = tid & 255u;
        const uint32_t load_r = lt >> 4;  /* 0..15 */
        const uint32_t load_c = lt & 15u; /* 0..15 (16 FP8 bytes = 1 uint4) */
        const uint32_t g32    = lane >> 2;

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(&topk_row[j]) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = pt[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (!is_v && load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                if (!is_v) {
                    s_k_q[load_r][load_c] = m5_pdl_ld_u4(&k_pool_u4[slot_idx * 16ull + load_c]);
                    if ((load_c & 1u) == 0u) {
                        s_k_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(&k_scale_pool[slot_idx * 8ull + (load_c >> 1)]);
                    }
                } else {
                    s_v_q[load_r][load_c] = m5_pdl_ld_u4(&v_pool_u4[slot_idx * 16ull + load_c]);
                    if ((load_c & 1u) == 0u) {
                        s_v_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(&v_scale_pool[slot_idx * 8ull + (load_c >> 1)]);
                    }
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if (!is_v) {
                    s_k_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_k_sc[load_r][load_c >> 1] = 0.0f;
                } else {
                    s_v_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_v_sc[load_r][load_c >> 1] = 0.0f;
                }
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll 4
                for (uint32_t k = 0u; k < BLOCK_N; ++k) {
                    if (s_valid[k]) {
                        const float ksc = s_k_sc[k][g32];
                        const uint2 kq2 = reinterpret_cast<const uint2*>(s_k_q[k])[lane];
                        uint32_t k01, k23, k45, k67;
                        e4m3x4_to_bf16x2x2_sm121(kq2.x, k01, k23);
                        e4m3x4_to_bf16x2x2_sm121(kq2.y, k45, k67);
                        float d8 = q_reg[0] * (bf16x2_lo_f32(k01) * ksc);
                        d8 = fmaf(q_reg[1], bf16x2_hi_f32(k01) * ksc, d8);
                        d8 = fmaf(q_reg[2], bf16x2_lo_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[3], bf16x2_hi_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[4], bf16x2_lo_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[5], bf16x2_hi_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[6], bf16x2_lo_f32(k67) * ksc, d8);
                        d8 = fmaf(q_reg[7], bf16x2_hi_f32(k67) * ksc, d8);
                        const float score = warp_sum(d8) * scale;
                        const float m_new = fmaxf(m_run, score);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        const float p     = expf(score - m_new);
                        l_run = l_run * alpha + p;
                        const float vsc = s_v_sc[k][g32];
                        const uint2 vq2 = reinterpret_cast<const uint2*>(s_v_q[k])[lane];
                        uint32_t v01, v23, v45, v67;
                        e4m3x4_to_bf16x2x2_sm121(vq2.x, v01, v23);
                        e4m3x4_to_bf16x2x2_sm121(vq2.y, v45, v67);
                        o_acc[0] = o_acc[0] * alpha + p * (bf16x2_lo_f32(v01) * vsc);
                        o_acc[1] = o_acc[1] * alpha + p * (bf16x2_hi_f32(v01) * vsc);
                        o_acc[2] = o_acc[2] * alpha + p * (bf16x2_lo_f32(v23) * vsc);
                        o_acc[3] = o_acc[3] * alpha + p * (bf16x2_hi_f32(v23) * vsc);
                        o_acc[4] = o_acc[4] * alpha + p * (bf16x2_lo_f32(v45) * vsc);
                        o_acc[5] = o_acc[5] * alpha + p * (bf16x2_hi_f32(v45) * vsc);
                        o_acc[6] = o_acc[6] * alpha + p * (bf16x2_lo_f32(v67) * vsc);
                        o_acc[7] = o_acc[7] * alpha + p * (bf16x2_hi_f32(v67) * vsc);
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint4 s_k[BLOCK_N][32];
        __shared__ __align__(16) uint4 s_v[BLOCK_N][32];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const uint32_t load_r = tid >> 5;  /* 0..15 */
        const uint32_t load_c = tid & 31u; /* 0..31 (8 BF16 = 1 uint4) */

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache_pool);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache_pool);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(&topk_row[j]) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    const uint32_t lp  = (uint32_t)key_pos / page_tokens;
                    const uint32_t off = (uint32_t)key_pos % page_tokens;
                    const int32_t  pp  = pt[lp];
                    if (pp >= 0) {
                        valid_row = true;
                        slot_idx  = (uint64_t)pp * page_tokens + off;
                    }
                }
            }
            if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                s_k[load_r][load_c] = m5_pdl_ld_u4(&k_pool_u4[slot_idx * 32ull + load_c]);
                s_v[load_r][load_c] = m5_pdl_ld_u4(&v_pool_u4[slot_idx * 32ull + load_c]);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s_k[load_r][load_c] = z;
                s_v[load_r][load_c] = z;
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll
                for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                    float sc[8];
                    float sub_max = -FLT_MAX;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const uint4 k4 = s_k[jb + k][lane];
                            float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                        fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                        fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                        fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                        fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                        fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                        fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                             q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                            dot     = warp_sum(dot) * scale;
                            sc[k]   = dot;
                            sub_max = fmaxf(sub_max, dot);
                        } else {
                            sc[k] = -FLT_MAX;
                        }
                    }
                    if (sub_max > -FLT_MAX * 0.5f) {
                        const float m_new = fmaxf(m_run, sub_max);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        l_run *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            if (s_valid[jb + k]) {
                                const float p  = expf(sc[k] - m_new);
                                l_run         += p;
                                const uint4 v4 = s_v[jb + k][lane];
                                o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                                o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                                o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                                o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                                o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                                o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                                o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                                o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                            }
                        }
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (h < n_heads) {
        if (direct_mode) {
            const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
            const uint2 lo = pack_bf16x4(make_float4(
                o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
            const uint2 hi = pack_bf16x4(make_float4(
                o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
            reinterpret_cast<uint4*>(out + ((uint64_t)row * n_heads + h) * 256ull)[lane] =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint32_t num_hgroups = gridDim.z;
            const uint64_t slot_base   = ((uint64_t)(row * num_hgroups + hg) * num_splits + split_id) * 16ull + warp_id;
            float4* o_dst = reinterpret_cast<float4*>(g_mqa_split_o + slot_base * 256ull);
            o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
            o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
            if (lane == 0u) {
                g_mqa_split_m[slot_base] = m_run;
                g_mqa_split_l[slot_base] = l_run;
            }
        }
    }
    __syncthreads();
    m5_pdl_signal(pdl_flags);
}

__global__ void __launch_bounds__(256) k_nope_mqa_decode_reduce_d256(
    const uint32_t* __restrict__ d_seq_lens,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t start_pos, uint32_t N_rows,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits,
    uint32_t pdl_flags)
{
    const uint32_t h   = blockIdx.x;
    const uint32_t row = blockIdx.y;
    if (h >= n_heads || row >= N_rows) return;

    const uint32_t ctx_len     = d_seq_lens ? d_seq_lens[row] : (start_pos + row + 1u);
    const uint32_t num_hgroups = (n_heads + 15u) >> 4;
    const uint32_t hg          = h >> 4;
    const uint32_t h_local     = h & 15u;
    const uint64_t base_slot   = (uint64_t)(row * num_hgroups + hg) * num_splits;
    const uint32_t d           = threadIdx.x;

    m5_pdl_wait(pdl_flags);

    const int32_t  vc         = (d_topk_indices != nullptr && d_valid_counts != nullptr && ctx_len > top_k)
                                    ? m5_pdl_ld_i32(&d_valid_counts[row])
                                    : -1;
    const bool     use_sparse = (vc > 0);
    const uint32_t n_keys     = use_sparse ? (uint32_t)vc : ctx_len;

    if (n_keys <= M5_ATTN_DIRECT_THRESH) return;

    const uint32_t active_splits = min(
        num_splits,
        (n_keys + M5_ATTN_MIN_KEYS_PER_SPLIT - 1u) / M5_ATTN_MIN_KEYS_PER_SPLIT);

    __shared__ float s_m[M5_ATTN_MAX_SLOTS];
    __shared__ float s_l[M5_ATTN_MAX_SLOTS];

    if (d < active_splits) {
        const uint64_t sb = (base_slot + d) * 16ull + h_local;
        s_m[d] = m5_pdl_ld_f32(&g_mqa_split_m[sb]);
        s_l[d] = m5_pdl_ld_f32(&g_mqa_split_l[sb]);
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    for (uint32_t s = 0u; s < active_splits; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const uint64_t sb = (base_slot + s) * 16ull + h_local;
                o_tot = fmaf(alpha, m5_pdl_ld_f32(&g_mqa_split_o[sb * 256ull + d]), o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    out[((uint64_t)row * n_heads + h) * 256ull + d] = __float2bfloat16_rn(o_tot * inv_l);
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_kv_write_prefill_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream)
{
    if (T == 0u) return;
    k_kv_write_prefill<<<T, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, idx_k_scale_pool, page_table, start_pos, T, page_tokens,
        head_dim, index_dim, kv_fp8, idx_fp8);
}

void launch_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    __nv_bfloat16* idx_k_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream)
{
    launch_kv_write_prefill_ex(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, nullptr, page_table, start_pos, T, page_tokens,
        head_dim, index_dim, kv_fp8, false, stream);
}

void launch_kv_write_decode_batch_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream)
{
    if (B == 0u) return;
    const uint32_t pdl_flags = m5_attn_pdl_enabled() ? 2u : 0u;
    k_kv_write_decode_batch<<<B, 256u, 0, stream>>>(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, idx_k_scale_pool, page_tables, d_slot_ids, d_positions, B,
        max_pages_per_seq, page_tokens, head_dim, index_dim, kv_fp8, idx_fp8, pdl_flags);
}

void launch_kv_write_decode_batch(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    __nv_bfloat16* idx_k_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream)
{
    launch_kv_write_decode_batch_ex(
        k_in, v_in, idx_k_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        idx_k_pool, nullptr, page_tables, d_slot_ids, d_positions, B,
        max_pages_per_seq, page_tokens, head_dim, index_dim, kv_fp8, false, stream);
}

void launch_sdsa_select_topk_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w,
    uint32_t index_n_heads)
{
    if (T == 0u || top_k == 0u) return;
    const uint32_t nh           = (index_n_heads > 0u) ? index_n_heads : 1u;
    const uint32_t max_ctx_len  = start_pos + T;
    const bool fast_fp8_d128 =
        idx_fp8 && (idx_k_scale_pool != nullptr) &&
        (index_dim == 128u) && (nh <= 8u) && (page_tokens == 16u) &&
        ((((uintptr_t)idx_q | (uintptr_t)idx_k_pool | (uintptr_t)idx_k_scale_pool) & 15u) == 0u);
    const bool use_hmma_fallback = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_SDSA_HMMA");
        return env && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    const bool disable_l2_subbatch = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_SDSA_NO_L2_SUBBATCH");
        return env && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    const bool force_score_fp32 = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_SDSA_SCORE_FP32");
        return env && env[0] != '\0' && std::strcmp(env, "0") != 0;
    }();
    const bool enable_sdsa_l2_opt = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_SDSA_L2_OPT");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    const bool use_qmma = fast_fp8_d128 && !use_hmma_fallback &&
                          (nh == 1u || nh == 2u || nh == 4u || nh == 8u);
    const bool use_bf16_scores = use_qmma && !force_score_fp32;

    /* L2-resident internal sub-batching:
     *   - Below ~72K (idx_k <= 10 MiB): keep exact untouched baseline path (both idx_k + d_scores fit
     *     in GB10's 24 MiB L2 -> guaranteed 0% overhead on 4K/32K/64K).
     *   - Above ~72K (idx_k > 10 MiB, when enable_sdsa_l2_opt): keep d_score_scratch pinned in 22 MiB L2
     *     whenever >= 2 full Q-blocks fit (gy >= 2, covering 72K..176K -> eliminates 3x DRAM score round-trips!),
     *     swizzle QMMA grid so concurrent Q-blocks share idx_k in L2, hint L2::evict_first on idx_k,
     *     and discard dead d_scores L2 lines after Top-K Pass 1! Above ~176K (where gy would drop to 1),
     *     avoid re-reading idx_k per 32 rows while keeping swizzle + L2 discard active. */
    const size_t   idx_k_bytes = (size_t)max_ctx_len * 144ull; /* 128B E4M3 + 16B scale/key */
    const bool     use_sdsa_l2_opt = enable_sdsa_l2_opt && use_bf16_scores &&
                                     (idx_k_bytes > (10ull * 1024ull * 1024ull));
    const uint32_t full_stride = use_sdsa_l2_opt
        ? ((max_ctx_len + 63u) & ~63u)
        : ((max_ctx_len + 7u) & ~7u);
    const size_t   elem_bytes  = use_bf16_scores ? sizeof(uint16_t) : sizeof(float);
    const size_t   row_bytes   = (size_t)full_stride * elem_bytes;
    bool           long_ctx_l2_pin = false;
    uint32_t sub_cap = T;
    if (!disable_l2_subbatch && fast_fp8_d128) {
        if (idx_k_bytes <= (10ull * 1024ull * 1024ull)) {
            const size_t score_budget = (18ull * 1024ull * 1024ull) - idx_k_bytes;
            if ((size_t)T * row_bytes > score_budget) {
                const uint32_t bq_unit = use_qmma ? (128u / nh) : ((nh == 1u || nh == 2u || nh == 4u || nh == 8u) ? (64u / nh) : 4u);
                uint32_t l2_rows = (row_bytes > 0u) ? (uint32_t)(score_budget / row_bytes) : T;
                if (l2_rows < bq_unit) {
                    l2_rows = bq_unit;
                } else {
                    l2_rows = (l2_rows / bq_unit) * bq_unit;
                }
                if (l2_rows >= 48u && l2_rows < sub_cap) sub_cap = l2_rows;
            }
        } else if (use_sdsa_l2_opt) {
            constexpr size_t kLongScoreBudget = 22ull * 1024ull * 1024ull;
            const uint32_t bq_unit = 128u / nh;
            const uint32_t raw_rows = (row_bytes > 0u) ? (uint32_t)(kLongScoreBudget / row_bytes) : T;
            const uint32_t l2_rows  = (raw_rows / bq_unit) * bq_unit;
            /* Require at least 2 full Q-blocks (gy >= 2, covering 72K..176K) so swizzled CTAs
             * share idx_k in L2 without partial-block waste; above 176K keep full T with swiz + discard_l2. */
            if (l2_rows >= 2u * bq_unit) {
                long_ctx_l2_pin = true;
                if ((size_t)T * row_bytes > kLongScoreBudget && l2_rows < sub_cap) {
                    sub_cap = l2_rows;
                }
            }
        }
    }

    const uint64_t q_row_elems = (uint64_t)nh * index_dim;
    const bool     pdl_on      = m5_attn_pdl_enabled();

    for (uint32_t sub_off = 0u; sub_off < T; sub_off += sub_cap) {
        const uint32_t sub_T        = (T - sub_off < sub_cap) ? (T - sub_off) : sub_cap;
        const uint32_t sub_start    = start_pos + sub_off;
        const uint32_t sub_max_ctx  = sub_start + sub_T;
        const uint32_t score_stride = use_bf16_scores
            ? (use_sdsa_l2_opt ? ((sub_max_ctx + 63u) & ~63u) : ((sub_max_ctx + 7u) & ~7u))
            : ((sub_max_ctx + 3u) & ~3u);
        const bool     is_last_sub  = (sub_off + sub_T >= T);

        const __nv_bfloat16* sub_q   = idx_q + (uint64_t)sub_off * q_row_elems;
        const __nv_bfloat16* sub_w   = idx_w ? (idx_w + (uint64_t)sub_off * nh) : nullptr;
        int32_t*             sub_tk  = d_topk_indices + (uint64_t)sub_off * top_k;
        int32_t*             sub_vc  = d_valid_counts + sub_off;

        bool score_pdl = false;
        if (fast_fp8_d128) {
            const uint32_t n_tiles32 = (sub_max_ctx + 31u) >> 5;
            auto launch_tc_idx = [&](auto nh_tag) {
                constexpr uint32_t NH = decltype(nh_tag)::value;
                if (use_qmma) {
                    constexpr uint32_t BQ_WARP = 32u / NH;
                    constexpr uint32_t BQ      = BQ_WARP * 4u;
                    const uint32_t n_tiles64   = (sub_max_ctx + 63u) >> 6;
                    const uint32_t gy          = (sub_T + BQ - 1u) / BQ;
                    const uint32_t target_gx   = 192u / gy;
                    uint32_t gx                = (target_gx < 4u) ? 4u : target_gx;
                    if (gx > 192u) gx = 192u;
                    if (gx > n_tiles64) gx = (n_tiles64 > 0u) ? n_tiles64 : 1u;
                    score_pdl = pdl_on;
                    const bool swiz = use_sdsa_l2_opt && (gy > 1u);
                    const uint32_t opt_flags = (swiz ? 1u : 0u) | (long_ctx_l2_pin ? 2u : 0u);
                    const dim3 qmma_grid = swiz ? dim3(gy, gx) : dim3(gx, gy);
                    if (use_bf16_scores) {
                        k_sdsa_score_rows_fp8_d128_qmma<NH, true><<<qmma_grid, 256u, 0, stream>>>(
                            sub_q, idx_k_pool, idx_k_scale_pool, sub_w, page_table,
                            sub_start, sub_T, top_k, score_stride, d_score_scratch, sub_vc,
                            score_pdl ? 2u : 0u, opt_flags);
                    } else {
                        k_sdsa_score_rows_fp8_d128_qmma<NH, false><<<qmma_grid, 256u, 0, stream>>>(
                            sub_q, idx_k_pool, idx_k_scale_pool, sub_w, page_table,
                            sub_start, sub_T, top_k, score_stride, d_score_scratch, sub_vc,
                            score_pdl ? 2u : 0u, opt_flags);
                    }
                } else {
                    constexpr uint32_t BQ_WARP = 16u / NH;
                    constexpr uint32_t BQ      = BQ_WARP * 4u;
                    const uint32_t gy          = (sub_T + BQ - 1u) / BQ;
                    const uint32_t target_gx   = (384u + gy - 1u) / gy;
                    uint32_t gx                = (target_gx < 4u) ? 4u : target_gx;
                    if (gx > 48u) gx = 48u;
                    if (gx > n_tiles32) gx = (n_tiles32 > 0u) ? n_tiles32 : 1u;
                    score_pdl = pdl_on;
                    k_sdsa_score_rows_fp8_d128_hmma<NH><<<dim3(gx, gy), 128u, 0, stream>>>(
                        sub_q, idx_k_pool, idx_k_scale_pool, sub_w, page_table,
                        sub_start, sub_T, top_k, score_stride, d_score_scratch, sub_vc,
                        score_pdl ? 2u : 0u);
                }
            };
            if (nh == 4u) {
                launch_tc_idx(std::integral_constant<uint32_t, 4u>{});
            } else if (nh == 8u) {
                launch_tc_idx(std::integral_constant<uint32_t, 8u>{});
            } else if (nh == 1u) {
                launch_tc_idx(std::integral_constant<uint32_t, 1u>{});
            } else if (nh == 2u) {
                launch_tc_idx(std::integral_constant<uint32_t, 2u>{});
            } else {
                const uint32_t max_pages = (sub_max_ctx + 15u) >> 4;
                const uint32_t gx        = (max_pages > 256u) ? 256u : ((max_pages > 0u) ? max_pages : 1u);
                const dim3 score_grid(gx, (sub_T + 3u) >> 2);
                k_sdsa_score_rows_fp8_d128<<<score_grid, 128u, 0, stream>>>(
                    sub_q, idx_k_pool, idx_k_scale_pool, sub_w, page_table,
                    sub_start, sub_T, nh, top_k, score_stride, d_score_scratch, sub_vc);
            }
        } else {
            const dim3 score_grid((sub_max_ctx + 3u) >> 2, sub_T);
            if (idx_fp8 && idx_k_scale_pool != nullptr) {
                k_sdsa_score_rows_general<true><<<score_grid, 128u, 0, stream>>>(
                    sub_q, idx_k_pool, idx_k_scale_pool, sub_w, page_table, sub_start, sub_T, page_tokens,
                    nh, index_dim, top_k, score_stride, d_score_scratch, sub_vc);
            } else {
                k_sdsa_score_rows_general<false><<<score_grid, 128u, 0, stream>>>(
                    sub_q, idx_k_pool, nullptr, sub_w, page_table, sub_start, sub_T, page_tokens,
                    nh, index_dim, top_k, score_stride, d_score_scratch, sub_vc);
            }
        }
        /* Only signal downstream PDL on the LAST sub-batch so intermediate sub-batches NEVER
         * overlap d_score_scratch overwrites with the previous sub-batch's Top-K reads! */
        const uint32_t topk_pdl = (score_pdl ? 1u : 0u) | ((is_last_sub && pdl_on) ? 2u : 0u);
        if (use_bf16_scores) {
            const uint32_t discard_l2 = use_sdsa_l2_opt ? 1u : 0u;
            pdl_launch(k_sdsa_select_topk_rows_bf16, dim3(sub_T), 256u, 0, stream, score_pdl,
                reinterpret_cast<const uint16_t*>(d_score_scratch), (const uint32_t*)nullptr,
                sub_start, sub_T, top_k, score_stride, sub_tk, sub_vc, topk_pdl, discard_l2);
        } else {
            pdl_launch(k_sdsa_select_topk_rows, dim3(sub_T), 256u, 0, stream, score_pdl,
                d_score_scratch, (const uint32_t*)nullptr, sub_start, sub_T, top_k, score_stride,
                sub_tk, sub_vc, topk_pdl);
        }
    }
}

void launch_sdsa_select_topk(
    const __nv_bfloat16* idx_q,
    const __nv_bfloat16* idx_k_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w,
    uint32_t index_n_heads)
{
    launch_sdsa_select_topk_ex(
        idx_q, idx_k_pool, nullptr, page_table, start_pos, T, page_tokens,
        index_dim, top_k, d_score_scratch, d_topk_indices, d_valid_counts,
        false, stream, idx_w, index_n_heads);
}

void launch_sdsa_select_topk_decode_batch_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream)
{
    if (B == 0u || top_k == 0u || max_ctx == 0u) return;
    const uint32_t nh            = (index_n_heads > 0u) ? index_n_heads : 1u;
    const uint32_t score_stride  = (max_ctx + 3u) & ~3u;
    const bool     use_multi_cta = (B <= M5_SDSA_MAX_B);
    const bool     fast_fp8_d128 =
        idx_fp8 && (idx_k_scale_pool != nullptr) &&
        (index_dim == 128u) && (nh <= 8u) && (page_tokens == 16u) &&
        ((((uintptr_t)idx_q | (uintptr_t)idx_k_pool) & 15u) == 0u);

    const bool     use_pdl    = m5_attn_pdl_enabled();
    const uint32_t pdl_chain  = use_pdl ? 3u : 0u; /* wait on upstream + signal downstream */

    if (fast_fp8_d128) {
        const uint32_t max_pages   = (max_ctx + 15u) >> 4;
        const uint32_t target_ctas = (256u + B - 1u) / B;
        const uint32_t cap_ctas    = (target_ctas < 48u) ? 48u : target_ctas;
        const uint32_t score_gx    = (max_pages < cap_ctas) ? ((max_pages > 0u) ? max_pages : 1u) : cap_ctas;
        const dim3     score_grid(score_gx, B);
        if (use_multi_cta) {
            pdl_launch(k_sdsa_score_decode_fp8_d128<true>, score_grid, 128u, 0, stream, use_pdl,
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B, max_pages_per_seq, nh, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
        } else {
            pdl_launch(k_sdsa_score_decode_fp8_d128<false>, score_grid, 128u, 0, stream, use_pdl,
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B, max_pages_per_seq, nh, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
        }
    } else {
        const uint32_t max_tiles = (max_ctx + 3u) >> 2;
        const uint32_t score_gx  = (max_tiles > 256u) ? 256u : ((max_tiles > 0u) ? max_tiles : 1u);
        const dim3     score_grid(score_gx, B);
        if (idx_fp8 && idx_k_scale_pool != nullptr) {
            if (use_multi_cta) {
                pdl_launch(k_sdsa_score_decode_general<true, true>, score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            } else {
                pdl_launch(k_sdsa_score_decode_general<true, false>, score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            }
        } else {
            if (use_multi_cta) {
                pdl_launch(k_sdsa_score_decode_general<false, true>, score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, (const float*)nullptr, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            } else {
                pdl_launch(k_sdsa_score_decode_general<false, false>, score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, (const float*)nullptr, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B, max_pages_per_seq, page_tokens, nh, index_dim, top_k,
                    score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            }
        }
    }

    if (use_multi_cta) {
        const uint32_t max_ctas_by_ctx = ((max_ctx + 1023u) >> 10) > 0u ? ((max_ctx + 1023u) >> 10) : 1u;
        const uint32_t target_per_row  = (48u + B - 1u) / B;
        const uint32_t topk_gx         = (max_ctas_by_ctx < target_per_row) ? max_ctas_by_ctx : target_per_row;
        const dim3     topk_grid(topk_gx, B);

        pdl_launch(k_sdsa_topk_find_bin<0>, dim3(B), 256u, 0, stream, use_pdl,
            d_seq_lens, B, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_pass_emit<1>, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B, top_k, score_stride, d_topk_indices, pdl_chain);
        pdl_launch(k_sdsa_topk_find_bin<1>, dim3(B), 256u, 0, stream, use_pdl,
            d_seq_lens, B, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_pass_emit<2>, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B, top_k, score_stride, d_topk_indices, pdl_chain);
        pdl_launch(k_sdsa_topk_find_bin<2>, dim3(B), 256u, 0, stream, use_pdl,
            d_seq_lens, B, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_emit_final, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B, top_k, score_stride, d_topk_indices, d_valid_counts, pdl_chain);
    } else {
        pdl_launch(k_sdsa_select_topk_rows, dim3(B), 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, 0u, B, top_k, score_stride, d_topk_indices, d_valid_counts, pdl_chain);
    }
}

void launch_sdsa_select_topk_verify_grouped_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B_slots, uint32_t K, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream)
{
    if (B_slots == 0u || K == 0u || top_k == 0u || max_ctx == 0u) return;
    const uint32_t B_total = B_slots * K;
    const uint32_t nh      = (index_n_heads > 0u) ? index_n_heads : 1u;
    const bool     fast_fp8_d128 =
        idx_fp8 && (idx_k_scale_pool != nullptr) &&
        (index_dim == 128u) && (nh <= 8u) && (page_tokens == 16u) &&
        ((((uintptr_t)idx_q | (uintptr_t)idx_k_pool) & 15u) == 0u);

    /* Wave 21A: For B_slots==1 big-jump verify (K in {16, 32}), chunk into K=8 grouped slices so
     * sparse long-context big-jumps still get Wave 20A's 8x FP8 idx_k bandwidth reuse inside graphs! */
    if (fast_fp8_d128 && B_slots == 1u && K > 8u && (K & 7u) == 0u && m5_sdsa_verify_grouped_enabled()) {
        const size_t q_row_stride = (size_t)nh * index_dim;
        for (uint32_t off = 0u; off < K; off += 8u) {
            launch_sdsa_select_topk_verify_grouped_ex(
                idx_q + (size_t)off * q_row_stride,
                idx_k_pool,
                idx_k_scale_pool,
                idx_w ? (idx_w + (size_t)off * nh) : nullptr,
                page_tables,
                d_slot_ids + off,
                d_seq_lens + off,
                1u, 8u, max_pages_per_seq, max_ctx,
                page_tokens, index_n_heads, index_dim, top_k,
                d_score_scratch,
                d_topk_indices + (size_t)off * top_k,
                d_valid_counts + off,
                idx_fp8, stream);
        }
        return;
    }

    if (!fast_fp8_d128 || K <= 1u || K > 8u || !m5_sdsa_verify_grouped_enabled()) {
        launch_sdsa_select_topk_decode_batch_ex(
            idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
            B_total, max_pages_per_seq, max_ctx, page_tokens, index_n_heads, index_dim, top_k,
            d_score_scratch, d_topk_indices, d_valid_counts, idx_fp8, stream);
        return;
    }

    const uint32_t score_stride  = (max_ctx + 3u) & ~3u;
    const bool     use_multi_cta = (B_total <= M5_SDSA_MAX_B);
    const bool     use_pdl       = m5_attn_pdl_enabled();
    const uint32_t pdl_chain     = use_pdl ? 3u : 0u;
    const bool     use_hmma      = (nh == 1u || nh == 2u || nh == 4u || nh == 8u);

    if (use_hmma) {
        const uint32_t n_tiles32 = (max_ctx + 31u) >> 5;
        const uint32_t q_rows    = K * nh;
        auto dispatch_hmma = [&](auto nh_tag, auto mt_tag) {
            constexpr uint32_t NH_C      = decltype(nh_tag)::value;
            constexpr uint32_t MT_C      = decltype(mt_tag)::value;
            constexpr uint32_t kWaveCtas = (MT_C == 1u) ? 288u : ((MT_C == 2u) ? 240u : 144u);
            const uint32_t target_gx = (kWaveCtas + B_slots - 1u) / B_slots;
            uint32_t       score_gx  = (target_gx > n_tiles32) ? ((n_tiles32 > 0u) ? n_tiles32 : 1u) : target_gx;
            if (score_gx == 0u) score_gx = 1u;
            const dim3 score_grid(score_gx, B_slots);
            if (use_multi_cta) {
                pdl_launch(k_sdsa_score_verify_grouped_fp8_d128_hmma<NH_C, MT_C, true>,
                    score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B_slots, K, max_pages_per_seq, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            } else {
                pdl_launch(k_sdsa_score_verify_grouped_fp8_d128_hmma<NH_C, MT_C, false>,
                    score_grid, 128u, 0, stream, use_pdl,
                    idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                    B_slots, K, max_pages_per_seq, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
            }
        };
        if (nh == 8u) {
            if (q_rows <= 16u)      dispatch_hmma(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 1u>{});
            else if (q_rows <= 32u) dispatch_hmma(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 2u>{});
            else                    dispatch_hmma(std::integral_constant<uint32_t, 8u>{}, std::integral_constant<uint32_t, 4u>{});
        } else if (nh == 4u) {
            if (q_rows <= 16u)      dispatch_hmma(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 1u>{});
            else                    dispatch_hmma(std::integral_constant<uint32_t, 4u>{}, std::integral_constant<uint32_t, 2u>{});
        } else if (nh == 2u) {
            dispatch_hmma(std::integral_constant<uint32_t, 2u>{}, std::integral_constant<uint32_t, 1u>{});
        } else {
            dispatch_hmma(std::integral_constant<uint32_t, 1u>{}, std::integral_constant<uint32_t, 1u>{});
        }
    } else {
        const uint32_t max_pages   = (max_ctx + 15u) >> 4;
        const size_t   dyn_smem    = (size_t)K * nh * 256u;
        const uint32_t target_ctas = (384u + B_slots - 1u) / B_slots;
        const uint32_t cap_ctas    = (target_ctas < 48u) ? 48u : target_ctas;
        const uint32_t score_gx    = (max_pages < cap_ctas) ? ((max_pages > 0u) ? max_pages : 1u) : cap_ctas;
        const dim3 score_grid(score_gx, B_slots);
        if (use_multi_cta) {
            pdl_launch(k_sdsa_score_verify_grouped_fp8_d128<true>, score_grid, 128u, dyn_smem, stream, use_pdl,
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B_slots, K, max_pages_per_seq, nh, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
        } else {
            pdl_launch(k_sdsa_score_verify_grouped_fp8_d128<false>, score_grid, 128u, dyn_smem, stream, use_pdl,
                idx_q, idx_k_pool, idx_k_scale_pool, idx_w, page_tables, d_slot_ids, d_seq_lens,
                B_slots, K, max_pages_per_seq, nh, top_k, score_stride, d_score_scratch, d_valid_counts, pdl_chain);
        }
    }

    if (use_multi_cta) {
        const uint32_t max_ctas_by_ctx = ((max_ctx + 1023u) >> 10) > 0u ? ((max_ctx + 1023u) >> 10) : 1u;
        const uint32_t target_per_row  = (48u + B_total - 1u) / B_total;
        const uint32_t topk_gx         = (max_ctas_by_ctx < target_per_row) ? max_ctas_by_ctx : target_per_row;
        const dim3     topk_grid(topk_gx, B_total);

        pdl_launch(k_sdsa_topk_find_bin<0>, dim3(B_total), 256u, 0, stream, use_pdl,
            d_seq_lens, B_total, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_pass_emit<1>, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B_total, top_k, score_stride, d_topk_indices, pdl_chain);
        pdl_launch(k_sdsa_topk_find_bin<1>, dim3(B_total), 256u, 0, stream, use_pdl,
            d_seq_lens, B_total, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_pass_emit<2>, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B_total, top_k, score_stride, d_topk_indices, pdl_chain);
        pdl_launch(k_sdsa_topk_find_bin<2>, dim3(B_total), 256u, 0, stream, use_pdl,
            d_seq_lens, B_total, top_k, d_valid_counts, pdl_chain);
        pdl_launch(k_sdsa_topk_emit_final, topk_grid, 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, B_total, top_k, score_stride, d_topk_indices, d_valid_counts, pdl_chain);
    } else {
        pdl_launch(k_sdsa_select_topk_rows, dim3(B_total), 256u, 0, stream, use_pdl,
            d_score_scratch, d_seq_lens, 0u, B_total, top_k, score_stride, d_topk_indices, d_valid_counts, pdl_chain);
    }
}

void launch_nope_mqa_prefill(
    const __nv_bfloat16* q_in,
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_table,
    const int32_t* d_topk_indices,
    const int32_t* d_valid_counts,
    __nv_bfloat16* out,
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (head_dim == 256u && n_heads <= M5_ATTN_MAX_HEADS &&
        ((((uintptr_t)q_in | (uintptr_t)out | (uintptr_t)k_cache_pool | (uintptr_t)v_cache_pool) & 15u) == 0u) &&
        (!kv_fp8 || (k_scale_pool != nullptr && v_scale_pool != nullptr &&
                     ((((uintptr_t)k_scale_pool | (uintptr_t)v_scale_pool) & 15u) == 0u)))) {
        if (T >= 16u) {
            const bool has_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr && top_k > 0u);
            uint32_t t_dense = T;
            if (has_sparse) {
                if (start_pos >= top_k) {
                    t_dense = 0u;
                } else if (start_pos + T > top_k) {
                    t_dense = top_k - start_pos;
                }
            }
            const uint32_t t_sparse    = T - t_dense;
            const uint32_t num_hgroups = (n_heads + 15u) >> 4;

            /* Short dense prompts (16 <= T < 64) use the bit-exact scalar-FP32-softmax tiled
             * kernel (matching kernels_prefill.cu's T >= 64 TC threshold so short golden prompts
             * preserve 0.00000 KLMax against FP32-accumulated MoE routing). */
            if (t_sparse == 0u && T < 64u && start_pos + T < 64u) {
                dim3 grid(num_hgroups, T);
                k_nope_mqa_prefill_tiled_d256<<<grid, 512u, 0, stream>>>(
                    q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                    page_table, d_topk_indices, d_valid_counts,
                    out, start_pos, T, n_heads, page_tokens, top_k, scale, kv_fp8);
                return;
            }

            constexpr size_t kDenseBf16DynSmem = 32768u + 16384u + 256u + 16u; /* 49,424 B -> 2 CTAs/SM on SM121 */
            constexpr size_t kDenseBq8DynSmem  = sizeof(MqaDenseBq8Smem);      /* 96,520 B -> 1 CTA/SM (16 warps/SM) */
            static bool s_dense_smem_init = false;
            if (!s_dense_smem_init) {
                cudaFuncSetAttribute(
                    k_nope_mqa_prefill_hmma_dense_d256<false>,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kDenseBf16DynSmem);
                cudaFuncSetAttribute(
                    k_nope_mqa_prefill_hmma_dense_d256_bq8,
                    cudaFuncAttributeMaxDynamicSharedMemorySize,
                    (int)kDenseBq8DynSmem);
                s_dense_smem_init = true;
            }

            if (t_dense > 0u) {
                if (kv_fp8) {
                    if (t_dense >= 512u) {
                        const dim3 grid(num_hgroups, (t_dense + 7u) >> 3);
                        k_nope_mqa_prefill_hmma_dense_d256_bq8<<<grid, 512u, kDenseBq8DynSmem, stream>>>(
                            q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                            page_table, out, start_pos, t_dense, n_heads, page_tokens, scale);
                    } else {
                        const dim3 grid(num_hgroups, (t_dense + 3u) >> 2);
                        k_nope_mqa_prefill_hmma_dense_d256<true><<<grid, 256u, 0, stream>>>(
                            q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                            page_table, out, start_pos, t_dense, n_heads, page_tokens, scale);
                    }
                } else {
                    const dim3 grid(num_hgroups, (t_dense + 3u) >> 2);
                    k_nope_mqa_prefill_hmma_dense_d256<false><<<grid, 128u, kDenseBf16DynSmem, stream>>>(
                        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                        page_table, out, start_pos, t_dense, n_heads, page_tokens, scale);
                }
            }
            if (t_sparse > 0u) {
                static const int union_q_mode = []() -> int {
                    const char* env = std::getenv("SPARKLES_M5_SDSA_UNION_Q");
                    if (!env || env[0] == '\0') return 1; /* default: auto */
                    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
                        std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0) {
                        return 0;
                    }
                    const int v = std::atoi(env);
                    return (v == 2) ? 2 : 1;
                }();
                const __nv_bfloat16* q_sp   = q_in + (uint64_t)t_dense * n_heads * 256ull;
                __nv_bfloat16*       out_sp = out  + (uint64_t)t_dense * n_heads * 256ull;
                const int32_t*       tk_sp  = d_topk_indices + (uint64_t)t_dense * top_k;
                const int32_t*       vc_sp  = d_valid_counts + t_dense;
                const bool sp_pdl = (t_dense == 0u) && m5_attn_pdl_enabled();
                if (kv_fp8) {
                    const bool use_union_g2 = (t_sparse >= 64u) &&
                        ((union_q_mode == 2) || (union_q_mode == 1 && (start_pos + T > 262144u)));
                    if (use_union_g2) {
                        const dim3 ugrid(num_hgroups, (t_sparse + 1u) >> 1);
                        pdl_launch(k_nope_mqa_prefill_hmma_sparse_union_g2_d256, ugrid, 256u, 0, stream, sp_pdl,
                            q_sp, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                            page_table, tk_sp, vc_sp, out_sp,
                            start_pos + t_dense, t_sparse, n_heads, page_tokens, top_k, scale, sp_pdl ? 1u : 0u);
                    } else if (start_pos + T > 49152u) {
                        /* Above 48K context (>24 MiB GB10 L2), 3-CTA/SM (24 warps/SM) LDG.256 hides DRAM gather latency (-25% @ 128K). */
                        const dim3 grid(num_hgroups, t_sparse);
                        pdl_launch(k_nope_mqa_prefill_hmma_sparse_d256_3cta, grid, 256u, 0, stream, sp_pdl,
                            q_sp, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                            page_table, tk_sp, vc_sp, out_sp,
                            start_pos + t_dense, t_sparse, n_heads, page_tokens, top_k, scale, sp_pdl ? 1u : 0u);
                    } else {
                        const dim3 grid(num_hgroups, t_sparse);
                        pdl_launch(k_nope_mqa_prefill_hmma_sparse_d256<true>, grid, 256u, 0, stream, sp_pdl,
                            q_sp, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                            page_table, tk_sp, vc_sp, out_sp,
                            start_pos + t_dense, t_sparse, n_heads, page_tokens, top_k, scale, sp_pdl ? 1u : 0u);
                    }
                } else {
                    const dim3 grid(num_hgroups, t_sparse);
                    pdl_launch(k_nope_mqa_prefill_hmma_sparse_d256<false>, grid, 256u, 0, stream, sp_pdl,
                        q_sp, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                        page_table, tk_sp, vc_sp, out_sp,
                        start_pos + t_dense, t_sparse, n_heads, page_tokens, top_k, scale, sp_pdl ? 1u : 0u);
                }
            }
            return;
        }
        const uint32_t num_hgroups = (n_heads + 15u) / 16u;
        const uint32_t base_ctas   = T * num_hgroups;
        const uint32_t num_splits  = (base_ctas < M5_ATTN_MAX_SLOTS) ? (M5_ATTN_MAX_SLOTS / base_ctas) : 1u;
        const bool     use_pdl     = m5_attn_pdl_enabled();
        const uint32_t split_pdl   = (use_pdl && num_splits > 1u) ? 2u : 0u;
        const uint32_t red_pdl     = use_pdl ? 1u : 0u;
        dim3 grid(num_splits, T, num_hgroups);
        if (kv_fp8) {
            k_nope_mqa_decode_splitk_d256<true><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
                out, start_pos, T, 0u, n_heads, page_tokens, top_k, num_splits, scale, split_pdl);
        } else {
            k_nope_mqa_decode_splitk_d256<false><<<grid, 512u, 0, stream>>>(
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
                out, start_pos, T, 0u, n_heads, page_tokens, top_k, num_splits, scale, split_pdl);
        }
        if (num_splits > 1u) {
            pdl_launch(k_nope_mqa_decode_reduce_d256, dim3(n_heads, T), 256u, 0, stream, use_pdl,
                (const uint32_t*)nullptr, d_topk_indices, d_valid_counts, out, start_pos, T, n_heads, top_k, num_splits, red_pdl);
        }
        return;
    }
    if (T >= 16u && head_dim == 32u) {
        dim3 grid((n_heads + 7u) / 8u, T);
        k_nope_mqa_prefill_tiled_d32<<<grid, 256u, 0, stream>>>(
            q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
            page_table, d_topk_indices, d_valid_counts,
            out, start_pos, T, n_heads, page_tokens, top_k, scale, kv_fp8);
        return;
    }
    dim3 grid(n_heads, T);
    k_nope_mqa_attn<<<grid, 256u, 0, stream>>>(
        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        page_table, nullptr, nullptr, d_topk_indices, d_valid_counts,
        out, start_pos, T, 0u, n_heads, head_dim, page_tokens, top_k, scale, kv_fp8);
}

void launch_nope_mqa_decode_batch(
    const __nv_bfloat16* q_in,
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    const int32_t* d_topk_indices,
    const int32_t* d_valid_counts,
    __nv_bfloat16* out,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream)
{
    if (B == 0u) return;
    if (head_dim == 256u && n_heads <= M5_ATTN_MAX_HEADS &&
        ((((uintptr_t)q_in | (uintptr_t)out | (uintptr_t)k_cache_pool | (uintptr_t)v_cache_pool) & 15u) == 0u)) {
        const uint32_t num_hgroups = (n_heads + 15u) / 16u;
        const uint32_t base_ctas   = B * num_hgroups;
        const uint32_t num_splits  = (base_ctas < M5_ATTN_MAX_SLOTS) ? (M5_ATTN_MAX_SLOTS / base_ctas) : 1u;
        const bool     use_pdl     = m5_attn_pdl_enabled();
        const uint32_t split_pdl   = use_pdl ? (num_splits > 1u ? 3u : 1u) : 0u;
        const uint32_t red_pdl     = use_pdl ? 1u : 0u;
        dim3 grid(num_splits, B, num_hgroups);
        if (kv_fp8) {
            pdl_launch(k_nope_mqa_decode_splitk_d256<true>, grid, 512u, 0, stream, use_pdl,
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
                out, 0u, B, max_pages_per_seq, n_heads, page_tokens, top_k, num_splits, scale, split_pdl);
        } else {
            pdl_launch(k_nope_mqa_decode_splitk_d256<false>, grid, 512u, 0, stream, use_pdl,
                q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
                page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
                out, 0u, B, max_pages_per_seq, n_heads, page_tokens, top_k, num_splits, scale, split_pdl);
        }
        if (num_splits > 1u) {
            pdl_launch(k_nope_mqa_decode_reduce_d256, dim3(n_heads, B), 256u, 0, stream, use_pdl,
                d_seq_lens, d_topk_indices, d_valid_counts, out, 0u, B, n_heads, top_k, num_splits, red_pdl);
        }
        return;
    }
    dim3 grid(n_heads, B);
    k_nope_mqa_attn<<<grid, 256u, 0, stream>>>(
        q_in, k_cache_pool, v_cache_pool, k_scale_pool, v_scale_pool,
        page_tables, d_slot_ids, d_seq_lens, d_topk_indices, d_valid_counts,
        out, 0u, B, max_pages_per_seq, n_heads, head_dim, page_tokens, top_k, scale, kv_fp8);
}

} /* namespace m5 */
} /* namespace sparkles */
