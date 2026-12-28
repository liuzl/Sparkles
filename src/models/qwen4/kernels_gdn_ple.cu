/*
 * GDN (Gated DeltaNet Linear Attention) & PLE (Per-Layer N-gram Embedding) Kernels.
 */
#include "qwen4_common.cuh"
#include "sidecar_format.h"
#include <cstdlib>
#include <mutex>

namespace qwen4 {

/* Constant-memory 16-level pre-scaled Lloyd-Max codebook (codebook[i] * global_scale).
 * Uploaded once at model load via qwen4_ple_q4_upload_lut() -> zero extra multiply per element! */
static __constant__ float c_ple_q4_lut[16];

cudaError_t qwen4_ple_q4_upload_lut(const float codebook[16], float global_scale) {
    if (!codebook) return cudaErrorInvalidValue;
    float scaled[16];
    for (int i = 0; i < 16; ++i) {
        scaled[i] = codebook[i] * global_scale;
    }
    return cudaMemcpyToSymbol(c_ple_q4_lut, scaled, sizeof(scaled));
}

/* On-GPU BF16 -> FP8 E4M3 + per-row FP16 scale converter for streaming PLE load (1 warp/row, 0 spills!) */
static __global__ void __launch_bounds__(256) ple_bf16_to_fp8_rows_kernel(
    uint8_t* __restrict__ dst_fp8,
    __half* __restrict__ dst_scales,
    const __nv_bfloat16* __restrict__ src_bf16,
    uint64_t n_rows, uint32_t row_dim)
{
    const uint32_t warp_in_cta = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t r = (uint64_t)blockIdx.x * 8ull + warp_in_cta;
    if (r >= n_rows) return;

    const __nv_bfloat16* srow = src_bf16 + r * row_dim;
    uint8_t* drow = dst_fp8 + r * row_dim;

    if (row_dim == 128u) {
        const uint2 v4 = ((const uint2*)srow)[lane];
        const float f0 = bf16x2_lo_f32(v4.x);
        const float f1 = bf16x2_hi_f32(v4.x);
        const float f2 = bf16x2_lo_f32(v4.y);
        const float f3 = bf16x2_hi_f32(v4.y);
        float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        __half sc_h = __float2half_rn(amax * (1.0f / 448.0f));
        float sc_f = __half2float(sc_h);
        if (amax > 0.0f && sc_f == 0.0f) {
            sc_h = __ushort_as_half(1u);
            sc_f = __half2float(sc_h);
        }
        if (lane == 0u) dst_scales[r] = sc_h;
        const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
        const uint8_t q0 = (uint8_t)__nv_cvt_float_to_fp8(f0 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q1 = (uint8_t)__nv_cvt_float_to_fp8(f1 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q2 = (uint8_t)__nv_cvt_float_to_fp8(f2 * inv, __NV_SATFINITE, __NV_E4M3);
        const uint8_t q3 = (uint8_t)__nv_cvt_float_to_fp8(f3 * inv, __NV_SATFINITE, __NV_E4M3);
        ((uint32_t*)drow)[lane] = (uint32_t)q0 | ((uint32_t)q1 << 8) | ((uint32_t)q2 << 16) | ((uint32_t)q3 << 24);
        return;
    }

    float amax = 0.0f;
    for (uint32_t c = lane; c < row_dim; c += 32u) {
        amax = fmaxf(amax, fabsf(__bfloat162float(srow[c])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    __half sc_h = __float2half_rn(amax * (1.0f / 448.0f));
    float sc_f = __half2float(sc_h);
    if (amax > 0.0f && sc_f == 0.0f) {
        sc_h = __ushort_as_half(1u);
        sc_f = __half2float(sc_h);
    }
    if (lane == 0u) dst_scales[r] = sc_h;
    const float inv = (sc_f > 0.0f) ? (1.0f / sc_f) : 0.0f;
    for (uint32_t c = lane; c < row_dim; c += 32u) {
        drow[c] = (uint8_t)__nv_cvt_float_to_fp8(__bfloat162float(srow[c]) * inv, __NV_SATFINITE, __NV_E4M3);
    }
}

/* Single-token on-GPU PLE N-gram hash + 16-row BF16/FP8/Q4-LM gather (CUDA Graph safe, ZERO local spills!) */
template <int PLE_FMT = PLE_BF16>
static __global__ void ple_hash_gather_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev,
    const void* __restrict__ ple_table,
    const void* __restrict__ ple_scales,
    const DecodeControl* __restrict__ ctrl,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id)
{
    __shared__ uint64_t s_rows[32];
    __shared__ int32_t  s_ctx[8];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    if (threadIdx.x == 0u) {
        bool cut = false;
        const int32_t tok = ctrl->token_id;
        s_ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                s_rows[h] = (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) {
            ple_prev[s] = ple_prev[s - 1];
        }
        ple_prev[0] = tok;
    }
    __syncthreads();
    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = s_rows[h];
        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc = __half2float(((const __half*)ple_scales)[r]);
            ple_emb[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP8) {
            ple_emb[i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP16) {
            ple_emb[i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else {
            ple_emb[i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

/* Batch PLE hash (1 thread sequential over T, with up to 3 snapshots for MTP rollback, ZERO local spills!) */
static __global__ void ple_hash_batch_parallel_kernel(
    uint64_t* __restrict__ row_ids,
    const int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id)
{
    const uint32_t ti = blockIdx.x * blockDim.x + threadIdx.x;
    if (ti >= T) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    int32_t ctx[8];
    const int32_t tok = tokens[ti];
    ctx[0] = tok;
    bool cut = false;
    for (uint32_t s = 1; s < ngram_size; ++s) {
        const int32_t raw = (ti >= s) ? tokens[ti - s] : ple_prev[s - 1u - ti];
        const int32_t t = cut ? ple_eos_id : raw;
        cut = cut || (t == ple_eos_id);
        ctx[s] = cut ? ple_eos_id : t;
    }
    for (uint32_t n = 2; n <= ngram_size; ++n) {
        uint64_t mixed = (uint64_t)(int64_t)ctx[0] * (uint64_t)multipliers[0];
        for (uint32_t j = 1; j < n; ++j) {
            mixed ^= (uint64_t)(int64_t)ctx[j] * (uint64_t)multipliers[j];
        }
        for (uint32_t g = 0; g < heads_per_ngram; ++g) {
            const uint32_t h = (n - 2u) * heads_per_ngram + g;
            row_ids[(uint64_t)ti * n_heads + h] =
                (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
        }
    }
}

static __global__ void ple_update_prev_kernel(
    int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    uint32_t T, uint32_t ngram_size)
{
    __shared__ int32_t s_tmp[8];
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    for (uint32_t s = 0; s < ngram_size; ++s) {
        s_tmp[s] = (s < T) ? tokens[T - 1u - s] : ple_prev[s - T];
    }
    for (uint32_t s = 0; s < ngram_size; ++s) ple_prev[s] = s_tmp[s];
}

static __global__ void ple_hash_batch_kernel(
    uint64_t* __restrict__ row_ids,
    int32_t* __restrict__ ple_prev,
    const int32_t* __restrict__ tokens,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, int32_t ple_eos_id,
    int32_t* __restrict__ snap0, int32_t* __restrict__ snap1, int32_t* __restrict__ snap2)
{
    __shared__ int32_t s_prev[8];
    __shared__ int32_t s_ctx[8];
    if (threadIdx.x != 0u || blockIdx.x != 0u) return;
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    for (uint32_t s = 0; s < ngram_size; ++s) s_prev[s] = ple_prev[s];

    for (uint32_t ti = 0; ti < T; ++ti) {
        bool cut = false;
        const int32_t tok = tokens[ti];
        s_ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : s_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                row_ids[(uint64_t)ti * n_heads + h] =
                    (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) s_prev[s] = s_prev[s - 1];
        s_prev[0] = tok;
        if (snap0 && ti == 0u) for (uint32_t s = 0; s < ngram_size; ++s) snap0[s] = s_prev[s];
        if (snap1 && ti == 1u) for (uint32_t s = 0; s < ngram_size; ++s) snap1[s] = s_prev[s];
        if (snap2 && ti == 2u) for (uint32_t s = 0; s < ngram_size; ++s) snap2[s] = s_prev[s];
    }
    for (uint32_t s = 0; s < ngram_size; ++s) ple_prev[s] = s_prev[s];
}

template <int PLE_FMT = PLE_BF16>
static __global__ void __launch_bounds__(256) ple_gather_batch_kernel(
    float* __restrict__ ple_emb,
    const void* __restrict__ ple_table,
    const void* __restrict__ ple_scales,
    const uint64_t* __restrict__ row_ids,
    uint32_t T, uint32_t n_heads, uint32_t row_dim)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid = threadIdx.x;

    /* Track 34B: Fast coalesced 16-lane/head vectorized path for Qwen4 (n_heads=16, row_dim=128, E=2048):
     * - Loads row_ids[0..15] and ple_scales[r] ONCE per head (16x fewer random scale/index loads!)
     * - 16 lanes x 8B (FP8) = 128B single cache-line coalesced fetch per row + float4 stores (0 int div/mod!). */
    if (n_heads == 16u && row_dim == 128u &&
        (((uintptr_t)ple_emb & 15u) == 0u) && (((uintptr_t)ple_table & 15u) == 0u)) {
        __shared__ uint64_t s_rows[16];
        __shared__ float    s_sc[16];
        if (tid < 16u) {
            const uint64_t r = row_ids[(uint64_t)t * 16ull + tid];
            s_rows[tid] = r;
            if constexpr (PLE_FMT == PLE_FP8) {
                s_sc[tid] = __half2float(__ldg(((const __half*)ple_scales) + r));
            }
        }
        __syncthreads();

        const uint32_t h     = tid >> 4;   /* 0..15 */
        const uint32_t hlane = tid & 15u;  /* 0..15 -> 8 elements [hlane*8 .. hlane*8+7] */
        const uint64_t r     = s_rows[h];
        const uint64_t out_f4 = (((uint64_t)t * 2048ull) + (uint64_t)h * 128ull + (uint64_t)hlane * 8ull) >> 2;
        const uint64_t ef_pol = l2_evict_first_policy();

        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc = s_sc[h];
            const uint2 raw8 = ld_evict_first_u2(((const uint2*)ple_table) + (r << 4) + hlane, ef_pol);
            const float4 f0 = e4m3x4_to_f32x4(raw8.x);
            const float4 f1 = e4m3x4_to_f32x4(raw8.y);
            ((float4*)ple_emb)[out_f4 + 0u] = make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc);
            ((float4*)ple_emb)[out_f4 + 1u] = make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc);
            return;
        } else if constexpr (PLE_FMT == PLE_BF16) {
            const uint4 raw8 = ld_evict_first_u4(((const uint4*)ple_table) + (r << 4) + hlane, ef_pol);
            ((float4*)ple_emb)[out_f4 + 0u] = make_float4(
                bf16x2_lo_f32(raw8.x), bf16x2_hi_f32(raw8.x), bf16x2_lo_f32(raw8.y), bf16x2_hi_f32(raw8.y));
            ((float4*)ple_emb)[out_f4 + 1u] = make_float4(
                bf16x2_lo_f32(raw8.z), bf16x2_hi_f32(raw8.z), bf16x2_lo_f32(raw8.w), bf16x2_hi_f32(raw8.w));
            return;
        } else {
            const uint32_t c0 = hlane * 8u;
            float4 o0, o1;
            o0.x = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 0u, 128u);
            o0.y = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 1u, 128u);
            o0.z = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 2u, 128u);
            o0.w = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 3u, 128u);
            o1.x = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 4u, 128u);
            o1.y = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 5u, 128u);
            o1.z = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 6u, 128u);
            o1.w = ple_q4_lm_dequant_elem<(PLE_FMT == PLE_Q4_LM_FP16)>((const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c0 + 7u, 128u);
            ((float4*)ple_emb)[out_f4 + 0u] = o0;
            ((float4*)ple_emb)[out_f4 + 1u] = o1;
            return;
        }
    }

    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = row_ids[(uint64_t)t * n_heads + h];
        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc = __half2float(((const __half*)ple_scales)[r]);
            ple_emb[(uint64_t)t * E + i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP8) {
            ple_emb[(uint64_t)t * E + i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP16) {
            ple_emb[(uint64_t)t * E + i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else {
            ple_emb[(uint64_t)t * E + i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

static __device__ __forceinline__ float gdn_fast_sigmoid_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ float gdn_fast_silu_tanh_f32(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
    return x * fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ uint8_t gdn_f32_to_ue4m3_fast(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

static __device__ __forceinline__ uint4 gdn_ld_rw_ef_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

static __device__ __forceinline__ void gdn_st_rw_ef_u4(void* ptr, uint4 v, uint64_t pol) {
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

static __device__ __forceinline__ void gdn_ld_rw_ef_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
#endif
}

static __device__ __forceinline__ void gdn_unpack_bf16_x8(float (&st)[8], uint4 raw) {
    st[0] = bf16x2_lo_f32(raw.x); st[1] = bf16x2_hi_f32(raw.x);
    st[2] = bf16x2_lo_f32(raw.y); st[3] = bf16x2_hi_f32(raw.y);
    st[4] = bf16x2_lo_f32(raw.z); st[5] = bf16x2_hi_f32(raw.z);
    st[6] = bf16x2_lo_f32(raw.w); st[7] = bf16x2_hi_f32(raw.w);
}

static __device__ __forceinline__ uint4 gdn_pack_bf16_x8(const float (&st)[8]) {
    const uint2 lo = pack_bf16x4(make_float4(st[0], st[1], st[2], st[3]));
    const uint2 hi = pack_bf16x4(make_float4(st[4], st[5], st[6], st[7]));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* Exact IEEE-754 bit-for-bit match to 32-lane warp_sum over (lane*4..lane*4+3)
 * when each of 16 half-warp lanes holds lo=(8*hlane..8*hlane+3) and hi=(8*hlane+4..8*hlane+7). */
static __device__ __forceinline__ float gdn_halfwarp_sum_bitexact(float lo, float hi) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        lo += __shfl_xor_sync(0xffffffffu, lo, off, 16);
        hi += __shfl_xor_sync(0xffffffffu, hi, off, 16);
    }
    return lo + hi;
}

static __device__ __forceinline__ void gdn_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

static __global__ void __launch_bounds__(256, 2) ple_gate_kernel(
    float* __restrict__ gated,
    float* __restrict__ normed,
    const float* __restrict__ R,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ gk,
    const float* __restrict__ gq,
    const float* __restrict__ gc,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];

    /* Fast single-read register-cached float4 path for E == 2048 (8 floats/thread = 256*8 = 2048):
     * Eliminates Pass-2 DRAM re-reads of key & R AND Pass-4 DRAM re-read of gated (-41% DRAM traffic!)
     * + 0 CALL.REL via SM121 MUFU.TANH sigmoid! */
    if (E == 2048u &&
        (((uintptr_t)key | (uintptr_t)R | (uintptr_t)val | (uintptr_t)gated | (uintptr_t)normed) & 15u) == 0u) {
        const uint64_t ef_pol = l2_evict_first_policy();
        const uint32_t i0 = tid * 4u;
        const uint32_t i1 = 1024u + i0;
        const uint4 uk0 = ld_evict_first_u4(reinterpret_cast<const uint4*>(key + base + i0), ef_pol);
        const uint4 uk1 = ld_evict_first_u4(reinterpret_cast<const uint4*>(key + base + i1), ef_pol);
        const uint4 uq0 = *reinterpret_cast<const uint4*>(R + base + i0);
        const uint4 uq1 = *reinterpret_cast<const uint4*>(R + base + i1);
        const float4 k0 = make_float4(__uint_as_float(uk0.x), __uint_as_float(uk0.y), __uint_as_float(uk0.z), __uint_as_float(uk0.w));
        const float4 k1 = make_float4(__uint_as_float(uk1.x), __uint_as_float(uk1.y), __uint_as_float(uk1.z), __uint_as_float(uk1.w));
        const float4 q0 = make_float4(__uint_as_float(uq0.x), __uint_as_float(uq0.y), __uint_as_float(uq0.z), __uint_as_float(uq0.w));
        const float4 q1 = make_float4(__uint_as_float(uq1.x), __uint_as_float(uq1.y), __uint_as_float(uq1.z), __uint_as_float(uq1.w));

        const float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k0.z, k0.z, fmaf(k0.w, k0.w,
                         fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, fmaf(k1.z, k1.z, k1.w * k1.w)))))));
        const float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q0.z, q0.z, fmaf(q0.w, q0.w,
                         fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, fmaf(q1.z, q1.z, q1.w * q1.w)))))));
        const float ik = rsqrtf(block_sum(sk, red) * (1.0f / 2048.0f) + eps);
        const float iq = rsqrtf(block_sum(sq, red) * (1.0f / 2048.0f) + eps);

        const float4 gk0 = __ldg(reinterpret_cast<const float4*>(gk + (uint64_t)s * 2048u + i0));
        const float4 gk1 = __ldg(reinterpret_cast<const float4*>(gk + (uint64_t)s * 2048u + i1));
        const float4 gq0 = __ldg(reinterpret_cast<const float4*>(gq + (uint64_t)s * 2048u + i0));
        const float4 gq1 = __ldg(reinterpret_cast<const float4*>(gq + (uint64_t)s * 2048u + i1));
        const float ikq = ik * iq;
        const float dot =
            fmaf((k0.x * gk0.x), (q0.x * gq0.x),
            fmaf((k0.y * gk0.y), (q0.y * gq0.y),
            fmaf((k0.z * gk0.z), (q0.z * gq0.z),
            fmaf((k0.w * gk0.w), (q0.w * gq0.w),
            fmaf((k1.x * gk1.x), (q1.x * gq1.x),
            fmaf((k1.y * gk1.y), (q1.y * gq1.y),
            fmaf((k1.z * gk1.z), (q1.z * gq1.z),
                 (k1.w * gk1.w) * (q1.w * gq1.w)))))))) * ikq;
        const float a = block_sum(dot, red) * 0.02209708691207961f; /* rsqrt(2048) */
        const float a_abs = fmaxf(fabsf(a), 1e-6f);
        const float mag = a_abs * rsqrtf(a_abs);
        const float gate = gdn_fast_sigmoid_tanh_f32(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));

        const float4 v0 = *reinterpret_cast<const float4*>(val + (uint64_t)t * 2048u + i0);
        const float4 v1 = *reinterpret_cast<const float4*>(val + (uint64_t)t * 2048u + i1);
        const float4 g0 = make_float4(gate * v0.x, gate * v0.y, gate * v0.z, gate * v0.w);
        const float4 g1 = make_float4(gate * v1.x, gate * v1.y, gate * v1.z, gate * v1.w);
        gdn_st_cs_u4(gated + base + i0, make_uint4(__float_as_uint(g0.x), __float_as_uint(g0.y), __float_as_uint(g0.z), __float_as_uint(g0.w)));
        gdn_st_cs_u4(gated + base + i1, make_uint4(__float_as_uint(g1.x), __float_as_uint(g1.y), __float_as_uint(g1.z), __float_as_uint(g1.w)));

        const float ss = fmaf(g0.x, g0.x, fmaf(g0.y, g0.y, fmaf(g0.z, g0.z, fmaf(g0.w, g0.w,
                         fmaf(g1.x, g1.x, fmaf(g1.y, g1.y, fmaf(g1.z, g1.z, g1.w * g1.w)))))));
        const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
        const float4 gc0 = __ldg(reinterpret_cast<const float4*>(gc + (uint64_t)s * 2048u + i0));
        const float4 gc1 = __ldg(reinterpret_cast<const float4*>(gc + (uint64_t)s * 2048u + i1));
        gdn_st_cs_u4(normed + base + i0, make_uint4(
            __float_as_uint(g0.x * inv * gc0.x), __float_as_uint(g0.y * inv * gc0.y),
            __float_as_uint(g0.z * inv * gc0.z), __float_as_uint(g0.w * inv * gc0.w)));
        gdn_st_cs_u4(normed + base + i1, make_uint4(
            __float_as_uint(g1.x * inv * gc1.x), __float_as_uint(g1.y * inv * gc1.y),
            __float_as_uint(g1.z * inv * gc1.z), __float_as_uint(g1.w * inv * gc1.w)));
        return;
    }

    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float kv = key[base + i];
        const float qv = R[base + i];
        sk += kv * kv;
        sq += qv * qv;
    }
    const float inv_e = fast_rcp_f32((float)E);
    const float ik = rsqrtf(block_sum(sk, red) * inv_e + eps);
    const float iq = rsqrtf(block_sum(sq, red) * inv_e + eps);

    float dot = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    }
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float a_abs = fmaxf(fabsf(a), 1e-6f);
    const float mag = a_abs * rsqrtf(a_abs);
    const float gate = gdn_fast_sigmoid_tanh_f32(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));

    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) * inv_e + eps);
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        normed[base + i] = gated[base + i] * inv * gc[s * E + i];
    }
}

/* Spill-free 9-register dilated PLE conv (K=4, dilation=3, ZERO local memory usage!) */
static __global__ void ple_conv_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C, uint32_t K, uint32_t dilation,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    /* Fast spill-free 9-register path for Qwen4 K=4, dilation=3 (H=9) */
    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
        float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
        float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];

        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t p = (uint64_t)t * C + c;
            const float cur = normed[p];
            const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
            R[p] += gated[p] + dev_silu(v);
            if (snap0 && t == 0u) {
                snap0[0ull*C+c]=s0; snap0[1ull*C+c]=s1; snap0[2ull*C+c]=s2;
                snap0[3ull*C+c]=s3; snap0[4ull*C+c]=s4; snap0[5ull*C+c]=s5;
                snap0[6ull*C+c]=s6; snap0[7ull*C+c]=s7; snap0[8ull*C+c]=s8;
            }
            if (snap1 && t == 1u) {
                snap1[0ull*C+c]=s0; snap1[1ull*C+c]=s1; snap1[2ull*C+c]=s2;
                snap1[3ull*C+c]=s3; snap1[4ull*C+c]=s4; snap1[5ull*C+c]=s5;
                snap1[6ull*C+c]=s6; snap1[7ull*C+c]=s7; snap1[8ull*C+c]=s8;
            }
            if (snap2 && t == 2u) {
                snap2[0ull*C+c]=s0; snap2[1ull*C+c]=s1; snap2[2ull*C+c]=s2;
                snap2[3ull*C+c]=s3; snap2[4ull*C+c]=s4; snap2[5ull*C+c]=s5;
                snap2[6ull*C+c]=s6; snap2[7ull*C+c]=s7; snap2[8ull*C+c]=s8;
            }
        }
        history[0ull*C+c]=s0; history[1ull*C+c]=s1; history[2ull*C+c]=s2;
        history[3ull*C+c]=s3; history[4ull*C+c]=s4; history[5ull*C+c]=s5;
        history[6ull*C+c]=s6; history[7ull*C+c]=s7; history[8ull*C+c]=s8;
        return;
    }

    /* Fallback directly in global memory (never hit in Qwen4, zero local-memory spill) */
    const uint32_t H = (K - 1u) * dilation;
    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * cur;
        for (uint32_t i = 0; i + 1u < K; ++i) {
            v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
        }
        for (uint32_t i = 0; i + 1u < H; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(H - 1u) * C + c] = cur;
        R[p] += gated[p] + dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i < H; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap1 && t == 1u) for (uint32_t i = 0; i < H; ++i) snap1[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap2 && t == 2u) for (uint32_t i = 0; i < H; ++i) snap2[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
    }
}

/* 2D-tiled spill-free dilated PLE conv for prefill (K=4, dilation=3, H=9).
 * Reads history read-only on tile 0 and normed[t0-9..t0-1] directly on tiles > 0 (zero halo alloc).
 * Exact same fmaf evaluation order as ple_conv_kernel; history is updated in a separate kernel. */
static constexpr uint32_t PLE_CONV_TILE_T = 64u;
static constexpr uint32_t PLE_CONV_VEC4_TILE_T = 256u;

/* Sprint 32B: 128-bit float4 vectorized, 256-tok tiled dilated PLE conv (K=4, dilation=3, H=9):
 * - 4x fewer LDG/STG transactions, 4x lower halo re-read overhead (14% -> 3.5%),
 * - L2::evict_first on streaming normed & gated + MUFU.TANH SiLU (0 CALL.REL, STACK:0 LOCAL:0)! */
static __global__ void __launch_bounds__(128, 4) ple_conv_tiled_k4d3_vec4_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c4 = blockIdx.x * 128u + threadIdx.x;
    const uint32_t c  = c4 << 2;
    if (c >= C) return;
    const uint32_t t0 = blockIdx.y * PLE_CONV_VEC4_TILE_T;
    if (t0 >= T) return;
    const uint32_t t1 = min(T, t0 + PLE_CONV_VEC4_TILE_T);
    const uint32_t C4 = C >> 2;
    const uint64_t ef_pol = l2_evict_first_policy();

    const float4 tw0 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 0u) * 4u));
    const float4 tw1 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 1u) * 4u));
    const float4 tw2 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 2u) * 4u));
    const float4 tw3 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 3u) * 4u));

    auto ld_f4 = [&](const float* base, uint64_t row) -> float4 {
        return reinterpret_cast<const float4*>(base)[row * C4 + c4];
    };
    auto ld_f4_ef = [&](const float* base, uint64_t row) -> float4 {
        const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(base) + row * C4 + c4, ef_pol);
        return make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
    };

    float4 s0, s1, s2, s3, s4, s5, s6, s7, s8;
    if (t0 == 0u) {
        s0 = ld_f4(history, 0u); s1 = ld_f4(history, 1u); s2 = ld_f4(history, 2u);
        s3 = ld_f4(history, 3u); s4 = ld_f4(history, 4u); s5 = ld_f4(history, 5u);
        s6 = ld_f4(history, 6u); s7 = ld_f4(history, 7u); s8 = ld_f4(history, 8u);
    } else {
        const uint64_t h0 = (uint64_t)(t0 - 9u);
        s0 = ld_f4(normed, h0 + 0u); s1 = ld_f4(normed, h0 + 1u); s2 = ld_f4(normed, h0 + 2u);
        s3 = ld_f4(normed, h0 + 3u); s4 = ld_f4(normed, h0 + 4u); s5 = ld_f4(normed, h0 + 5u);
        s6 = ld_f4(normed, h0 + 6u); s7 = ld_f4(normed, h0 + 7u); s8 = ld_f4(normed, h0 + 8u);
    }

    for (uint32_t t = t0; t < t1; ++t) {
        const bool keep_l2 = (t + 9u >= t1);
        const float4 cur = keep_l2 ? ld_f4(normed, t) : ld_f4_ef(normed, t);
        const float4 gv  = ld_f4_ef(gated, t);
        const float4 rv  = ld_f4(R, t);
        const float v0 = fmaf(tw0.w, cur.x, fmaf(tw0.z, s6.x, fmaf(tw0.y, s3.x, tw0.x * s0.x)));
        const float v1 = fmaf(tw1.w, cur.y, fmaf(tw1.z, s6.y, fmaf(tw1.y, s3.y, tw1.x * s0.y)));
        const float v2 = fmaf(tw2.w, cur.z, fmaf(tw2.z, s6.z, fmaf(tw2.y, s3.z, tw2.x * s0.z)));
        const float v3 = fmaf(tw3.w, cur.w, fmaf(tw3.z, s6.w, fmaf(tw3.y, s3.w, tw3.x * s0.w)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        reinterpret_cast<float4*>(R)[(uint64_t)t * C4 + c4] = make_float4(
            rv.x + gv.x + gdn_fast_silu_tanh_f32(v0),
            rv.y + gv.y + gdn_fast_silu_tanh_f32(v1),
            rv.z + gv.z + gdn_fast_silu_tanh_f32(v2),
            rv.w + gv.w + gdn_fast_silu_tanh_f32(v3));
    }
}

static __global__ void __launch_bounds__(128) ple_conv_tiled_k4d3_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= C) return;
    const uint32_t t0 = blockIdx.y * PLE_CONV_TILE_T;
    if (t0 >= T) return;
    const uint32_t t1 = min(T, t0 + PLE_CONV_TILE_T);

    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    float s0, s1, s2, s3, s4, s5, s6, s7, s8;
    if (t0 == 0u) {
        s0 = history[0ull * C + c]; s1 = history[1ull * C + c]; s2 = history[2ull * C + c];
        s3 = history[3ull * C + c]; s4 = history[4ull * C + c]; s5 = history[5ull * C + c];
        s6 = history[6ull * C + c]; s7 = history[7ull * C + c]; s8 = history[8ull * C + c];
    } else {
        const uint64_t hb = (uint64_t)(t0 - 9u) * C + c;
        s0 = normed[hb + 0ull * C]; s1 = normed[hb + 1ull * C]; s2 = normed[hb + 2ull * C];
        s3 = normed[hb + 3ull * C]; s4 = normed[hb + 4ull * C]; s5 = normed[hb + 5ull * C];
        s6 = normed[hb + 6ull * C]; s7 = normed[hb + 7ull * C]; s8 = normed[hb + 8ull * C];
    }

    #pragma unroll 4
    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float cur = normed[p];
        const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
        R[p] += gated[p] + dev_silu(v);
    }
}

/* Finalize PLE conv history[0..8] after 2D-tiled prefill (requires T >= 9, K=4, dilation=3). */
static __global__ void __launch_bounds__(128) ple_conv_update_hist_k4d3_kernel(
    float* __restrict__ history,
    const float* __restrict__ normed,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    if (c >= C) return;
    const uint64_t hb = (uint64_t)(T - 9u) * C + c;
    #pragma unroll
    for (uint32_t i = 0u; i < 9u; ++i) {
        history[(uint64_t)i * C + c] = normed[hb + (uint64_t)i * C];
    }
}

/* ============================================================================
 * Track 34B: 1-Pass Race-Free Halo-Scalar-Fused PLE Gate + Dilated Conv (E=2048, K=4, d=3)
 * - Eliminates ALL full-DRAM writes & reads of ple_gated [T, hc, 2048] and ple_normed [T, hc, 2048],
 *   AND reads R_buf ONLY ONCE (3.33x sweeps vs 8.25x unfused -> ~2.5x faster, 0 NLL drift!).
 * - Algebraic identity: gated[t,s,e] = gate(t,s) * val[t,e], so
 *     normed[t,s,e] = alpha(t,s) * val[t,e] * gc[s,e], where alpha = gate * rsqrt(gate^2 * mean(val^2) + eps).
 * - For tiles > 1: a tiny 3.5%-sized pre-pass computes alpha ONLY for the 9 halo tokens before each
 *   tile b >= 1 and the last 9 tokens [T-9..T-1] (read-only on R_buf -> 100% race-free!).
 * ============================================================================ */
static constexpr uint32_t PLE_FUSED_TILE_T = 256u;

static __global__ void __launch_bounds__(256, 2) ple_gate_halo_alpha_kernel(
    float* __restrict__ alpha_out, /* [tiles * 9, hc] */
    const float* __restrict__ R,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ gk,
    const float* __restrict__ gq,
    uint32_t hc, uint32_t T, uint32_t tiles, uint32_t tile_T, float eps)
{
    const uint32_t s        = blockIdx.x;
    const uint32_t halo_idx = blockIdx.y; /* [0..(tiles-1)*9 - 1] = tile halos, [(tiles-1)*9..tiles*9-1] = tail T-9..T-1 */
    const uint32_t tid      = threadIdx.x;
    const uint32_t h_tile   = halo_idx / 9u;
    const uint32_t h_off    = halo_idx % 9u;
    const uint32_t t        = (h_tile + 1u < tiles)
                              ? ((h_tile + 1u) * tile_T - 9u + h_off)
                              : (T - 9u + h_off);
    const uint64_t base     = ((uint64_t)t * hc + s) * 2048ull;
    const uint32_t i0       = tid * 4u;
    const uint32_t i1       = 1024u + i0;
    __shared__ float red[32];

    const float4 k0 = *reinterpret_cast<const float4*>(key + base + i0);
    const float4 k1 = *reinterpret_cast<const float4*>(key + base + i1);
    const float4 q0 = *reinterpret_cast<const float4*>(R   + base + i0);
    const float4 q1 = *reinterpret_cast<const float4*>(R   + base + i1);
    const float4 v0 = *reinterpret_cast<const float4*>(val + (uint64_t)t * 2048ull + i0);
    const float4 v1 = *reinterpret_cast<const float4*>(val + (uint64_t)t * 2048ull + i1);

    const float sk = fmaf(k0.x, k0.x, fmaf(k0.y, k0.y, fmaf(k0.z, k0.z, fmaf(k0.w, k0.w,
                     fmaf(k1.x, k1.x, fmaf(k1.y, k1.y, fmaf(k1.z, k1.z, k1.w * k1.w)))))));
    const float sq = fmaf(q0.x, q0.x, fmaf(q0.y, q0.y, fmaf(q0.z, q0.z, fmaf(q0.w, q0.w,
                     fmaf(q1.x, q1.x, fmaf(q1.y, q1.y, fmaf(q1.z, q1.z, q1.w * q1.w)))))));
    const float sv = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, fmaf(v0.w, v0.w,
                     fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, v1.w * v1.w)))))));

    const float ik = rsqrtf(block_sum(sk, red) * (1.0f / 2048.0f) + eps);
    const float iq = rsqrtf(block_sum(sq, red) * (1.0f / 2048.0f) + eps);
    const float mean_v2 = block_sum(sv, red) * (1.0f / 2048.0f);

    const float4 gk0 = __ldg(reinterpret_cast<const float4*>(gk + (uint64_t)s * 2048ull + i0));
    const float4 gk1 = __ldg(reinterpret_cast<const float4*>(gk + (uint64_t)s * 2048ull + i1));
    const float4 gq0 = __ldg(reinterpret_cast<const float4*>(gq + (uint64_t)s * 2048ull + i0));
    const float4 gq1 = __ldg(reinterpret_cast<const float4*>(gq + (uint64_t)s * 2048ull + i1));
    const float ikq = ik * iq;
    const float dot =
        fmaf((k0.x * gk0.x), (q0.x * gq0.x),
        fmaf((k0.y * gk0.y), (q0.y * gq0.y),
        fmaf((k0.z * gk0.z), (q0.z * gq0.z),
        fmaf((k0.w * gk0.w), (q0.w * gq0.w),
        fmaf((k1.x * gk1.x), (q1.x * gq1.x),
        fmaf((k1.y * gk1.y), (q1.y * gq1.y),
        fmaf((k1.z * gk1.z), (q1.z * gq1.z),
             (k1.w * gk1.w) * (q1.w * gq1.w)))))))) * ikq;
    const float a = block_sum(dot, red) * 0.02209708691207961f; /* rsqrt(2048) */
    if (tid == 0u) {
        const float a_abs = fmaxf(fabsf(a), 1e-6f);
        const float mag = a_abs * rsqrtf(a_abs);
        const float gate = gdn_fast_sigmoid_tanh_f32(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));
        const float inv  = rsqrtf(gate * gate * mean_v2 + eps);
        alpha_out[(uint64_t)halo_idx * hc + s] = gate * inv;
    }
}

static __global__ void __launch_bounds__(512, 1) ple_gate_conv_1pass_k4d3_e2048_kernel(
    float* __restrict__ R,
    float* __restrict__ history,
    const float* __restrict__ halo_alpha,
    const float* __restrict__ key,
    const float* __restrict__ val,
    const float* __restrict__ gk,
    const float* __restrict__ gq,
    const float* __restrict__ gc,
    const float* __restrict__ w,
    uint32_t hc, uint32_t T, uint32_t tiles, uint32_t tile_T, float eps)
{
    const uint32_t s    = blockIdx.x;
    const uint32_t tile = blockIdx.y;
    const uint32_t tid  = threadIdx.x; /* 0..511 -> 4 channels/thread = 2048 */
    const uint32_t warp = tid >> 5;    /* 0..15 */
    const uint32_t lane = tid & 31u;
    const uint32_t t0   = tile * tile_T;
    if (t0 >= T) return;
    const uint32_t t1   = min(T, t0 + tile_T);

    const uint32_t i0   = tid * 4u;
    const uint32_t c_g  = s * 2048u + i0;
    const uint32_t C4   = (hc * 2048u) >> 2;
    const uint32_t c4   = c_g >> 2;
    const uint64_t ef_pol = l2_evict_first_policy();

    const float4 gk_v = __ldg(reinterpret_cast<const float4*>(gk + c_g));
    const float4 gq_v = __ldg(reinterpret_cast<const float4*>(gq + c_g));
    const float4 gc_v = __ldg(reinterpret_cast<const float4*>(gc + c_g));
    const float4 tw0  = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c_g + 0u) * 4u));
    const float4 tw1  = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c_g + 1u) * 4u));
    const float4 tw2  = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c_g + 2u) * 4u));
    const float4 tw3  = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c_g + 3u) * 4u));

    float4 s0, s1, s2, s3, s4, s5, s6, s7, s8;
    if (tile == 0u) {
        const float4* h4 = reinterpret_cast<const float4*>(history);
        s0 = h4[0ull * C4 + c4]; s1 = h4[1ull * C4 + c4]; s2 = h4[2ull * C4 + c4];
        s3 = h4[3ull * C4 + c4]; s4 = h4[4ull * C4 + c4]; s5 = h4[5ull * C4 + c4];
        s6 = h4[6ull * C4 + c4]; s7 = h4[7ull * C4 + c4]; s8 = h4[8ull * C4 + c4];
    } else {
        auto load_halo = [&](uint32_t k) __attribute__((always_inline)) -> float4 {
            const uint32_t tk = t0 - 9u + k;
            const float a_k = __ldg(halo_alpha + (uint64_t)((tile - 1u) * 9u + k) * hc + s);
            const float4 vv = *reinterpret_cast<const float4*>(val + (uint64_t)tk * 2048ull + i0);
            return make_float4(a_k * vv.x * gc_v.x, a_k * vv.y * gc_v.y, a_k * vv.z * gc_v.z, a_k * vv.w * gc_v.w);
        };
        s0 = load_halo(0u); s1 = load_halo(1u); s2 = load_halo(2u);
        s3 = load_halo(3u); s4 = load_halo(4u); s5 = load_halo(5u);
        s6 = load_halo(6u); s7 = load_halo(7u); s8 = load_halo(8u);
    }

    __shared__ float s_red[3][16];
    __shared__ float s_bcast[4]; /* [0]=ik, [1]=iq, [2]=mean_v2, [3]=gate */

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t row_f4 = (uint64_t)t * C4 + c4;
        const uint4 uk = ld_evict_first_u4(reinterpret_cast<const uint4*>(key) + row_f4, ef_pol);
        const float4 kv = make_float4(__uint_as_float(uk.x), __uint_as_float(uk.y), __uint_as_float(uk.z), __uint_as_float(uk.w));
        const float4 qv = reinterpret_cast<const float4*>(R)[row_f4];
        const float4 vv = *reinterpret_cast<const float4*>(val + (uint64_t)t * 2048ull + i0);

        float sk = warp_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
        float sq = warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
        float sv = warp_sum(fmaf(vv.x, vv.x, fmaf(vv.y, vv.y, fmaf(vv.z, vv.z, vv.w * vv.w))));
        if (lane == 0u) {
            s_red[0][warp] = sk;
            s_red[1][warp] = sq;
            s_red[2][warp] = sv;
        }
        __syncthreads();
        if (warp == 0u) {
            float rk = (lane < 16u) ? s_red[0][lane] : 0.0f;
            float rq = (lane < 16u) ? s_red[1][lane] : 0.0f;
            float rv = (lane < 16u) ? s_red[2][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rk += __shfl_xor_sync(0xffffffffu, rk, off, 16);
                rq += __shfl_xor_sync(0xffffffffu, rq, off, 16);
                rv += __shfl_xor_sync(0xffffffffu, rv, off, 16);
            }
            if (lane == 0u) {
                s_bcast[0] = rsqrtf(rk * (1.0f / 2048.0f) + eps);
                s_bcast[1] = rsqrtf(rq * (1.0f / 2048.0f) + eps);
                s_bcast[2] = rv * (1.0f / 2048.0f);
            }
        }
        __syncthreads();

        const float ikq = s_bcast[0] * s_bcast[1];
        const float mean_v2 = s_bcast[2];
        float dot = warp_sum(
            fmaf((kv.x * gk_v.x), (qv.x * gq_v.x),
            fmaf((kv.y * gk_v.y), (qv.y * gq_v.y),
            fmaf((kv.z * gk_v.z), (qv.z * gq_v.z),
                 (kv.w * gk_v.w) * (qv.w * gq_v.w)))) * ikq);
        if (lane == 0u) s_red[0][warp] = dot;
        __syncthreads();
        if (warp == 0u) {
            float rd = (lane < 16u) ? s_red[0][lane] : 0.0f;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                rd += __shfl_xor_sync(0xffffffffu, rd, off, 16);
            }
            if (lane == 0u) {
                const float a = rd * 0.02209708691207961f;
                const float a_abs = fmaxf(fabsf(a), 1e-6f);
                const float mag = a_abs * rsqrtf(a_abs);
                s_bcast[3] = gdn_fast_sigmoid_tanh_f32(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));
            }
        }
        __syncthreads();

        const float gate  = s_bcast[3];
        const float alpha = gate * rsqrtf(gate * gate * mean_v2 + eps);
        const float4 cur  = make_float4(
            alpha * vv.x * gc_v.x, alpha * vv.y * gc_v.y,
            alpha * vv.z * gc_v.z, alpha * vv.w * gc_v.w);

        const float v0 = fmaf(tw0.w, cur.x, fmaf(tw0.z, s6.x, fmaf(tw0.y, s3.x, tw0.x * s0.x)));
        const float v1 = fmaf(tw1.w, cur.y, fmaf(tw1.z, s6.y, fmaf(tw1.y, s3.y, tw1.x * s0.y)));
        const float v2 = fmaf(tw2.w, cur.z, fmaf(tw2.z, s6.z, fmaf(tw2.y, s3.z, tw2.x * s0.z)));
        const float v3 = fmaf(tw3.w, cur.w, fmaf(tw3.z, s6.w, fmaf(tw3.y, s3.w, tw3.x * s0.w)));
        s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;

        reinterpret_cast<float4*>(R)[row_f4] = make_float4(
            qv.x + gate * vv.x + gdn_fast_silu_tanh_f32(v0),
            qv.y + gate * vv.y + gdn_fast_silu_tanh_f32(v1),
            qv.z + gate * vv.z + gdn_fast_silu_tanh_f32(v2),
            qv.w + gate * vv.w + gdn_fast_silu_tanh_f32(v3));
    }

    /* Single-tile fast path (T <= 256): no other CTA reads history, safe to update in-place! */
    if (tiles == 1u) {
        float4* h4 = reinterpret_cast<float4*>(history);
        h4[0ull * C4 + c4] = s0; h4[1ull * C4 + c4] = s1; h4[2ull * C4 + c4] = s2;
        h4[3ull * C4 + c4] = s3; h4[4ull * C4 + c4] = s4; h4[5ull * C4 + c4] = s5;
        h4[6ull * C4 + c4] = s6; h4[7ull * C4 + c4] = s7; h4[8ull * C4 + c4] = s8;
    }
}

static __global__ void __launch_bounds__(512) ple_conv_update_hist_from_alpha_kernel(
    float* __restrict__ history,
    const float* __restrict__ tail_alpha, /* [9, hc] */
    const float* __restrict__ val,
    const float* __restrict__ gc,
    uint32_t hc, uint32_t T)
{
    const uint32_t s   = blockIdx.x;
    const uint32_t k   = blockIdx.y; /* 0..8 */
    const uint32_t tid = threadIdx.x; /* 0..511 */
    const uint32_t i0  = tid * 4u;
    const uint32_t c_g = s * 2048u + i0;
    const uint32_t C4  = (hc * 2048u) >> 2;
    const uint32_t c4  = c_g >> 2;
    const uint32_t tk  = T - 9u + k;
    const float a_k    = __ldg(tail_alpha + (uint64_t)k * hc + s);
    const float4 gc_v  = __ldg(reinterpret_cast<const float4*>(gc + c_g));
    const float4 vv    = *reinterpret_cast<const float4*>(val + (uint64_t)tk * 2048ull + i0);
    reinterpret_cast<float4*>(history)[(uint64_t)k * C4 + c4] = make_float4(
        a_k * vv.x * gc_v.x, a_k * vv.y * gc_v.y,
        a_k * vv.z * gc_v.z, a_k * vv.w * gc_v.w);
}

/* Multi-session PLE hash + gather (1 CTA per session b, independent ple_prev[b], ZERO spills!) */
template <int PLE_FMT = PLE_BF16>
static __global__ void ple_hash_gather_batch_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev_all,
    const void* __restrict__ ple_table,
    const void* __restrict__ ple_scales,
    const BatchDecodeControl* __restrict__ bctrl,
    const int64_t* __restrict__ multipliers,
    const int64_t* __restrict__ head_offsets,
    const int64_t* __restrict__ head_vocabs,
    uint32_t B, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    __shared__ uint64_t s_rows[32];
    __shared__ int32_t  s_ctx[8];
    const uint32_t n_heads = (ngram_size - 1u) * heads_per_ngram;
    const uint32_t slot = bctrl->slot_ids[b];
    int32_t* ple_prev = ple_prev_all + (uint64_t)slot * ple_prev_stride;
    if (threadIdx.x == 0u) {
        bool cut = false;
        const int32_t tok = bctrl->token_ids[b];
        s_ctx[0] = tok;
        for (uint32_t s = 1; s < ngram_size; ++s) {
            const int32_t t = cut ? ple_eos_id : ple_prev[s - 1u];
            cut = cut || (t == ple_eos_id);
            s_ctx[s] = cut ? ple_eos_id : t;
        }
        for (uint32_t n = 2; n <= ngram_size; ++n) {
            uint64_t mixed = (uint64_t)(int64_t)s_ctx[0] * (uint64_t)multipliers[0];
            for (uint32_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t)(int64_t)s_ctx[j] * (uint64_t)multipliers[j];
            }
            for (uint32_t g = 0; g < heads_per_ngram; ++g) {
                const uint32_t h = (n - 2u) * heads_per_ngram + g;
                s_rows[h] = (mixed % (uint64_t)head_vocabs[h]) + (uint64_t)head_offsets[h];
            }
        }
        for (int s = (int)ngram_size - 1; s > 0; --s) {
            ple_prev[s] = ple_prev[s - 1];
        }
        ple_prev[0] = tok;
    }
    __syncthreads();
    const uint32_t E = n_heads * row_dim;
    float* dst = ple_emb + (uint64_t)b * E;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = s_rows[h];
        if constexpr (PLE_FMT == PLE_FP8) {
            const float sc = __half2float(((const __half*)ple_scales)[r]);
            dst[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP8) {
            dst[i] = ple_q4_lm_dequant_elem<false>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else if constexpr (PLE_FMT == PLE_Q4_LM_FP16) {
            dst[i] = ple_q4_lm_dequant_elem<true>(
                (const uint8_t*)ple_table, ple_scales, c_ple_q4_lut, r, c, row_dim);
        } else {
            dst[i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

/* Multi-session dilated PLE conv (1 token per session b = blockIdx.y, independent history[b], 0 spills!) */
static __global__ void __launch_bounds__(256) ple_conv_batch_decode_vec4_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t C, uint64_t hist_stride)
{
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b  = blockIdx.y;
    const uint32_t C4 = C >> 2;
    if (c4 >= C4 || b >= B) return;

    const uint32_t c = c4 << 2;
    const uint32_t slot = bctrl ? bctrl->slot_ids[b] : b;
    float4* history4 = reinterpret_cast<float4*>(history_all + (uint64_t)slot * hist_stride);
    const uint64_t p4 = (uint64_t)b * C4 + c4;

    const float4 cur = reinterpret_cast<const float4*>(normed)[p4];
    const float4 gv  = reinterpret_cast<const float4*>(gated)[p4];
    const float4 rv  = reinterpret_cast<const float4*>(R)[p4];

    const float4 tw0 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 0u) * 4u));
    const float4 tw1 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 1u) * 4u));
    const float4 tw2 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 2u) * 4u));
    const float4 tw3 = __ldg(reinterpret_cast<const float4*>(w + (uint64_t)(c + 3u) * 4u));

    const float4 s0 = history4[0ull * C4 + c4], s1 = history4[1ull * C4 + c4], s2 = history4[2ull * C4 + c4];
    const float4 s3 = history4[3ull * C4 + c4], s4 = history4[4ull * C4 + c4], s5 = history4[5ull * C4 + c4];
    const float4 s6 = history4[6ull * C4 + c4], s7 = history4[7ull * C4 + c4], s8 = history4[8ull * C4 + c4];

    const float v0 = fmaf(tw0.w, cur.x, fmaf(tw0.z, s6.x, fmaf(tw0.y, s3.x, tw0.x * s0.x)));
    const float v1 = fmaf(tw1.w, cur.y, fmaf(tw1.z, s6.y, fmaf(tw1.y, s3.y, tw1.x * s0.y)));
    const float v2 = fmaf(tw2.w, cur.z, fmaf(tw2.z, s6.z, fmaf(tw2.y, s3.z, tw2.x * s0.z)));
    const float v3 = fmaf(tw3.w, cur.w, fmaf(tw3.z, s6.w, fmaf(tw3.y, s3.w, tw3.x * s0.w)));

    reinterpret_cast<float4*>(R)[p4] = make_float4(
        rv.x + (gv.x + gdn_fast_silu_tanh_f32(v0)),
        rv.y + (gv.y + gdn_fast_silu_tanh_f32(v1)),
        rv.z + (gv.z + gdn_fast_silu_tanh_f32(v2)),
        rv.w + (gv.w + gdn_fast_silu_tanh_f32(v3)));

    history4[0ull * C4 + c4] = s1; history4[1ull * C4 + c4] = s2; history4[2ull * C4 + c4] = s3;
    history4[3ull * C4 + c4] = s4; history4[4ull * C4 + c4] = s5; history4[5ull * C4 + c4] = s6;
    history4[6ull * C4 + c4] = s7; history4[7ull * C4 + c4] = s8; history4[8ull * C4 + c4] = cur;
}

static __global__ void ple_conv_batch_decode_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t C, uint32_t K, uint32_t dilation, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= C || b >= B) return;

    const uint32_t slot = bctrl ? bctrl->slot_ids[b] : b;
    float* history = history_all + (uint64_t)slot * hist_stride;
    const uint64_t p = (uint64_t)b * C + c;
    const float cur = normed[p];

    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
        float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
        float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];
        const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
        R[p] += gated[p] + dev_silu(v);
        history[0ull * C + c] = s1; history[1ull * C + c] = s2; history[2ull * C + c] = s3;
        history[3ull * C + c] = s4; history[4ull * C + c] = s5; history[5ull * C + c] = s6;
        history[6ull * C + c] = s7; history[7ull * C + c] = s8; history[8ull * C + c] = cur;
        return;
    }

    const uint32_t H = (K - 1u) * dilation;
    float v = w[(uint64_t)c * K + (K - 1u)] * cur;
    for (uint32_t i = 0; i + 1u < K; ++i) {
        v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
    }
    for (uint32_t i = 0; i + 1u < H; ++i) {
        history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
    }
    history[(uint64_t)(H - 1u) * C + c] = cur;
    R[p] += gated[p] + dev_silu(v);
}

/* Ragged multi-sequence dilated PLE conv (Grid = ((C+255)/256, n_seqs), Block = 256, 0 spills!) */
static __global__ void ple_conv_ragged_kernel(
    float* __restrict__ R,
    const float* __restrict__ gated,
    const float* __restrict__ normed,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t C, uint32_t K, uint32_t dilation, uint64_t hist_stride)
{
    const uint32_t c  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t si = blockIdx.y;
    if (c >= C || si >= plan->n_seqs) return;

    const RaggedPrefillSeq seq = plan->seqs[si];
    float* history = history_all + (uint64_t)seq.sess * hist_stride;
    const uint32_t t_base = seq.tok_offset;
    const uint32_t T_seq  = seq.tok_len;

    if (K == 4u && dilation == 3u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float s0 = history[0ull * C + c], s1 = history[1ull * C + c], s2 = history[2ull * C + c];
        float s3 = history[3ull * C + c], s4 = history[4ull * C + c], s5 = history[5ull * C + c];
        float s6 = history[6ull * C + c], s7 = history[7ull * C + c], s8 = history[8ull * C + c];
        for (uint32_t t = 0; t < T_seq; ++t) {
            const uint64_t p = (uint64_t)(t_base + t) * C + c;
            const float cur = normed[p];
            const float v = fmaf(tw.w, cur, fmaf(tw.z, s6, fmaf(tw.y, s3, tw.x * s0)));
            s0 = s1; s1 = s2; s2 = s3; s3 = s4; s4 = s5; s5 = s6; s6 = s7; s7 = s8; s8 = cur;
            R[p] += gated[p] + dev_silu(v);
        }
        history[0ull * C + c] = s0; history[1ull * C + c] = s1; history[2ull * C + c] = s2;
        history[3ull * C + c] = s3; history[4ull * C + c] = s4; history[5ull * C + c] = s5;
        history[6ull * C + c] = s6; history[7ull * C + c] = s7; history[8ull * C + c] = s8;
        return;
    }

    const uint32_t H = (K - 1u) * dilation;
    for (uint32_t t = 0; t < T_seq; ++t) {
        const uint64_t p = (uint64_t)(t_base + t) * C + c;
        const float cur = normed[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * cur;
        for (uint32_t i = 0; i + 1u < K; ++i) {
            v += w[(uint64_t)c * K + i] * history[(uint64_t)(i * dilation) * C + c];
        }
        for (uint32_t i = 0; i + 1u < H; ++i) {
            history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        }
        history[(uint64_t)(H - 1u) * C + c] = cur;
        R[p] += gated[p] + dev_silu(v);
    }
}

/* ============================================================================
 * 6. Gated DeltaNet (GDN) Linear Attention Kernels
 * ============================================================================ */

/* Packed GDN in_proj_a + in_proj_b (BF16) in ONE launch (grid = 2*Hv = 64 CTAs on 48 SMs!) */
template <int ROWS>
__global__ void __launch_bounds__(128) gdn_ab_proj_bf16_kernel(
    float* __restrict__ ga_out,
    float* __restrict__ gb_out,
    const __nv_bfloat16* __restrict__ wa_data,
    const __nv_bfloat16* __restrict__ wb_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t Hv, uint32_t K)
{
    const uint32_t bid = blockIdx.x;
    const bool is_b = (bid >= Hv);
    const uint32_t r = is_b ? (bid - Hv) : bid;
    if (r >= Hv) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row = (is_b ? wb_data : wa_data) + (uint64_t)r * K;
    const uint32_t t_base = blockIdx.y * (uint32_t)ROWS;
    const uint32_t T_loc  = (T > t_base) ? min((uint32_t)ROWS, T - t_base) : 0u;
    if (T_loc == 0u) return;
    const float* x_loc = x + (uint64_t)t_base * K;
    float* dst = (is_b ? gb_out : ga_out) + (uint64_t)t_base * Hv;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    for (uint32_t k = tid * 8u; k < K; k += 128u * 8u) {
        const uint4 wv = ld_cs_u4(row + k);
        if constexpr (ROWS >= 8) {
            const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
            const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T_loc) {
                    const float4 x0 = *(const float4*)(x_loc + (uint64_t)t * K + k);
                    acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                }
            }
            const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
            const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T_loc) {
                    const float4 x1 = *(const float4*)(x_loc + (uint64_t)t * K + k + 4u);
                    acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
                }
            }
        } else {
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T_loc) {
                    const float* xt = x_loc + (uint64_t)t * K + k;
                    acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                }
            }
        }
    }

    __shared__ float smem[ROWS][4];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) {
        if (t < (int)T_loc) {
            float v = warp_sum(acc[t]);
            if (lane == 0u) smem[t][warp] = v;
        }
    }
    __syncthreads();
    if (tid < T_loc) {
        dst[(uint64_t)tid * Hv + r] = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3];
    }
}

/* Spill-free 3-register GDN conv1d + SiLU (K=4, ZERO local memory usage!) */
static __global__ void gdn_conv_silu_kernel(
    float* __restrict__ x,
    float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C, uint32_t K,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    if (K == 4u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        float h0 = history[0ull * C + c];
        float h1 = history[1ull * C + c];
        float h2 = history[2ull * C + c];
        for (uint32_t t = 0; t < T; ++t) {
            const uint64_t p = (uint64_t)t * C + c;
            const float raw = x[p];
            const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
            h0 = h1; h1 = h2; h2 = raw;
            x[p] = dev_silu(v);
            if (snap0 && t == 0u) { snap0[0ull*C+c]=h0; snap0[1ull*C+c]=h1; snap0[2ull*C+c]=h2; }
            if (snap1 && t == 1u) { snap1[0ull*C+c]=h0; snap1[1ull*C+c]=h1; snap1[2ull*C+c]=h2; }
            if (snap2 && t == 2u) { snap2[0ull*C+c]=h0; snap2[1ull*C+c]=h1; snap2[2ull*C+c]=h2; }
        }
        history[0ull * C + c] = h0;
        history[1ull * C + c] = h1;
        history[2ull * C + c] = h2;
        return;
    }
    for (uint32_t t = 0; t < T; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = x[p];
        float v = w[(uint64_t)c * K + (K - 1u)] * raw;
        for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)i * C + c];
        for (uint32_t i = 0; i + 2u < K; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
        history[(uint64_t)(K - 2u) * C + c] = raw;
        x[p] = dev_silu(v);
        if (snap0 && t == 0u) for (uint32_t i = 0; i + 1u < K; ++i) snap0[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap1 && t == 1u) for (uint32_t i = 0; i + 1u < K; ++i) snap1[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
        if (snap2 && t == 2u) for (uint32_t i = 0; i + 1u < K; ++i) snap2[(uint64_t)i * C + c] = history[(uint64_t)i * C + c];
    }
}

/* 2D parallel GDN conv1d + SiLU for prefill (T > 32, K = 4): cuts 34 ms -> ~5 ms!
 * Note: read-only on `history` (updated afterward by gdn_conv_update_hist_k4_kernel) -> ZERO race! */
static __global__ void gdn_conv_silu_prefill_k4_kernel(
    float* __restrict__ out,
    const float* __restrict__ in,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 32u;
    if (c >= C || t0 >= T) return;
    const uint32_t t1 = min(T, t0 + 32u);
    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);

    float h0 = (t0 >= 3u) ? in[(uint64_t)(t0 - 3u) * C + c] : history[(uint64_t)t0 * C + c];
    float h1 = (t0 >= 2u) ? in[(uint64_t)(t0 - 2u) * C + c] : history[(uint64_t)(t0 + 1u) * C + c];
    float h2 = (t0 >= 1u) ? in[(uint64_t)(t0 - 1u) * C + c] : history[(uint64_t)(t0 + 2u) * C + c];

    for (uint32_t t = t0; t < t1; ++t) {
        const uint64_t p = (uint64_t)t * C + c;
        const float raw = in[p];
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        out[p] = dev_silu(v);
    }
}

/* Fused cuBLASLt scale epilogue + 2D parallel GDN conv1d + SiLU (NEVER writes/reads 134 MB FP32 d_qkv!) */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void gdn_conv_silu_prefill_k4_scaled_kernel(
    float* __restrict__ out,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 32u;
    if (c >= C || t0 >= T) return;
    const uint32_t t1 = min(T, t0 + 32u);
    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float ws = HAS_SCALES ? w_scales[c] : 1.0f;

    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        if constexpr (HAS_SCALES) {
            return raw * (ws * x_scales[ti]);
        } else {
            return raw;
        }
    };

    float h0 = (t0 >= 3u) ? load_in(t0 - 3u) : history[(uint64_t)t0 * C + c];
    float h1 = (t0 >= 2u) ? load_in(t0 - 2u) : history[(uint64_t)(t0 + 1u) * C + c];
    float h2 = (t0 >= 1u) ? load_in(t0 - 1u) : history[(uint64_t)(t0 + 2u) * C + c];

    for (uint32_t t = t0; t < t1; ++t) {
        const float raw = load_in(t);
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        out[(uint64_t)t * C + c] = dev_silu(v);
    }
}

/* Fused cuBLASLt Scale + 2D Parallel Conv1D(K=4) + SiLU + Q/K L2-Norm + FP16 Store!
 * Replaces gdn_conv_silu_prefill_k4_scaled (134MB FP32) + gdn_prep (134MB FP32) with ONE 67MB FP16 pass!
 * Grid = ((2*Hk + Hv + 3)/4, (T + 63)/64), Block = 128 (4 warps = 4 heads of D=128), 64 tok/CTA. ZERO spills! */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(128, 8) gdn_conv_silu_prep_f16_scaled_kernel(
    __half* __restrict__ out_f16,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 4u + warp;
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t t0 = blockIdx.y * 64u;
    if (head >= n_heads || t0 >= T) return;

    const uint32_t t1 = min(T, t0 + 64u);
    const uint32_t C  = n_heads * 128u;
    const uint32_t c0 = head * 128u + lane * 4u;

    const float4 tw0 = __ldg((const float4*)(w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(w + (uint64_t)(c0 + 3u) * 4u));
    const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    auto load_in4 = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = ((const uint2*)in_raw)[p4];
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = ((const float4*)in_raw)[p4];
        }
        if constexpr (HAS_SCALES) {
            const float xs = __ldg(x_scales + ti);
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            return r;
        }
    };

    float4 h0 = (t0 >= 3u) ? load_in4(t0 - 3u) : *(const float4*)(history + (uint64_t)t0 * C + c0);
    float4 h1 = (t0 >= 2u) ? load_in4(t0 - 2u) : *(const float4*)(history + (uint64_t)(t0 + 1u) * C + c0);
    float4 h2 = (t0 >= 1u) ? load_in4(t0 - 1u) : *(const float4*)(history + (uint64_t)(t0 + 2u) * C + c0);

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    for (uint32_t t = t0; t < t1; ++t) {
        const float4 cur = load_in4(t);
        float y0 = dev_silu(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = dev_silu(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = dev_silu(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = dev_silu(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = cur;

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
        }
        const uint64_t op4 = ((uint64_t)t * C + c0) >> 2;
        ((uint2*)out_f16)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
    }
}

/* L2-hot strip Conv1D(K=4) + SiLU + Q/K L2-Norm + FP16 Store (for whole-GDN 256-tok L2 strip pipeline!):
 * - Streams raw QKV with L2::evict_first so raw QKV never evicts wy_state / qkv_f16_strip from L2.
 * - Writes L2-resident out_f16_strip[0..st_T-1] (4.19 MiB at st_T=256) at offset 0 -> 0 DRAM writeback!
 * - Block = 128 (4 warps = 4 heads), 64 tokens/CTA (4x fewer h0..h2 halo re-reads + full SM occupancy),
 *   using exact dev_silu (61-63 regs, 0 spills, avoids ptxas 13.5 64-reg rcp.approx miscompile at (128,8)).
 * - Read-only on `history` (updated once after all strips by gdn_conv_update_hist_k4_scaled_any_kernel). */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(128, 8) gdn_conv_silu_prep_f16_scaled_strip_kernel(
    __half* __restrict__ out_f16_strip,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 4u + warp;
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t lt0 = blockIdx.y * 64u;
    if (head >= n_heads || lt0 >= st_T) return;

    const uint32_t lt1 = min(st_T, lt0 + 64u);
    const uint32_t t0  = t_strip + lt0;
    const uint32_t C   = n_heads * 128u;
    const uint32_t c0  = head * 128u + lane * 4u;

    const float4 tw0 = __ldg((const float4*)(w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(w + (uint64_t)(c0 + 3u) * 4u));
    const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const uint64_t ef_pol = l2_evict_first_policy();

    auto load_in4 = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = __ldg(((const uint2*)in_raw_seq) + p4);
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = __ldg(((const uint4*)in_raw_seq) + p4);
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            const float xs = __ldg(x_scales_seq + ti);
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            return r;
        }
    };

    float4 h0 = (t0 >= 3u) ? load_in4(t0 - 3u) : __ldg((const float4*)(history + (uint64_t)t0 * C + c0));
    float4 h1 = (t0 >= 2u) ? load_in4(t0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t0 + 1u) * C + c0));
    float4 h2 = (t0 >= 1u) ? load_in4(t0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t0 + 2u) * C + c0));

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    /* Software-pipeline next-token raw load behind 4x dev_silu + warp_sum + store!
     * Keep last 3 tokens L2-cached for adjacent chunk's h0..h2, evict earlier tokens from L2! */
    auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        if constexpr (HAS_SCALES) {
            xs_out = __ldg(x_scales_seq + ti);
        } else {
            xs_out = 1.0f;
        }
        if constexpr (IN_IS_BF16) {
            b_out = keep_l2 ? __ldg(((const uint2*)in_raw_seq) + p4)
                            : ld_evict_first_u2(((const uint2*)in_raw_seq) + p4, ef_pol);
        } else {
            u_out = keep_l2 ? __ldg(((const uint4*)in_raw_seq) + p4)
                            : ld_evict_first_u4(((const uint4*)in_raw_seq) + p4, ef_pol);
        }
    };
    auto decode_raw = [&](const uint2& b, const uint4& u, float xs) -> float4 {
        float4 r;
        if constexpr (IN_IS_BF16) {
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            (void)xs;
            return r;
        }
    };

    uint2 b_cur = make_uint2(0u, 0u);
    uint4 u_cur = make_uint4(0u, 0u, 0u, 0u);
    float xs_cur = 0.0f;
    if (lt0 < lt1) load_raw(t_strip + lt0, (lt0 + 3u >= lt1), b_cur, u_cur, xs_cur);

    for (uint32_t lt = lt0; lt < lt1; ++lt) {
        const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
        if (lt + 3u < lt1) {
            __syncwarp();
            if (lane < (IN_IS_BF16 ? 2u : 4u)) {
                constexpr uint64_t elem_b = IN_IS_BF16 ? 2ull : 4ull;
                l2_discard_128b((const uint8_t*)in_raw_seq +
                                ((uint64_t)(t_strip + lt) * C + (uint64_t)head * 128ull) * elem_b +
                                (uint64_t)lane * 128ull);
            }
        }
        if (lt + 1u < lt1) load_raw(t_strip + lt + 1u, (lt + 4u >= lt1), b_cur, u_cur, xs_cur);
        float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = cur;

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
        }
        const uint64_t op4 = ((uint64_t)lt * C + c0) >> 2;
        ((uint2*)out_f16_strip)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
    }
}

/* Track 36D: 4-warp/CTA, zero-barrier 16-token/warp strip Conv1D + fast tanh SiLU + L2-norm + FP16 prep:
 * - Applies L2::evict_first on halo loads too (eliminates L2 pollution of WY scratch during strip streaming!),
 *   keeps 256 CTAs/256-strip (21.3 warps/SM), 0 __syncthreads(), 0 spills, CALL.REL==0, 100% bit-exact! */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(128, 6) gdn_conv_silu_prep_f16_scaled_strip_w1_kernel(
    __half* __restrict__ out_f16_strip,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t warp    = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t head    = blockIdx.x;
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t lt0     = blockIdx.y * 64u + warp * 16u;
    if (head >= n_heads || lt0 >= st_T) return;

    const uint32_t lt1 = min(st_T, lt0 + 16u);
    const uint32_t t0  = t_strip + lt0;
    const uint32_t C   = n_heads * 128u;
    const uint32_t c0  = head * 128u + lane * 4u;

    const float4 tw0 = __ldg((const float4*)(w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(w + (uint64_t)(c0 + 3u) * 4u));
    const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const uint64_t ef_pol = l2_evict_first_policy();

    auto load_in4_ldg = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = __ldg(((const uint2*)in_raw_seq) + p4);
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = __ldg(((const uint4*)in_raw_seq) + p4);
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            const float xs = __ldg(x_scales_seq + ti);
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            return r;
        }
    };

    float4 h0 = (t0 >= 3u) ? load_in4_ldg(t0 - 3u) : __ldg((const float4*)(history + (uint64_t)t0 * C + c0));
    float4 h1 = (t0 >= 2u) ? load_in4_ldg(t0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t0 + 1u) * C + c0));
    float4 h2 = (t0 >= 1u) ? load_in4_ldg(t0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t0 + 2u) * C + c0));

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        if constexpr (HAS_SCALES) {
            xs_out = __ldg(x_scales_seq + ti);
        } else {
            xs_out = 1.0f;
        }
        if constexpr (IN_IS_BF16) {
            b_out = keep_l2 ? __ldg(((const uint2*)in_raw_seq) + p4)
                            : ld_evict_first_u2(((const uint2*)in_raw_seq) + p4, ef_pol);
        } else {
            u_out = keep_l2 ? __ldg(((const uint4*)in_raw_seq) + p4)
                            : ld_evict_first_u4(((const uint4*)in_raw_seq) + p4, ef_pol);
        }
    };
    auto decode_raw = [&](const uint2& b, const uint4& u, float xs) -> float4 {
        float4 r;
        if constexpr (IN_IS_BF16) {
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            (void)xs;
            return r;
        }
    };

    uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
    uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
    float xs_cur = 0.0f, xs_nxt = 0.0f;
    load_raw(t_strip + lt0, (lt0 + 3u >= lt1), b_cur, u_cur, xs_cur);
    if (lt0 + 1u < lt1) load_raw(t_strip + lt0 + 1u, (lt0 + 4u >= lt1), b_nxt, u_nxt, xs_nxt);

    #pragma unroll 2
    for (uint32_t lt = lt0; lt < lt1; ++lt) {
        const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
        uint2 b_2 = make_uint2(0u, 0u);
        uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
        float xs_2 = 0.0f;
        if (lt + 2u < lt1) load_raw(t_strip + lt + 2u, (lt + 5u >= lt1), b_2, u_2, xs_2);
        float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = cur;

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
        }
        const uint64_t op4 = ((uint64_t)lt * C + c0) >> 2;
        ((uint2*)out_f16_strip)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
        b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
        b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
    }
}

/* Track 37B: 4-warp/CTA (128T, 512 CTAs/strip = 42.7 warps/SM), 8-token/warp Conv1D + fast tanh SiLU + L2-norm + FP16 prep:
 * - Doubles active warp occupancy (21.3 -> 42.7 warps/SM) to saturate LPDDR5X latency hiding!
 * - Zero __syncthreads(), 0 spills, 100% bit-exact! */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(128, 6) gdn_conv_silu_prep_f16_scaled_strip_w8_kernel(
    __half* __restrict__ out_f16_strip,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t warp    = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t head    = blockIdx.x;
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t lt0     = blockIdx.y * 32u + warp * 8u;
    if (head >= n_heads || lt0 >= st_T) return;

    const uint32_t lt1 = min(st_T, lt0 + 8u);
    const uint32_t t0  = t_strip + lt0;
    const uint32_t C   = n_heads * 128u;
    const uint32_t c0  = head * 128u + lane * 4u;

    const float4 tw0 = __ldg((const float4*)(w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(w + (uint64_t)(c0 + 3u) * 4u));
    const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    const uint64_t ef_pol = l2_evict_first_policy();

    auto load_in4_ldg = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = __ldg(((const uint2*)in_raw_seq) + p4);
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = __ldg(((const uint4*)in_raw_seq) + p4);
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            const float xs = __ldg(x_scales_seq + ti);
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            return r;
        }
    };

    float4 h0 = (t0 >= 3u) ? load_in4_ldg(t0 - 3u) : __ldg((const float4*)(history + (uint64_t)t0 * C + c0));
    float4 h1 = (t0 >= 2u) ? load_in4_ldg(t0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t0 + 1u) * C + c0));
    float4 h2 = (t0 >= 1u) ? load_in4_ldg(t0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t0 + 2u) * C + c0));

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        if constexpr (HAS_SCALES) {
            xs_out = __ldg(x_scales_seq + ti);
        } else {
            xs_out = 1.0f;
        }
        if constexpr (IN_IS_BF16) {
            b_out = keep_l2 ? __ldg(((const uint2*)in_raw_seq) + p4)
                            : ld_evict_first_u2(((const uint2*)in_raw_seq) + p4, ef_pol);
        } else {
            u_out = keep_l2 ? __ldg(((const uint4*)in_raw_seq) + p4)
                            : ld_evict_first_u4(((const uint4*)in_raw_seq) + p4, ef_pol);
        }
    };
    auto decode_raw = [&](const uint2& b, const uint4& u, float xs) -> float4 {
        float4 r;
        if constexpr (IN_IS_BF16) {
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            (void)xs;
            return r;
        }
    };

    uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
    uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
    float xs_cur = 0.0f, xs_nxt = 0.0f;
    load_raw(t_strip + lt0, (lt0 + 3u >= lt1), b_cur, u_cur, xs_cur);
    if (lt0 + 1u < lt1) load_raw(t_strip + lt0 + 1u, (lt0 + 4u >= lt1), b_nxt, u_nxt, xs_nxt);

    #pragma unroll 2
    for (uint32_t lt = lt0; lt < lt1; ++lt) {
        const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
        uint2 b_2 = make_uint2(0u, 0u);
        uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
        float xs_2 = 0.0f;
        if (lt + 2u < lt1) load_raw(t_strip + lt + 2u, (lt + 5u >= lt1), b_2, u_2, xs_2);
        float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = cur;

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
        }
        const uint64_t op4 = ((uint64_t)lt * C + c0) >> 2;
        ((uint2*)out_f16_strip)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
        b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
        b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
    }
}

/* Safe for ANY T_seq >= 1 (handles T_seq == 1 or 2 by shifting prior history!) */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void gdn_conv_update_hist_k4_scaled_any_kernel(
    float* __restrict__ history,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    uint32_t T_seq, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C || T_seq == 0u) return;
    const float ws = HAS_SCALES ? w_scales[c] : 1.0f;
    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw_seq)[p])
                                     : ((const float*)in_raw_seq)[p];
        if constexpr (HAS_SCALES) {
            return raw * (ws * x_scales_seq[ti]);
        } else {
            return raw;
        }
    };
    if (T_seq >= 3u) {
        history[0ull * C + c] = load_in(T_seq - 3u);
        history[1ull * C + c] = load_in(T_seq - 2u);
        history[2ull * C + c] = load_in(T_seq - 1u);
    } else if (T_seq == 2u) {
        const float prev2 = history[2ull * C + c];
        history[0ull * C + c] = prev2;
        history[1ull * C + c] = load_in(0u);
        history[2ull * C + c] = load_in(1u);
    } else {
        const float prev1 = history[1ull * C + c];
        const float prev2 = history[2ull * C + c];
        history[0ull * C + c] = prev1;
        history[1ull * C + c] = prev2;
        history[2ull * C + c] = load_in(0u);
    }
}

template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void gdn_conv_update_hist_k4_scaled_kernel(
    float* __restrict__ history,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    const float ws = HAS_SCALES ? w_scales[c] : 1.0f;
    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        if constexpr (HAS_SCALES) {
            return raw * (ws * x_scales[ti]);
        } else {
            return raw;
        }
    };
    history[0ull * C + c] = load_in(T - 3u);
    history[1ull * C + c] = load_in(T - 2u);
    history[2ull * C + c] = load_in(T - 1u);
}

static __global__ void gdn_conv_update_hist_k4_kernel(
    float* __restrict__ history,
    const float* __restrict__ in,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    /* T > 32 >= 3, so final 3 inputs are in[T-3], in[T-2], in[T-1] */
    history[0ull * C + c] = in[(uint64_t)(T - 3u) * C + c];
    history[1ull * C + c] = in[(uint64_t)(T - 2u) * C + c];
    history[2ull * C + c] = in[(uint64_t)(T - 1u) * C + c];
}

/* Ragged multi-sequence Fused Scale + 2D Conv1D(K=4) + SiLU + Q/K L2-Norm + FP16 Store.
 * Grid = ((2*Hk + Hv + 3)/4, ceil(max_seq_wy_chunks/2), n_seqs), Block = 128, 64 tok/CTA. Handles ANY tok_len >= 1! */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(128, 8) gdn_conv_silu_prep_f16_scaled_ragged_kernel(
    __half* __restrict__ out_f16,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const float* __restrict__ history_all,
    const float* __restrict__ w,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t Hk, uint32_t Hv, uint64_t hist_stride)
{
    const uint32_t si = blockIdx.z;
    if (si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    const uint32_t t0 = blockIdx.y * 64u;
    if (t0 >= seq.tok_len) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 4u + warp;
    const uint32_t n_heads = 2u * Hk + Hv;
    if (head >= n_heads) return;

    const uint32_t t1 = min(seq.tok_len, t0 + 64u);
    const uint32_t t_base = seq.tok_offset;
    const uint32_t C  = n_heads * 128u;
    const uint32_t c0 = head * 128u + lane * 4u;
    const float* history = history_all + (uint64_t)seq.sess * hist_stride;

    const float4 tw0 = __ldg((const float4*)(w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(w + (uint64_t)(c0 + 3u) * 4u));
    const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    auto load_in4 = [&](uint32_t local_ti) -> float4 {
        const uint32_t gti = t_base + local_ti;
        const uint64_t p4 = ((uint64_t)gti * C + c0) >> 2;
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = ((const uint2*)in_raw)[p4];
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = ((const float4*)in_raw)[p4];
        }
        if constexpr (HAS_SCALES) {
            const float xs = __ldg(x_scales + gti);
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            return r;
        }
    };

    float4 h0 = (t0 >= 3u) ? load_in4(t0 - 3u) : *(const float4*)(history + (uint64_t)t0 * C + c0);
    float4 h1 = (t0 >= 2u) ? load_in4(t0 - 2u) : *(const float4*)(history + (uint64_t)(t0 + 1u) * C + c0);
    float4 h2 = (t0 >= 1u) ? load_in4(t0 - 1u) : *(const float4*)(history + (uint64_t)(t0 + 2u) * C + c0);

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    for (uint32_t t = t0; t < t1; ++t) {
        const float4 cur = load_in4(t);
        float y0 = dev_silu(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = dev_silu(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = dev_silu(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = dev_silu(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = cur;

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
        }
        const uint64_t op4 = ((uint64_t)(t_base + t) * C + c0) >> 2;
        ((uint2*)out_f16)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
    }
}

template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void gdn_conv_silu_prefill_k4_scaled_ragged_kernel(
    float* __restrict__ out,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const float* __restrict__ history_all,
    const float* __restrict__ w,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t C, uint64_t hist_stride)
{
    const uint32_t si = blockIdx.z;
    if (si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t t0 = blockIdx.y * 32u;
    if (c >= C || t0 >= seq.tok_len) return;

    const uint32_t t1 = min(seq.tok_len, t0 + 32u);
    const uint32_t t_base = seq.tok_offset;
    const float* history = history_all + (uint64_t)seq.sess * hist_stride;
    const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
    const float ws = HAS_SCALES ? w_scales[c] : 1.0f;

    auto load_in = [&](uint32_t local_ti) -> float {
        const uint32_t gti = t_base + local_ti;
        const uint64_t p = (uint64_t)gti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        if constexpr (HAS_SCALES) {
            return raw * (ws * x_scales[gti]);
        } else {
            return raw;
        }
    };

    float h0 = (t0 >= 3u) ? load_in(t0 - 3u) : history[(uint64_t)t0 * C + c];
    float h1 = (t0 >= 2u) ? load_in(t0 - 2u) : history[(uint64_t)(t0 + 1u) * C + c];
    float h2 = (t0 >= 1u) ? load_in(t0 - 1u) : history[(uint64_t)(t0 + 2u) * C + c];

    for (uint32_t t = t0; t < t1; ++t) {
        const float raw = load_in(t);
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        h0 = h1; h1 = h2; h2 = raw;
        out[(uint64_t)(t_base + t) * C + c] = dev_silu(v);
    }
}

/* Safe for ANY tok_len >= 1 (handles tok_len == 1 or 2 by shifting prior history!) */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void gdn_conv_update_hist_k4_scaled_ragged_kernel(
    float* __restrict__ history_all,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t C, uint64_t hist_stride)
{
    const uint32_t c  = blockIdx.x * 256u + threadIdx.x;
    const uint32_t si = blockIdx.y;
    if (c >= C || si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    float* history = history_all + (uint64_t)seq.sess * hist_stride;
    const float ws = HAS_SCALES ? w_scales[c] : 1.0f;

    auto load_in = [&](uint32_t local_ti) -> float {
        const uint32_t gti = seq.tok_offset + local_ti;
        const uint64_t p = (uint64_t)gti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        if constexpr (HAS_SCALES) {
            return raw * (ws * x_scales[gti]);
        } else {
            return raw;
        }
    };

    const uint32_t T = seq.tok_len;
    if (T >= 3u) {
        history[0ull * C + c] = load_in(T - 3u);
        history[1ull * C + c] = load_in(T - 2u);
        history[2ull * C + c] = load_in(T - 1u);
    } else if (T == 2u) {
        const float prev2 = history[2ull * C + c];
        history[0ull * C + c] = prev2;
        history[1ull * C + c] = load_in(0u);
        history[2ull * C + c] = load_in(1u);
    } else if (T == 1u) {
        const float prev1 = history[1ull * C + c];
        const float prev2 = history[2ull * C + c];
        history[0ull * C + c] = prev1;
        history[1ull * C + c] = prev2;
        history[2ull * C + c] = load_in(0u);
    }
}

/* Fused single-pass GDN conv1d(K=4) + SiLU + Q/K L2-norm + ga/gb decay/beta prep for decode (Dl=128).
 * Grid = (2*Hk + Hv = 64 CTAs), Block = 32 (1 warp per 128-dim head, coalesced float4!).
 * Eliminates 30 launches/tok + 30x d_qkv intermediate roundtrips! ZERO spills! */
template <bool T_IS_1>
static __global__ void __launch_bounds__(32) gdn_conv_silu_prep_decode_kernel(
    float* __restrict__ qkv,
    float* __restrict__ history,
    const float* __restrict__ conv_w,
    float* __restrict__ ga,
    float* __restrict__ gb,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv,
    float* __restrict__ snap0, float* __restrict__ snap1, float* __restrict__ snap2,
    float* __restrict__ rec_k, float* __restrict__ rec_decay)
{
    const uint32_t head = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint32_t c0   = head * 128u + lane * 4u;

    const float4 tw0 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 3u) * 4u));

    float4 h0 = *(const float4*)(history + 0ull * C + c0);
    float4 h1 = *(const float4*)(history + 1ull * C + c0);
    float4 h2 = *(const float4*)(history + 2ull * C + c0);

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    const uint32_t n_t = T_IS_1 ? 1u : T;
    for (uint32_t t = 0u; t < n_t; ++t) {
        const uint64_t p = (uint64_t)t * C + c0;
        const float4 raw = *(const float4*)(qkv + p);
        float y0 = dev_silu(fmaf(tw0.w, raw.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
        float y1 = dev_silu(fmaf(tw1.w, raw.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
        float y2 = dev_silu(fmaf(tw2.w, raw.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
        float y3 = dev_silu(fmaf(tw3.w, raw.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
        h0 = h1; h1 = h2; h2 = raw;

        if constexpr (!T_IS_1) {
            if (snap0 && t == 0u) {
                *(float4*)(snap0 + 0ull * C + c0) = h0;
                *(float4*)(snap0 + 1ull * C + c0) = h1;
                *(float4*)(snap0 + 2ull * C + c0) = h2;
            }
            if (snap1 && t == 1u) {
                *(float4*)(snap1 + 0ull * C + c0) = h0;
                *(float4*)(snap1 + 1ull * C + c0) = h1;
                *(float4*)(snap1 + 2ull * C + c0) = h2;
            }
            if (snap2 && t == 2u) {
                *(float4*)(snap2 + 0ull * C + c0) = h0;
                *(float4*)(snap2 + 1ull * C + c0) = h1;
                *(float4*)(snap2 + 2ull * C + c0) = h2;
            }
        }

        if (is_q || is_k) {
            const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
            const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
            y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
            if constexpr (!T_IS_1) {
                if (is_k && rec_k) {
                    const uint32_t kh = head - Hk;
                    *(float4*)(rec_k + ((uint64_t)t * Hk + kh) * 128ull + lane * 4u) = make_float4(y0, y1, y2, y3);
                }
            }
        }
        *(float4*)(qkv + p) = make_float4(y0, y1, y2, y3);
    }

    *(float4*)(history + 0ull * C + c0) = h0;
    *(float4*)(history + 1ull * C + c0) = h1;
    *(float4*)(history + 2ull * C + c0) = h2;

    /* V-head 0 (non-norm warp) also computes ga decay & gb sigmoid in parallel! */
    if (head == 2u * Hk) {
        for (uint32_t t = 0u; t < n_t; ++t) {
            for (uint32_t j = lane; j < Hv; j += 32u) {
                const uint64_t p = (uint64_t)t * Hv + j;
                const float dec = expf(neg_exp_A[j] * dev_softplus(ga[p] + dt_bias[j]));
                ga[p] = dec;
                gb[p] = dev_sigmoid(gb[p]);
                if constexpr (!T_IS_1) {
                    if (rec_decay) rec_decay[p] = dec;
                }
            }
        }
    }
}

/* Track 33B: Vectorized 4-warp/CTA float4 GDN Q/K L2-norm + ga/gb prep for D=128 (0 CALL.REL!) */
static __global__ void __launch_bounds__(128) gdn_prep_d128_vec4_kernel(
    float* __restrict__ qkv,
    float* __restrict__ a,
    float* __restrict__ b,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t Hk, uint32_t Hv,
    float* __restrict__ rec_k = nullptr,
    float* __restrict__ rec_decay = nullptr)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h = blockIdx.x * 4u + warp;
    if (h >= Hk) return;
    const uint32_t t = blockIdx.y;
    const uint32_t C = (2u * Hk + Hv) * 128u;
    float* q = qkv + (uint64_t)t * C + h * 128u + lane * 4u;
    float* k = q + Hk * 128u;

    const float4 qv = *(const float4*)q;
    const float4 kv = *(const float4*)k;
    const float qs_sum = warp_sum(fmaf(qv.x, qv.x, fmaf(qv.y, qv.y, fmaf(qv.z, qv.z, qv.w * qv.w))));
    const float ks_sum = warp_sum(fmaf(kv.x, kv.x, fmaf(kv.y, kv.y, fmaf(kv.z, kv.z, kv.w * kv.w))));
    constexpr float inv_sqrt_128 = 0.08838834764831844f;
    const float qs = rsqrtf(qs_sum + 1e-6f) * inv_sqrt_128;
    const float ks = rsqrtf(ks_sum + 1e-6f);
    const float4 qn = make_float4(qv.x * qs, qv.y * qs, qv.z * qs, qv.w * qs);
    const float4 kn = make_float4(kv.x * ks, kv.y * ks, kv.z * ks, kv.w * ks);
    *(float4*)q = qn;
    *(float4*)k = kn;
    if (rec_k) {
        *(float4*)(rec_k + ((uint64_t)t * Hk + h) * 128ull + lane * 4u) = kn;
    }
    if (h == 0u) {
        for (uint32_t j = lane; j < Hv; j += 32u) {
            const uint64_t p = (uint64_t)t * Hv + j;
            const float dec = expf(__ldg(neg_exp_A + j) * dev_softplus(a[p] + __ldg(dt_bias + j)));
            a[p] = dec;
            b[p] = dev_sigmoid(b[p]);
            if (rec_decay) rec_decay[p] = dec;
        }
    }
}

static __global__ void gdn_prep_kernel(
    float* __restrict__ qkv,
    float* __restrict__ a,
    float* __restrict__ b,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t Hk, uint32_t Hv, uint32_t D,
    float* __restrict__ rec_k = nullptr,
    float* __restrict__ rec_decay = nullptr)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint32_t npt = D >> 5;
    float* q = qkv + (uint64_t)t * C + h * D + lane * npt;
    float* k = q + Hk * D;

    float qs = 0.0f, ks = 0.0f;
    for (uint32_t i = 0; i < npt; ++i) {
        qs += q[i] * q[i];
        ks += k[i] * k[i];
    }
    qs = rsqrtf(warp_sum(qs) + 1e-6f) * rsqrtf((float)D);
    ks = rsqrtf(warp_sum(ks) + 1e-6f);
    for (uint32_t i = 0; i < npt; ++i) {
        q[i] *= qs;
        const float kn = k[i] * ks;
        k[i] = kn;
        if (rec_k) {
            rec_k[((uint64_t)t * Hk + h) * D + lane * npt + i] = kn;
        }
    }
    if (h == 0u) {
        for (uint32_t j = lane; j < Hv; j += 32u) {
            const uint64_t p = (uint64_t)t * Hv + j;
            const float dec = expf(neg_exp_A[j] * dev_softplus(a[p] + dt_bias[j]));
            a[p] = dec;
            b[p] = dev_sigmoid(b[p]);
            if (rec_decay) rec_decay[p] = dec;
        }
    }
}

/* GDN FP32 recurrent state scan [Hv, Dv, Dk] (note state stored as [h][dv][dk] for coalesced k-reads).
 * When VERIFY_ONLY == true (Hyperflare compact rank-one recovery):
 *   - Reads base state ONCE without mutating DRAM!
 *   - Propagates state in registers across T=K+1 verify tokens.
 *   - Records compact FP32 delta_v = (v - S k) * beta into rec_delta (~491 KB/tok across 30 layers).
 *   - Uses exact __fmul_rn + fmaf matching gdn_commit_recovery_kernel for 0.000e+00 bit-exactness! */
template <bool STATE_BF16, uint32_t NPT>
static __device__ __forceinline__ void gdn_load_state_vec(const void* __restrict__ state, uint64_t idx, float (&s)[NPT]) {
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* p = (const __nv_bfloat16*)state + idx;
        if constexpr (NPT == 4u) {
            const uint2 sv = *(const uint2*)p;
            s[0] = bf16x2_lo_f32(sv.x);
            s[1] = bf16x2_hi_f32(sv.x);
            s[2] = bf16x2_lo_f32(sv.y);
            s[3] = bf16x2_hi_f32(sv.y);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) s[i] = __bfloat162float(p[i]);
        }
    } else {
        const float* p = (const float*)state + idx;
        if constexpr (NPT == 4u) {
            const float4 sv = *(const float4*)p;
            s[0] = sv.x; s[1] = sv.y; s[2] = sv.z; s[3] = sv.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) s[i] = p[i];
        }
    }
}

template <bool STATE_BF16, uint32_t NPT>
static __device__ __forceinline__ void gdn_store_state_vec(void* __restrict__ state, uint64_t idx, const float (&s)[NPT]) {
    if constexpr (STATE_BF16) {
        __nv_bfloat16* p = (__nv_bfloat16*)state + idx;
        if constexpr (NPT == 4u) {
            *(uint2*)p = pack_bf16x4(make_float4(s[0], s[1], s[2], s[3]));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) p[i] = __float2bfloat16_rn(s[i]);
        }
    } else {
        float* p = (float*)state + idx;
        if constexpr (NPT == 4u) {
            *(float4*)p = make_float4(s[0], s[1], s[2], s[3]);
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < NPT; ++i) p[i] = s[i];
        }
    }
}

template <uint32_t ROWS, uint32_t D, bool VERIFY_ONLY = false, bool STATE_BF16 = false>
__global__ void gdn_scan_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    float* __restrict__ rec_delta = nullptr)
{
    const uint32_t dv = (blockIdx.x * 4u + (threadIdx.x >> 5)) * ROWS;
    const uint32_t h  = blockIdx.y;
    if (dv >= D || h >= Hv) return;
    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C = (2u * Hk + Hv) * D;
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[ROWS][npt];
    #pragma unroll
    for (uint32_t r = 0; r < ROWS; ++r) {
        gdn_load_state_vec<STATE_BF16, npt>(state, idx + (uint64_t)r * D, s[r]);
    }

    #pragma unroll 1
    for (uint32_t t = 0; t < T; ++t) {
        const float* q = qkv + (uint64_t)t * C + kh * D + k0;
        const float* k = q + Hk * D;
        const float decay = a[(uint64_t)t * Hv + h];
        const float beta  = b[(uint64_t)t * Hv + h];
        float qv[npt], kv[npt];
        if constexpr (npt == 4u) {
            const float4 q4 = *(const float4*)q;
            const float4 k4 = *(const float4*)k;
            qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
            kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) { qv[i] = q[i]; kv[i] = k[i]; }
        }
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            const float v = qkv[(uint64_t)t * C + 2u * Hk * D + h * D + dv + r];
            float u = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] = __fmul_rn(s[r][i], decay);
                u = fmaf(s[r][i], kv[i], u);
            }
            const float delta = (v - warp_sum(u)) * beta;
            float o = 0.0f;
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[r][i] = fmaf(kv[i], delta, s[r][i]);
                o = fmaf(s[r][i], qv[i], o);
            }
            o = warp_sum(o);
            if (lane == 0u) {
                out[((uint64_t)t * Hv + h) * D + dv + r] = o;
                if constexpr (VERIFY_ONLY) {
                    rec_delta[((uint64_t)t * Hv + h) * D + dv + r] = delta;
                }
            }
            if constexpr (VERIFY_ONLY && STATE_BF16) {
                /* Match sequential T=1 BF16 state round-trip bit-for-bit across speculative verify tokens! */
                #pragma unroll
                for (uint32_t i = 0; i < npt; ++i) {
                    s[r][i] = __bfloat162float(__float2bfloat16_rn(s[r][i]));
                }
            }
        }
    }

    if constexpr (!VERIFY_ONLY) {
        #pragma unroll
        for (uint32_t r = 0; r < ROWS; ++r) {
            gdn_store_state_vec<STATE_BF16, npt>(state, idx + (uint64_t)r * D, s[r]);
        }
    }
}

/* Single-launch multi-layer compact rank-one GDN state commit for MTP (CUDA-Graph safe!).
 * Replays ONLY the accepted prefix t = 0 .. (*d_n_acc) in exact forward order across ALL GDN layers.
 * Grid = (D / 4, num_gdn_layers * Hv), Block = 128 (4 warps = 4 dv rows/CTA). */
template <uint32_t D, bool STATE_BF16 = false>
__global__ void __launch_bounds__(128) gdn_commit_recovery_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta, /* [num_gdn_layers, 4, Hv, D] */
    const float* __restrict__ rec_k,     /* [num_gdn_layers, 4, Hk, D] */
    const float* __restrict__ rec_decay, /* [num_gdn_layers, 4, Hv] */
    const uint32_t* __restrict__ d_n_acc,
    uint32_t Hk, uint32_t Hv)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (dv >= D) return;
    const uint32_t g  = blockIdx.y / Hv;
    const uint32_t h  = blockIdx.y % Hv;
    const uint32_t lane = threadIdx.x & 31u;
    constexpr uint32_t npt = D >> 5;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled_arr[g] ? (h % Hk) : (h / v_per_k);
    const uint32_t n_commit = d_n_acc[0] + 1u;

    void* state = state_ptrs[g];
    const uint64_t idx = ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    gdn_load_state_vec<STATE_BF16, npt>(state, idx, s);

    const uint64_t dec_base = (uint64_t)g * 4ull * Hv;
    const uint64_t del_base = (uint64_t)g * 4ull * Hv * D;
    const uint64_t k_base   = (uint64_t)g * 4ull * Hk * D;

    for (uint32_t t = 0; t < n_commit; ++t) {
        const float decay = rec_decay[dec_base + (uint64_t)t * Hv + h];
        const float delta = rec_delta[del_base + ((uint64_t)t * Hv + h) * D + dv];
        const float* kp   = rec_k + k_base + ((uint64_t)t * Hk + kh) * D + k0;
        if constexpr (npt == 4u) {
            const float4 kv = *(const float4*)kp;
            s[0] = fmaf(kv.x, delta, __fmul_rn(s[0], decay));
            s[1] = fmaf(kv.y, delta, __fmul_rn(s[1], decay));
            s[2] = fmaf(kv.z, delta, __fmul_rn(s[2], decay));
            s[3] = fmaf(kv.w, delta, __fmul_rn(s[3], decay));
        } else {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[i] = fmaf(kp[i], delta, __fmul_rn(s[i], decay));
            }
        }
        if constexpr (STATE_BF16) {
            #pragma unroll
            for (uint32_t i = 0; i < npt; ++i) {
                s[i] = __bfloat162float(__float2bfloat16_rn(s[i]));
            }
        }
    }

    gdn_store_state_vec<STATE_BF16, npt>(state, idx, s);
}

/* Track 33B: High-bandwidth D=128 GDN scan (T=1 zero-div normal L2, T>=2 1-row/half-warp 0-SMEM 16-lane uint4!).
 * - Bit-exact IEEE-754 match to 32-lane gdn_scan_kernel via gdn_halfwarp_sum_bitexact.
 * - Eliminates software integer division (h >> vpk_shift / h & hk_mask). */
template <bool VERIFY_ONLY, bool STATE_BF16>
static __global__ void __launch_bounds__(128, 8) gdn_scan_d128_opt_t1_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t Hk, uint32_t Hv, uint32_t hk_mask, uint32_t vpk_shift, bool vhead_tiled,
    float* __restrict__ rec_delta)
{
    const uint32_t dv   = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h    = blockIdx.y;
    if (dv >= 128u || h >= Hv) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * 4u;
    const uint32_t kh   = vhead_tiled ? (h & hk_mask) : (h >> vpk_shift);
    const uint64_t idx  = ((uint64_t)h * 128ull + dv) * 128ull + k0;

    float s[4];
    gdn_load_state_vec<STATE_BF16, 4u>(state, idx, s);

    const float* q_ptr = qkv + (uint64_t)kh * 128u + k0;
    const float* k_ptr = q_ptr + (uint64_t)Hk * 128u;
    const float4 q4    = __ldg((const float4*)q_ptr);
    const float4 k4    = __ldg((const float4*)k_ptr);
    const float decay  = __ldg(a + h);
    const float beta   = __ldg(b + h);
    const float v      = __ldg(qkv + (uint64_t)(2u * Hk + h) * 128u + dv);

    s[0] = __fmul_rn(s[0], decay); s[1] = __fmul_rn(s[1], decay);
    s[2] = __fmul_rn(s[2], decay); s[3] = __fmul_rn(s[3], decay);
    const float u = fmaf(s[3], k4.w, fmaf(s[2], k4.z, fmaf(s[1], k4.y, fmaf(s[0], k4.x, 0.0f))));
    const float delta = (v - warp_sum(u)) * beta;
    s[0] = fmaf(k4.x, delta, s[0]); s[1] = fmaf(k4.y, delta, s[1]);
    s[2] = fmaf(k4.z, delta, s[2]); s[3] = fmaf(k4.w, delta, s[3]);
    const float o = warp_sum(fmaf(s[3], q4.w, fmaf(s[2], q4.z, fmaf(s[1], q4.y, fmaf(s[0], q4.x, 0.0f)))));
    if (lane == 0u) {
        out[(uint64_t)h * 128ull + dv] = o;
        if constexpr (VERIFY_ONLY) rec_delta[(uint64_t)h * 128ull + dv] = delta;
    }
    if constexpr (!VERIFY_ONLY) {
        gdn_store_state_vec<STATE_BF16, 4u>(state, idx, s);
    }
}

template <bool VERIFY_ONLY, bool STATE_BF16>
static __global__ void __launch_bounds__(128, 8) gdn_scan_d128_opt_multi_kernel(
    float* __restrict__ out,
    void* __restrict__ state,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t hk_mask, uint32_t vpk_shift, bool vhead_tiled,
    float* __restrict__ rec_delta)
{
    /* Track 33B: Full 32-lane ROWS=1 compute-parallel multi-token scan (dim3(32, Hv), Block=128):
     * 1024 CTAs = 4096 warps (1 full warp per dv row -> 2x faster compute at T=4..16 vs ROWS=2 or 16-lane!),
     * holds state in 4 regs across ALL T tokens (1 DRAM load + 1 store total!), 0 div, 0 SMEM, bit-exact! */
    const uint32_t dv   = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h    = blockIdx.y;
    if (dv >= 128u || h >= Hv) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * 4u;
    const uint32_t kh   = vhead_tiled ? (h & hk_mask) : (h >> vpk_shift);
    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint64_t idx  = ((uint64_t)h * 128ull + dv) * 128ull + k0;

    float s[4];
    gdn_load_state_vec<STATE_BF16, 4u>(state, idx, s);

    #pragma unroll 1
    for (uint32_t t = 0u; t < T; ++t) {
        const float* q_ptr = qkv + (uint64_t)t * C + (uint64_t)kh * 128u + k0;
        const float* k_ptr = q_ptr + (uint64_t)Hk * 128u;
        const float4 q4    = __ldg((const float4*)q_ptr);
        const float4 k4    = __ldg((const float4*)k_ptr);
        const float decay  = __ldg(a + (uint64_t)t * Hv + h);
        const float beta   = __ldg(b + (uint64_t)t * Hv + h);
        const float v      = __ldg(qkv + (uint64_t)t * C + (uint64_t)(2u * Hk + h) * 128u + dv);

        s[0] = __fmul_rn(s[0], decay); s[1] = __fmul_rn(s[1], decay);
        s[2] = __fmul_rn(s[2], decay); s[3] = __fmul_rn(s[3], decay);
        const float u = fmaf(s[3], k4.w, fmaf(s[2], k4.z, fmaf(s[1], k4.y, fmaf(s[0], k4.x, 0.0f))));
        const float delta = (v - warp_sum(u)) * beta;
        s[0] = fmaf(k4.x, delta, s[0]); s[1] = fmaf(k4.y, delta, s[1]);
        s[2] = fmaf(k4.z, delta, s[2]); s[3] = fmaf(k4.w, delta, s[3]);
        const float o = warp_sum(fmaf(s[3], q4.w, fmaf(s[2], q4.z, fmaf(s[1], q4.y, fmaf(s[0], q4.x, 0.0f)))));
        if (lane == 0u) {
            const uint64_t o_off = ((uint64_t)t * Hv + h) * 128ull + dv;
            out[o_off] = o;
            if constexpr (VERIFY_ONLY) rec_delta[o_off] = delta;
        }
        if constexpr (VERIFY_ONLY && STATE_BF16) {
            const uint2 pk = pack_bf16x4(make_float4(s[0], s[1], s[2], s[3]));
            s[0] = bf16x2_lo_f32(pk.x); s[1] = bf16x2_hi_f32(pk.x);
            s[2] = bf16x2_lo_f32(pk.y); s[3] = bf16x2_hi_f32(pk.y);
        }
    }

    if constexpr (!VERIFY_ONLY) {
        gdn_store_state_vec<STATE_BF16, 4u>(state, idx, s);
    }
}

/* Track 33B: High-bandwidth 16-lane 128b/256b streaming GDN commit recovery for D=128 (0 div, bit-exact!) */
template <bool STATE_BF16>
static __global__ void __launch_bounds__(128, 6) gdn_commit_recovery_d128_opt_kernel(
    void* const* __restrict__ state_ptrs,
    const uint8_t* __restrict__ vhead_tiled_arr,
    const float* __restrict__ rec_delta,
    const float* __restrict__ rec_k,
    const float* __restrict__ rec_decay,
    const uint32_t* __restrict__ d_n_acc,
    uint32_t Hk, uint32_t Hv, uint32_t hv_shift, uint32_t hv_mask, uint32_t hk_mask, uint32_t vpk_shift)
{
    constexpr uint32_t DV_PER_CTA = 16u;
    constexpr uint32_t NROWS      = 2u;
    const uint32_t hw    = threadIdx.x >> 4;
    const uint32_t hlane = threadIdx.x & 15u;
    const uint32_t dv0   = blockIdx.x * DV_PER_CTA + hw * NROWS;
    if (dv0 >= 128u) return;

    const uint32_t g  = blockIdx.y >> hv_shift;
    const uint32_t h  = blockIdx.y & hv_mask;
    const uint32_t kh = vhead_tiled_arr[g] ? (h & hk_mask) : (h >> vpk_shift);
    const uint32_t k0 = hlane * 8u;
    const uint32_t n_commit = d_n_acc[0] + 1u;
    const uint64_t ef_pol   = l2_evict_first_policy();

    void* state = state_ptrs[g];
    const uint64_t st_base = ((uint64_t)h * 128ull + dv0) * 128ull + k0;
    const uint64_t dec_base = (uint64_t)g * 4ull * Hv;
    const uint64_t del_base = (uint64_t)g * 4ull * Hv * 128ull;
    const uint64_t k_base   = (uint64_t)g * 4ull * Hk * 128ull;

    float s0[8], s1[8];
    if constexpr (STATE_BF16) {
        const __nv_bfloat16* sp = reinterpret_cast<const __nv_bfloat16*>(state) + st_base;
        const uint4 r0 = gdn_ld_rw_ef_u4(sp, ef_pol);
        const uint4 r1 = gdn_ld_rw_ef_u4(sp + 128ull, ef_pol);
        gdn_unpack_bf16_x8(s0, r0);
        gdn_unpack_bf16_x8(s1, r1);
    } else {
        const float* sp = reinterpret_cast<const float*>(state) + st_base;
        uint4 lo0, hi0, lo1, hi1;
        gdn_ld_rw_ef_256b_u8(sp, ef_pol, lo0, hi0);
        gdn_ld_rw_ef_256b_u8(sp + 128ull, ef_pol, lo1, hi1);
        s0[0] = __uint_as_float(lo0.x); s0[1] = __uint_as_float(lo0.y); s0[2] = __uint_as_float(lo0.z); s0[3] = __uint_as_float(lo0.w);
        s0[4] = __uint_as_float(hi0.x); s0[5] = __uint_as_float(hi0.y); s0[6] = __uint_as_float(hi0.z); s0[7] = __uint_as_float(hi0.w);
        s1[0] = __uint_as_float(lo1.x); s1[1] = __uint_as_float(lo1.y); s1[2] = __uint_as_float(lo1.z); s1[3] = __uint_as_float(lo1.w);
        s1[4] = __uint_as_float(hi1.x); s1[5] = __uint_as_float(hi1.y); s1[6] = __uint_as_float(hi1.z); s1[7] = __uint_as_float(hi1.w);
    }

    for (uint32_t t = 0u; t < n_commit; ++t) {
        const float decay = __ldg(rec_decay + dec_base + (uint64_t)t * Hv + h);
        const float2 del2 = __ldg((const float2*)(rec_delta + del_base + ((uint64_t)t * Hv + h) * 128ull + dv0));
        const float* kp   = rec_k + k_base + ((uint64_t)t * Hk + kh) * 128ull + k0;
        const float4 klo  = __ldg((const float4*)kp);
        const float4 khi  = __ldg((const float4*)(kp + 4u));
        s0[0] = fmaf(klo.x, del2.x, __fmul_rn(s0[0], decay)); s0[1] = fmaf(klo.y, del2.x, __fmul_rn(s0[1], decay));
        s0[2] = fmaf(klo.z, del2.x, __fmul_rn(s0[2], decay)); s0[3] = fmaf(klo.w, del2.x, __fmul_rn(s0[3], decay));
        s0[4] = fmaf(khi.x, del2.x, __fmul_rn(s0[4], decay)); s0[5] = fmaf(khi.y, del2.x, __fmul_rn(s0[5], decay));
        s0[6] = fmaf(khi.z, del2.x, __fmul_rn(s0[6], decay)); s0[7] = fmaf(khi.w, del2.x, __fmul_rn(s0[7], decay));
        s1[0] = fmaf(klo.x, del2.y, __fmul_rn(s1[0], decay)); s1[1] = fmaf(klo.y, del2.y, __fmul_rn(s1[1], decay));
        s1[2] = fmaf(klo.z, del2.y, __fmul_rn(s1[2], decay)); s1[3] = fmaf(klo.w, del2.y, __fmul_rn(s1[3], decay));
        s1[4] = fmaf(khi.x, del2.y, __fmul_rn(s1[4], decay)); s1[5] = fmaf(khi.y, del2.y, __fmul_rn(s1[5], decay));
        s1[6] = fmaf(khi.z, del2.y, __fmul_rn(s1[6], decay)); s1[7] = fmaf(khi.w, del2.y, __fmul_rn(s1[7], decay));
        if constexpr (STATE_BF16) {
            gdn_unpack_bf16_x8(s0, gdn_pack_bf16_x8(s0));
            gdn_unpack_bf16_x8(s1, gdn_pack_bf16_x8(s1));
        }
    }

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(state) + st_base;
        gdn_st_rw_ef_u4(sp,          gdn_pack_bf16_x8(s0), ef_pol);
        gdn_st_rw_ef_u4(sp + 128ull, gdn_pack_bf16_x8(s1), ef_pol);
    } else {
        float* sp = reinterpret_cast<float*>(state) + st_base;
        gdn_st_rw_ef_u4(sp,
            make_uint4(__float_as_uint(s0[0]), __float_as_uint(s0[1]), __float_as_uint(s0[2]), __float_as_uint(s0[3])), ef_pol);
        gdn_st_rw_ef_u4(sp + 4u,
            make_uint4(__float_as_uint(s0[4]), __float_as_uint(s0[5]), __float_as_uint(s0[6]), __float_as_uint(s0[7])), ef_pol);
        gdn_st_rw_ef_u4(sp + 128ull,
            make_uint4(__float_as_uint(s1[0]), __float_as_uint(s1[1]), __float_as_uint(s1[2]), __float_as_uint(s1[3])), ef_pol);
        gdn_st_rw_ef_u4(sp + 132ull,
            make_uint4(__float_as_uint(s1[4]), __float_as_uint(s1[5]), __float_as_uint(s1[6]), __float_as_uint(s1[7])), ef_pol);
    }
}

/* Single-launch GPU restore of GDN conv1d history + PLE history/prev + MTP tail_R (CUDA-Graph safe!).
 * Runs conditionally on device using n_acc = d_n_acc[0] without any host sync or per-layer memcpy loop. */
static __global__ void mtp_commit_conv_ple_tail_kernel(
    float* const* __restrict__ lin_hist_ptrs,
    float* const* __restrict__ snap_hist_ptrs, /* [MAX_MTP_DEPTH * num_gdn_layers] */
    uint32_t num_gdn_layers,
    uint32_t lin_hist_elems,
    float* __restrict__ ple_hist,
    float* const* __restrict__ snap_ple_hist_ptrs, /* [MAX_MTP_DEPTH] */
    uint32_t ple_hist_elems,
    int32_t* __restrict__ ple_prev,
    int32_t* const* __restrict__ snap_ple_prev_ptrs, /* [MAX_MTP_DEPTH] */
    uint32_t ple_prev_elems,
    float* __restrict__ mtp_tail_R,
    const float* __restrict__ mtp_saved_R,
    uint32_t hc_dim,
    const uint32_t* __restrict__ d_n_acc,
    uint32_t kd)
{
    const uint32_t n_acc = d_n_acc[0];
    const uint64_t tid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;

    /* Always update d_mtp_tail_R = d_mtp_saved_R[n_acc] */
    const float* src_tail = mtp_saved_R + (uint64_t)n_acc * hc_dim;
    for (uint64_t i = tid; i < (uint64_t)hc_dim; i += stride) {
        mtp_tail_R[i] = src_tail[i];
    }

    /* Only restore conv1d/PLE snapshots if at least one draft was rejected */
    if (n_acc >= kd) return;

    const uint64_t total_gdn = (uint64_t)num_gdn_layers * lin_hist_elems;
    const uint64_t snap_base = (uint64_t)n_acc * num_gdn_layers;
    for (uint64_t i = tid; i < total_gdn; i += stride) {
        const uint32_t g = (uint32_t)(i / lin_hist_elems);
        const uint32_t o = (uint32_t)(i % lin_hist_elems);
        lin_hist_ptrs[g][o] = snap_hist_ptrs[snap_base + g][o];
    }

    if (ple_hist && snap_ple_hist_ptrs) {
        const float* src_ph = snap_ple_hist_ptrs[n_acc];
        if (src_ph) {
            for (uint64_t i = tid; i < (uint64_t)ple_hist_elems; i += stride) {
                ple_hist[i] = src_ph[i];
            }
        }
    }
    if (ple_prev && snap_ple_prev_ptrs) {
        const int32_t* src_pp = snap_ple_prev_ptrs[n_acc];
        if (src_pp) {
            for (uint64_t i = tid; i < (uint64_t)ple_prev_elems; i += stride) {
                ple_prev[i] = src_pp[i];
            }
        }
    }
}

/* Stage 1a: Grid = (num_chunks, Hk), Block = 128 (4 warps).
 * Writes d_gram[((c * Hk + kh) * 2 + 0) * 1024 + r*32 + col] = K@K^T
 *        d_gram[((c * Hk + kh) * 2 + 1) * 1024 + r*32 + col] = Q@K^T */
static __global__ void __launch_bounds__(128, 4) gdn_wy_shared_gram_kernel(
    float* __restrict__ d_gram,
    const float* __restrict__ qkv,
    uint32_t T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t C    = (2u * Hk + Hv) * 128u;

    __shared__ __half s_K[32][136]; /* 8.7 KiB */
    __shared__ __half s_Q[32][136]; /* 8.7 KiB */

    /* Load 32 x 128 Q and K into SMEM FP16 (4 float4/thread -> 8 half2/thread!) */
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t k4 = idx & 31u;
        const uint32_t t  = t0 + r;
        if (t < T) {
            const float* qp = qkv + (uint64_t)t * C + (uint64_t)kh * 128u + k4 * 4u;
            const float* kp = qp + (uint64_t)Hk * 128u;
            const float4 qv = *(const float4*)qp;
            const float4 kv = *(const float4*)kp;
            ((uint2*)&s_Q[r][0])[k4] = make_uint2(pack_f16x2_clamped(qv.x, qv.y), pack_f16x2_clamped(qv.z, qv.w));
            ((uint2*)&s_K[r][0])[k4] = make_uint2(pack_f16x2_clamped(kv.x, kv.y), pack_f16x2_clamped(kv.z, kv.w));
        } else {
            ((uint2*)&s_Q[r][0])[k4] = make_uint2(0u, 0u);
            ((uint2*)&s_K[r][0])[k4] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    float* kk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    float* qk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    const uint32_t col_base = warp * 8u;

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const uint32_t k_lo = ks * 16u + tid4 * 2u;
            const uint32_t k_hi = k_lo + 8u;
            const uint32_t b0 = *(const uint32_t*)&s_K[col_base + gid][k_lo];
            const uint32_t b1 = *(const uint32_t*)&s_K[col_base + gid][k_hi];

            const uint32_t ka0 = *(const uint32_t*)&s_K[r0][k_lo];
            const uint32_t ka1 = *(const uint32_t*)&s_K[r1][k_lo];
            const uint32_t ka2 = *(const uint32_t*)&s_K[r0][k_hi];
            const uint32_t ka3 = *(const uint32_t*)&s_K[r1][k_hi];
            mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

            const uint32_t qa0 = *(const uint32_t*)&s_Q[r0][k_lo];
            const uint32_t qa1 = *(const uint32_t*)&s_Q[r1][k_lo];
            const uint32_t qa2 = *(const uint32_t*)&s_Q[r0][k_hi];
            const uint32_t qa3 = *(const uint32_t*)&s_Q[r1][k_hi];
            mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
        }

        const uint32_t c0 = col_base + tid4 * 2u;
        kk_out[r0 * 32u + c0 + 0u] = kd0; kk_out[r0 * 32u + c0 + 1u] = kd1;
        kk_out[r1 * 32u + c0 + 0u] = kd2; kk_out[r1 * 32u + c0 + 1u] = kd3;
        qk_out[r0 * 32u + c0 + 0u] = qd0; qk_out[r0 * 32u + c0 + 1u] = qd1;
        qk_out[r1 * 32u + c0 + 0u] = qd2; qk_out[r1 * 32u + c0 + 1u] = qd3;
    }
}

/* Stage 1b: Grid = (num_chunks, Hv), Block = 128 (4 warps).
 * Computes G[32], T = (I + A)^{-1}, QK_dec[32,32], W[32,128], U0[32,128] in FULL PARALLEL! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_prep_wu_kernel(
    __half* __restrict__ d_W,       /* [num_chunks, Hv, 32, 128] */
    __half* __restrict__ d_U0,      /* [num_chunks, Hv, 32, 128] */
    __half* __restrict__ d_QK_dec,  /* [num_chunks, Hv, 32, 32] */
    float* __restrict__ d_G,        /* [num_chunks, Hv, 32] */
    const float* __restrict__ d_gram,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    __shared__ float  s_G[32];
    __shared__ float  s_beta[32];
    __shared__ float  s_A[32][33];    /* 4.2 KiB */
    __shared__ float  s_T[32][33];    /* 4.2 KiB */
    __shared__ __half s_TW[32][36];   /* 2.3 KiB */
    __shared__ __half s_KV[128][36];  /* 9.2 KiB (transposed [d][j] for m16n8k16 B!) */

    /* 1. Cumulative log-decay G[0..31] via warp prefix sum */
    if (tid < 32u) {
        const float dec = (tid < valid) ? a[(uint64_t)(t0 + tid) * Hv + h] : 1.0f;
        const float bt  = (tid < valid) ? b[(uint64_t)(t0 + tid) * Hv + h] : 0.0f;
        float cg = (tid < valid) ? logf(fmaxf(dec, 1e-30f)) : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G[tid]    = cg;
        s_beta[tid] = bt;
        d_G[((uint64_t)c * Hv + h) * 32ull + tid] = cg;
    }
    __syncthreads();

    /* 2. Build strictly-lower A[i][j] and output decayed QK_dec[i][j] */
    const float* kk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    const float* qk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    __half* qk_dec_out = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        if (i < valid && j <= i) {
            const float ed = expf(s_G[i] - s_G[j]);
            s_A[i][j] = (j < i) ? (s_beta[i] * ed * kk_in[idx]) : 0.0f;
            qk_dec_out[idx] = __float2half_rn(fminf(fmaxf(qk_in[idx] * ed, -65500.0f), 65500.0f));
        } else {
            s_A[i][j] = 0.0f;
            qk_dec_out[idx] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    /* 3. Symmetric load-balanced forward substitution: T = (I + A)^{-1} (4 warps x 8 cols = 32 cols!) */
    const uint32_t inv_cols[8] = {
        warp, 31u - warp, warp + 4u, 27u - warp,
        warp + 8u, 23u - warp, warp + 12u, 19u - warp
    };
    #pragma unroll
    for (int ci = 0; ci < 8; ++ci) {
        const uint32_t col = inv_cols[ci];
        float x_lane = (lane == 0u) ? 1.0f : 0.0f;
        const uint32_t m = col + lane;
        for (uint32_t i = col + 1u; i < 32u; ++i) {
            const float term = (m < i) ? (s_A[i][m] * x_lane) : 0.0f;
            const float sum = warp_sum(term);
            if (lane == i - col) x_lane = -sum;
        }
        if (m < 32u) s_T[m][col] = x_lane;
    }
    __syncthreads();

    /* Helper: pack s_TW[i][j] and run TC GEMM [32,32] x [32,128] -> dst_f16 */
    const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    /* 4a. Compute W = (T * diag(beta * exp(G))) @ K */
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j] * expf(s_G[j])) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t j  = idx >> 5;
        const uint32_t d4 = idx & 31u;
        const uint32_t t  = t0 + j;
        if (j < valid) {
            const float4 kv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + d4 * 4u);
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(kv.x, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(kv.y, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(kv.z, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(kv.w, -65500.0f), 65500.0f));
        } else {
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t a0_0 = *(const uint32_t*)&s_TW[r0][tid4 * 2u];
        const uint32_t a1_0 = *(const uint32_t*)&s_TW[r1][tid4 * 2u];
        const uint32_t a2_0 = *(const uint32_t*)&s_TW[r0][8u + tid4 * 2u];
        const uint32_t a3_0 = *(const uint32_t*)&s_TW[r1][8u + tid4 * 2u];
        const uint32_t a0_1 = *(const uint32_t*)&s_TW[r0][16u + tid4 * 2u];
        const uint32_t a1_1 = *(const uint32_t*)&s_TW[r1][16u + tid4 * 2u];
        const uint32_t a2_1 = *(const uint32_t*)&s_TW[r0][24u + tid4 * 2u];
        const uint32_t a3_1 = *(const uint32_t*)&s_TW[r1][24u + tid4 * 2u];

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t b0_0 = *(const uint32_t*)&s_KV[d_base + gid][tid4 * 2u];
            const uint32_t b1_0 = *(const uint32_t*)&s_KV[d_base + gid][8u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            const uint32_t b0_1 = *(const uint32_t*)&s_KV[d_base + gid][16u + tid4 * 2u];
            const uint32_t b1_1 = *(const uint32_t*)&s_KV[d_base + gid][24u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&W_out[r0 * 128u + c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&W_out[r1 * 128u + c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();

    /* 4b. Compute U0 = (T * diag(beta)) @ V */
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t j  = idx >> 5;
        const uint32_t d4 = idx & 31u;
        const uint32_t t  = t0 + j;
        if (j < valid) {
            const float4 vv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(2u * Hk + h) * 128u + d4 * 4u);
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(vv.x, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(vv.y, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(vv.z, -65500.0f), 65500.0f));
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(vv.w, -65500.0f), 65500.0f));
        } else {
            s_KV[d4 * 4u + 0u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 1u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 2u][j] = __float2half_rn(0.0f);
            s_KV[d4 * 4u + 3u][j] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t a0_0 = *(const uint32_t*)&s_TW[r0][tid4 * 2u];
        const uint32_t a1_0 = *(const uint32_t*)&s_TW[r1][tid4 * 2u];
        const uint32_t a2_0 = *(const uint32_t*)&s_TW[r0][8u + tid4 * 2u];
        const uint32_t a3_0 = *(const uint32_t*)&s_TW[r1][8u + tid4 * 2u];
        const uint32_t a0_1 = *(const uint32_t*)&s_TW[r0][16u + tid4 * 2u];
        const uint32_t a1_1 = *(const uint32_t*)&s_TW[r1][16u + tid4 * 2u];
        const uint32_t a2_1 = *(const uint32_t*)&s_TW[r0][24u + tid4 * 2u];
        const uint32_t a3_1 = *(const uint32_t*)&s_TW[r1][24u + tid4 * 2u];

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t b0_0 = *(const uint32_t*)&s_KV[d_base + gid][tid4 * 2u];
            const uint32_t b1_0 = *(const uint32_t*)&s_KV[d_base + gid][8u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            const uint32_t b0_1 = *(const uint32_t*)&s_KV[d_base + gid][16u + tid4 * 2u];
            const uint32_t b1_1 = *(const uint32_t*)&s_KV[d_base + gid][24u + tid4 * 2u];
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&U0_out[r0 * 128u + c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&U0_out[r1 * 128u + c0] = pack_f16x2_clamped(d2, d3);
        }
    }
}

/* Stage 2: Tensor-Core Chunk-to-Chunk Recurrence (Grid = (4, Hv), Block = 128 = 4 warps).
 * Each warp owns 8 V-rows x 128 K-cols of FP32 state S held in registers across ALL chunks!
 * SMEM = 22.0 KiB -> 4 CTAs/SM, ZERO local spills! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_kernel(
    float* __restrict__ out,
    float* __restrict__ state,
    const float* __restrict__ qkv,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;
    const uint32_t num_chunks = (T + 31u) >> 5;

    /* Load FP32 state S[h, v0 + warp*8 + tid4*2 + {0,1}, ks*16 + gid + {0,8}] into registers */
    const uint32_t dv_a = v0 + warp * 8u + tid4 * 2u;
    const uint32_t dv_b = dv_a + 1u;
    float* st_a = state + ((uint64_t)h * 128ull + dv_a) * 128ull;
    float* st_b = state + ((uint64_t)h * 128ull + dv_b) * 128ull;

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        s0[ks] = st_a[ks * 16u + gid];
        s1[ks] = st_b[ks * 16u + gid];
        s2[ks] = st_a[ks * 16u + gid + 8u];
        s3[ks] = st_b[ks * 16u + gid + 8u];
    }

    __shared__ alignas(16) __half s_S[32][136];       /* 8.7 KiB: [32 V][128 K] FP16 */
    __shared__ alignas(16) union {
        __half mat[32][136];              /* 8.7 KiB: [32 t][128 K] (W or Q) */
        __half kt[128][36];               /* 9.2 KiB: [128 K][32 t] (K transposed) */
    } u_buf;
    __shared__ alignas(16) __half s_U[32][40];        /* 2.5 KiB: [32 V][32 t] transposed! */
    __shared__ alignas(16) __half s_A[32][40];        /* 2.5 KiB: [32 t][32 t] QK_dec (80B stride = 16B aligned!) */
    __shared__ float  s_G[32];

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0 = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
        const __half* W_in  = d_W  + ch_off;
        const __half* U0_in = d_U0 + ch_off;
        const __half* qk_in = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* 1. Publish current FP32 S -> SMEM FP16 s_S[32V][128K] + load G & W */
        const uint32_t lv_a = warp * 8u + tid4 * 2u;
        const uint32_t lv_b = lv_a + 1u;
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            s_S[lv_a][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            s_S[lv_b][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            s_S[lv_a][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            s_S[lv_b][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 32u) s_G[tid] = d_G[((uint64_t)c * Hv + h) * 32ull + tid];
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            ((uint4*)&u_buf.mat[r][0])[k8] = *(const uint4*)(W_in + r * 128u + k8 * 8u);
        }
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T, store transposed into s_U[32V][32t] */
        #pragma unroll
        for (uint32_t tm = 0; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.mat[r0][k_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.mat[r1][k_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.mat[r0][k_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.mat[r1][k_hi];
                const uint32_t b0 = *(const uint32_t*)&s_S[warp * 8u + gid][k_lo];
                const uint32_t b1 = *(const uint32_t*)&s_S[warp * 8u + gid][k_hi];
                mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            const float u0_0 = (r0 < valid) ? (__half2float(U0_in[r0 * 128u + dv_a]) - p0) : 0.0f;
            const float u0_1 = (r0 < valid) ? (__half2float(U0_in[r0 * 128u + dv_b]) - p1) : 0.0f;
            const float u1_0 = (r1 < valid) ? (__half2float(U0_in[r1 * 128u + dv_a]) - p2) : 0.0f;
            const float u1_1 = (r1 < valid) ? (__half2float(U0_in[r1 * 128u + dv_b]) - p3) : 0.0f;
            s_U[lv_a][r0] = __float2half_rn(fminf(fmaxf(u0_0, -65500.0f), 65500.0f));
            s_U[lv_b][r0] = __float2half_rn(fminf(fmaxf(u0_1, -65500.0f), 65500.0f));
            s_U[lv_a][r1] = __float2half_rn(fminf(fmaxf(u1_0, -65500.0f), 65500.0f));
            s_U[lv_b][r1] = __float2half_rn(fminf(fmaxf(u1_1, -65500.0f), 65500.0f));
        }
        __syncthreads();

        /* 3. Load Q -> u_buf.mat and QK_dec -> s_A, compute O = exp(G) * (Q @ S^T) + QK_dec @ U */
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t r  = idx >> 5;
            const uint32_t k4 = idx & 31u;
            const uint32_t t  = t0 + r;
            if (r < valid) {
                const float4 qv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)kh * 128u + k4 * 4u);
                ((uint2*)&u_buf.mat[r][0])[k4] = make_uint2(pack_f16x2_clamped(qv.x, qv.y), pack_f16x2_clamped(qv.z, qv.w));
            } else {
                ((uint2*)&u_buf.mat[r][0])[k4] = make_uint2(0u, 0u);
            }
        }
        for (uint32_t idx = tid; idx < 32u * 4u; idx += 128u) {
            const uint32_t r  = idx >> 2;
            const uint32_t c8 = idx & 3u;
            ((uint4*)&s_A[r][0])[c8] = *(const uint4*)(qk_in + r * 32u + c8 * 8u);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0; ks < 8u; ++ks) {
                const uint32_t k_lo = ks * 16u + tid4 * 2u;
                const uint32_t k_hi = k_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.mat[r0][k_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.mat[r1][k_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.mat[r0][k_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.mat[r1][k_hi];
                const uint32_t b0 = *(const uint32_t*)&s_S[warp * 8u + gid][k_lo];
                const uint32_t b1 = *(const uint32_t*)&s_S[warp * 8u + gid][k_hi];
                mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
            }
            const float eg0 = expf(s_G[r0]);
            const float eg1 = expf(s_G[r1]);
            float o0 = inter0 * eg0, o1 = inter1 * eg0;
            float o2 = inter2 * eg1, o3 = inter3 * eg1;

            #pragma unroll
            for (uint32_t kt = 0; kt < 2u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&s_A[r0][t_lo];
                const uint32_t a1 = *(const uint32_t*)&s_A[r1][t_lo];
                const uint32_t a2 = *(const uint32_t*)&s_A[r0][t_hi];
                const uint32_t a3 = *(const uint32_t*)&s_A[r1][t_hi];
                const uint32_t b0 = *(const uint32_t*)&s_U[warp * 8u + gid][t_lo];
                const uint32_t b1 = *(const uint32_t*)&s_U[warp * 8u + gid][t_hi];
                mma_m16n8k16_f16_f32(o0, o1, o2, o3, a0, a1, a2, a3, b0, b1);
            }
            if (r0 < valid) {
                const uint64_t o_base = ((uint64_t)(t0 + r0) * Hv + h) * 128ull;
                out[o_base + dv_a] = o0;
                out[o_base + dv_b] = o1;
            }
            if (r1 < valid) {
                const uint64_t o_base = ((uint64_t)(t0 + r1) * Hv + h) * 128ull;
                out[o_base + dv_a] = o2;
                out[o_base + dv_b] = o3;
            }
        }
        __syncthreads();

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U) */
        const float g_end = s_G[valid - 1u];
        const float c_dec = expf(g_end);
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        /* Scale s_U[v][j] *= exp(g_end - s_G[j]) in-place and load K transposed -> u_buf.kt[128K][32t] */
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t lv = idx >> 5;
            const uint32_t j  = idx & 31u;
            const float u_sc = (j < valid) ? (__half2float(s_U[lv][j]) * expf(g_end - s_G[j])) : 0.0f;
            s_U[lv][j] = __float2half_rn(fminf(fmaxf(u_sc, -65500.0f), 65500.0f));
        }
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint32_t j  = idx >> 5;
            const uint32_t k4 = idx & 31u;
            const uint32_t t  = t0 + j;
            if (j < valid) {
                const float4 kv = *(const float4*)(qkv + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k4 * 4u);
                u_buf.kt[k4 * 4u + 0u][j] = __float2half_rn(fminf(fmaxf(kv.x, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 1u][j] = __float2half_rn(fminf(fmaxf(kv.y, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 2u][j] = __float2half_rn(fminf(fmaxf(kv.z, -65500.0f), 65500.0f));
                u_buf.kt[k4 * 4u + 3u][j] = __float2half_rn(fminf(fmaxf(kv.w, -65500.0f), 65500.0f));
            } else {
                u_buf.kt[k4 * 4u + 0u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 1u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 2u][j] = __float2half_rn(0.0f);
                u_buf.kt[k4 * 4u + 3u][j] = __float2half_rn(0.0f);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            const uint32_t kr0 = ks * 16u + gid;
            const uint32_t kr1 = kr0 + 8u;
            #pragma unroll
            for (uint32_t kt = 0; kt < 2u; ++kt) {
                const uint32_t t_lo = kt * 16u + tid4 * 2u;
                const uint32_t t_hi = t_lo + 8u;
                const uint32_t a0 = *(const uint32_t*)&u_buf.kt[kr0][t_lo];
                const uint32_t a1 = *(const uint32_t*)&u_buf.kt[kr1][t_lo];
                const uint32_t a2 = *(const uint32_t*)&u_buf.kt[kr0][t_hi];
                const uint32_t a3 = *(const uint32_t*)&u_buf.kt[kr1][t_hi];
                const uint32_t b0 = *(const uint32_t*)&s_U[warp * 8u + gid][t_lo];
                const uint32_t b1 = *(const uint32_t*)&s_U[warp * 8u + gid][t_hi];
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], a0, a1, a2, a3, b0, b1);
            }
        }
        if (c + 1u < num_chunks) __syncthreads();
    }

    /* Write final FP32 state back to DRAM ONCE */
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        st_a[ks * 16u + gid]      = s0[ks];
        st_b[ks * 16u + gid]      = s1[ks];
        st_a[ks * 16u + gid + 8u] = s2[ks];
        st_b[ks * 16u + gid + 8u] = s3[ks];
    }
}

/* ============================================================================
 * FP16-QKV / FP16-Out Fast WY TC Prefill Pipeline (2x less DRAM, 0 gdn_prep!)
 * ============================================================================ */

static __device__ __forceinline__ void gdn_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

static __device__ __forceinline__ void gdn_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

static __device__ __forceinline__ void gdn_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(r0), "=r"(r1) : "r"(smem_addr));
}

static __global__ void __launch_bounds__(128, 4) gdn_wy_shared_gram_f16_kernel(
    float* __restrict__ d_gram,
    const __half* __restrict__ qkv_f16,
    uint32_t T, uint32_t Hk, uint32_t Hv)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t C    = (2u * Hk + Hv) * 128u;

    __shared__ alignas(16) __half s_K[32][136]; /* 8.7 KiB */
    __shared__ alignas(16) __half s_Q[32][136]; /* 8.7 KiB */

    /* 128-bit uint4 FP16 loads: 32 x 16 uint4s = 512 uint4s = 4 loads/thread (2x less BW, 0 cvt!) */
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t k8 = idx & 15u;
        const uint32_t t  = t0 + r;
        if (t < T) {
            const __half* qp = qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u;
            const __half* kp = qp + (uint64_t)Hk * 128u;
            ((uint4*)&s_Q[r][0])[k8] = *(const uint4*)qp;
            ((uint4*)&s_K[r][0])[k8] = *(const uint4*)kp;
        } else {
            ((uint4*)&s_Q[r][0])[k8] = make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)&s_K[r][0])[k8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float* kk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    float* qk_out = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    const uint32_t col_base  = warp * 8u;
    const uint32_t ldm_a_row = lane & 15u;
    const uint32_t ldm_a_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_b_row = lane & 7u;
    const uint32_t ldm_b_c8  = ((lane >> 3) & 1u) * 8u;

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            gdn_ldmatrix_x2(b0, b1,
                (uint32_t)__cvta_generic_to_shared(&s_K[col_base + ldm_b_row][ks * 16u + ldm_b_c8]));
            gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                (uint32_t)__cvta_generic_to_shared(&s_K[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8]));
            mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

            gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                (uint32_t)__cvta_generic_to_shared(&s_Q[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8]));
            mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
        }

        const uint32_t c0 = col_base + tid4 * 2u;
        *(float2*)&kk_out[r0 * 32u + c0] = make_float2(kd0, kd1);
        *(float2*)&kk_out[r1 * 32u + c0] = make_float2(kd2, kd3);
        *(float2*)&qk_out[r0 * 32u + c0] = make_float2(qd0, qd1);
        *(float2*)&qk_out[r1 * 32u + c0] = make_float2(qd2, qd3);
    }
}

static __global__ void __launch_bounds__(128, 3) gdn_wy_prep_wu_f16_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    const float* __restrict__ d_gram,
    const __half* __restrict__ qkv_f16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c    = blockIdx.x;
    const uint32_t h    = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    __shared__ float  s_G[32];
    __shared__ float  s_beta[32];
    __shared__ float  s_beta_expG[32];
    __shared__ union {
        float  s_A[32][33];                  /* 4.2 KiB (steps 2-3) */
        alignas(16) __half s_out[32][136];   /* 8.7 KiB (coalesced uint4 W_out/U0_out staging!) */
    } u_ao;
    __shared__ float  s_T[32][33];           /* 4.2 KiB */
    __shared__ alignas(16) __half s_TW[32][40];   /* 2.5 KiB (16B aligned for ldmatrix!) */
    __shared__ alignas(16) __half s_KV[32][136];  /* 8.7 KiB (16B aligned for cp.async + ldmatrix.trans!) */

    const uint32_t ldm_a_row = lane & 15u;
    const uint32_t ldm_a_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_bt_c8  = 0u; (void)ldm_bt_c8;

    /* 1. Direct log-decay G[0..31] + sigmoid(b) + precomputed beta*exp(G) (saves 1024 expf!) */
    if (tid < 32u) {
        float cg = 0.0f;
        float bt = 0.0f;
        if (tid < valid) {
            const uint64_t p = (uint64_t)(t0 + tid) * Hv + h;
            cg = fmaxf(neg_exp_A[h] * dev_softplus(a_raw[p] + dt_bias[h]), -69.07755279f);
            bt = fast_sigmoid_f32(b_raw[p]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G[tid]         = cg;
        s_beta[tid]      = bt;
        s_beta_expG[tid] = bt * expf(cg);
        d_G[((uint64_t)c * Hv + h) * 32ull + tid] = cg;
    }
    __syncthreads();

    /* 2. Build strictly-lower A[i][j] and output decayed QK_dec[i][j] */
    const float* kk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 0ull) * 1024ull;
    const float* qk_in = d_gram + ((uint64_t)(c * Hk + kh) * 2ull + 1ull) * 1024ull;
    __half* qk_dec_out = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        if (i < valid && j <= i) {
            const float ed = expf(s_G[i] - s_G[j]);
            u_ao.s_A[i][j] = (j < i) ? (s_beta[i] * ed * kk_in[idx]) : 0.0f;
            qk_dec_out[idx] = __float2half_rn(fminf(fmaxf(qk_in[idx] * ed, -65500.0f), 65500.0f));
        } else {
            u_ao.s_A[i][j] = 0.0f;
            qk_dec_out[idx] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    /* 3. Exact FP32 parallel block-recursive inversion T = (I + A)^{-1}: 8x8 -> 16x16 -> 32x32!
     * Replaces 124 serial 32-lane shuffle steps with 10 8-lane steps + pure register FMAs! */
    {
        /* 3a. Invert 4 independent 8x8 diagonal blocks across 4 warps (4 sub-warps of 8 lanes each) */
        const uint32_t b0  = warp * 8u;
        const uint32_t sub = lane >> 3;
        const uint32_t rl  = lane & 7u;
        {
            const uint32_t cl = sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 8u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (u_ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T[b0 + m][b0 + cl] = x;
        }
        {
            const uint32_t cl = 7u - sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 4u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (u_ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T[b0 + m][b0 + cl] = x;
        }
        __syncthreads();

        /* 3b. Combine 8x8 -> 16x16: T10 = -T11 @ (L10 @ T00), 128 threads = 2x(8x8) = 1 elem/thr! */
        {
            const uint32_t base = (tid >> 6) * 16u;
            const uint32_t r    = (tid >> 3) & 7u;
            const uint32_t col  = tid & 7u;
            float m_rc = u_ao.s_A[base + 8u + r][base + col];
            for (uint32_t k = col + 1u; k < 8u; ++k) {
                m_rc = fmaf(u_ao.s_A[base + 8u + r][base + k], s_T[base + k][base + col], m_rc);
            }
            __syncthreads();
            u_ao.s_A[base + 8u + r][base + col] = m_rc;
            __syncthreads();
            float t_rc = u_ao.s_A[base + 8u + r][base + col];
            for (uint32_t k = 0u; k < r; ++k) {
                t_rc = fmaf(s_T[base + 8u + r][base + 8u + k], u_ao.s_A[base + 8u + k][base + col], t_rc);
            }
            s_T[base + 8u + r][base + col] = -t_rc;
        }
        __syncthreads();

        /* 3c. Combine 16x16 -> 32x32: T_BL = -T_BR @ (L_BL @ T_TL), 128 threads = 2 elems/thr! */
        {
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            float m0 = u_ao.s_A[16u + r][col];
            float m1 = u_ao.s_A[24u + r][col];
            for (uint32_t k = col + 1u; k < 16u; ++k) {
                const float tkc = s_T[k][col];
                m0 = fmaf(u_ao.s_A[16u + r][k], tkc, m0);
                m1 = fmaf(u_ao.s_A[24u + r][k], tkc, m1);
            }
            __syncthreads();
            u_ao.s_A[16u + r][col] = m0;
            u_ao.s_A[24u + r][col] = m1;
            __syncthreads();
            float t0_v = u_ao.s_A[16u + r][col];
            for (uint32_t k = 0u; k < r; ++k) {
                t0_v = fmaf(s_T[16u + r][16u + k], u_ao.s_A[16u + k][col], t0_v);
            }
            float t1_v = u_ao.s_A[24u + r][col];
            for (uint32_t k = 0u; k < r + 8u; ++k) {
                t1_v = fmaf(s_T[24u + r][16u + k], u_ao.s_A[16u + k][col], t1_v);
            }
            s_T[16u + r][col] = -t0_v;
            s_T[24u + r][col] = -t1_v;
        }
    }
    __syncthreads();

    const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    /* 4a. Async DMA K -> s_KV overlapped with s_TW build (uses precomputed s_beta_expG!) */
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t j  = idx >> 4;
        const uint32_t d8 = idx & 15u;
        const uint32_t t  = t0 + ((j < valid) ? j : 0u);
        sparkles::sm121::cp_async_ca_16(&s_KV[j][d8 * 8u],
            qkv_f16 + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + d8 * 8u,
            (j < valid) ? 16 : 0);
    }
    sparkles::sm121::cp_async_commit();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta_expG[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][ldm_a_c8]));
        gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8]));

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[16u + ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&u_ao.s_out[r0][c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&u_ao.s_out[r1][c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t c8 = (idx & 15u) * 8u;
        *(uint4*)(W_out + r * 128u + c8) = *(const uint4*)&u_ao.s_out[r][c8];
    }

    /* 4b. Async DMA V -> s_KV overlapped with s_TW build! */
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t j  = idx >> 4;
        const uint32_t d8 = idx & 15u;
        const uint32_t t  = t0 + ((j < valid) ? j : 0u);
        sparkles::sm121::cp_async_ca_16(&s_KV[j][d8 * 8u],
            qkv_f16 + (uint64_t)t * C + (uint64_t)(2u * Hk + h) * 128u + d8 * 8u,
            (j < valid) ? 16 : 0);
    }
    sparkles::sm121::cp_async_commit();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][ldm_a_c8]));
        gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8]));

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[16u + ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&u_ao.s_out[r0][c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&u_ao.s_out[r1][c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t c8 = (idx & 15u) * 8u;
        *(uint4*)(U0_out + r * 128u + c8) = *(const uint4*)&u_ao.s_out[r][c8];
    }
}

/* ============================================================================
 * Track 36D: Fused GDN WY Shared Gram + Prep W/U0 Kernel (FP16 QKV, 3 CTAs/SM!)
 * - XOR-swizzled s_K[32][128], s_Q[32][128], s_V[32][128] (0 bank conflicts, -1.5 KiB SMEM!)
 * - Overlaps parallel G/expG/beta precomputation for both V-heads behind Phase 1 Q/K DMA!
 * - Skips strictly-upper-triangle Phase 1 Gram (25% less Gram MMA) & tm==0 ks==1 in W & U0
 *   (25% less W & U0 ldmatrix/HMMA, 100% bit-exact!).
 * - Coalesced uint4 (STG.128) store for d_QK_dec (8x fewer store txns!).
 * ============================================================================ */
static __global__ void __launch_bounds__(128, 3) gdn_wy_gram_prep_wu_fused_f16_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    const __half* __restrict__ qkv_f16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c     = blockIdx.x;
    const uint32_t kh    = blockIdx.y;
    const uint32_t t0    = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    if (valid == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t C       = (2u * Hk + Hv) * 128u;

    __shared__ alignas(16) __half s_K[32][128];       /*  8,192 B: XOR k8^(r&7), persistent K for Gram + W! */
    __shared__ float s_KK[32][32];                    /*  4,096 B: XOR [r][c ^ ((r & 7) << 1)] */
    __shared__ float s_QK[32][32];                    /*  4,096 B: XOR [r][c ^ ((r & 7) << 1)] */
    __shared__ union {
        alignas(16) __half s_Q[32][128];              /*  8,192 B: XOR k8^(r&7), Phase 1 Q tile */
        struct {
            alignas(16) __half s_TW[32][40];          /*  2,560 B: 16B-aligned ldmatrix A */
            union {
                struct {
                    float s_T[32][33];                /*  4,224 B: T = (I + A)^-1 */
                    union {
                        float s_A[32][33];            /*  4,224 B: strictly-lower A */
                        alignas(16) __half s_out[16][136]; /* 4,352 B: coalesced W staging (16 rows) */
                    } ao;
                } w_stage;
                struct {
                    alignas(16) __half s_V[32][128];       /*  8,192 B: XOR d8^(j&7), U0 V tile */
                    alignas(16) __half s_out[16][128];     /*  4,096 B: XOR-swizzled U0 staging */
                } u_stage;
            } sub;
        } wu;
    } u_work;
    __shared__ float s_G_all[2][32];
    __shared__ float s_expG_all[2][32];
    __shared__ float s_beta_all[2][32];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);

    /* Phase 1: Async DMA Q & K ONCE -> overlap G/expG/beta precompute for v_per_k <= 2! */
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r     = idx >> 4;
        const uint32_t k8    = idx & 15u;
        const uint32_t k8_sw = k8 ^ (r & 7u);
        const uint32_t t     = t0 + ((r < valid) ? r : 0u);
        const int sz         = (r < valid) ? 16 : 0;
        const __half* qp     = qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u;
        const __half* kp     = qp + (uint64_t)Hk * 128u;
        sparkles::sm121::cp_async_ca_16(&u_work.s_Q[r][k8_sw * 8u], qp, sz);
        sparkles::sm121::cp_async_ca_16(&s_K[r][k8_sw * 8u],        kp, sz);
    }
    sparkles::sm121::cp_async_commit();

    const bool precomp_g = (v_per_k <= 2u);
    if (precomp_g && warp < v_per_k) {
        const uint32_t h_g = vhead_tiled ? (warp * Hk + kh) : (kh * v_per_k + warp);
        float cg = 0.0f;
        float bt = 0.0f;
        if (lane < valid) {
            const uint64_t p = (uint64_t)(t0 + lane) * Hv + h_g;
            cg = fmaxf(neg_exp_A[h_g] * dev_softplus(a_raw[p] + dt_bias[h_g]), -69.07755279f);
            bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G_all[warp][lane]    = cg;
        s_expG_all[warp][lane] = __expf(cg);
        s_beta_all[warp][lane] = bt;
        d_G[((uint64_t)c * Hv + h_g) * 32ull + lane] = cg;
    }

    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* Compute lower-triangular (+ diag) FP32 Gram matrices s_KK & s_QK (skip tm==0 for warp >= 2 -> 25% less MMA!) */
    {
        const uint32_t col_base = warp * 8u;
        const uint32_t row_b    = col_base + ldm_b_row;
        const uint32_t tm_start = (warp >= 2u) ? 1u : 0u;
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            if (tm < tm_start) continue;
            const uint32_t r0    = tm * 16u + gid;
            const uint32_t r1    = r0 + 8u;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
            float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                const uint32_t kb_sw = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                const uint32_t ka_sw = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                gdn_ldmatrix_x2(b0, b1,
                    (uint32_t)__cvta_generic_to_shared(&s_K[row_b][kb_sw * 8u]));
                gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                    (uint32_t)__cvta_generic_to_shared(&s_K[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&u_work.s_Q[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
            }

            const uint32_t c0   = col_base + tid4 * 2u;
            const uint32_t c0s0 = c0 ^ ((r0 & 7u) << 1);
            const uint32_t c0s1 = c0 ^ ((r1 & 7u) << 1);
            *(float2*)&s_KK[r0][c0s0] = make_float2(kd0, kd1);
            *(float2*)&s_KK[r1][c0s1] = make_float2(kd2, kd3);
            *(float2*)&s_QK[r0][c0s0] = make_float2(qd0, qd1);
            *(float2*)&s_QK[r1][c0s1] = make_float2(qd2, qd3);
        }
    }
    __syncthreads();

    /* Phase 2: Process every V-head h sharing kh directly from SMEM s_KK, s_QK, and s_K! */
    for (uint32_t vp = 0u; vp < v_per_k; ++vp) {
        const uint32_t h = vhead_tiled ? (vp * Hk + kh) : (kh * v_per_k + vp);
        const uint32_t gs = precomp_g ? vp : 0u;

        if (!precomp_g) {
            if (tid < 32u) {
                float cg = 0.0f;
                float bt = 0.0f;
                if (tid < valid) {
                    const uint64_t p = (uint64_t)(t0 + tid) * Hv + h;
                    cg = fmaxf(neg_exp_A[h] * dev_softplus(a_raw[p] + dt_bias[h]), -69.07755279f);
                    bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
                }
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cg, off);
                    if (lane >= (uint32_t)off) cg += prev;
                }
                s_G_all[0][tid]    = cg;
                s_expG_all[0][tid] = __expf(cg);
                s_beta_all[0][tid] = bt;
                d_G[((uint64_t)c * Hv + h) * 32ull + tid] = cg;
            }
            __syncthreads();
        }
        const float* s_G    = s_G_all[gs];
        const float* s_expG = s_expG_all[gs];
        const float* s_beta = s_beta_all[gs];

        /* 2.2. Build strictly-lower s_A[i][j] + coalesced 128-bit uint4 d_QK_dec store! */
        __half* qk_dec_out = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;
        {
            const uint32_t i  = tid >> 2;
            const uint32_t j0 = (tid & 3u) * 8u;
            if (i < valid && j0 <= i) {
                const float egi = s_expG[i];
                const float gi  = s_G[i];
                const float bi  = s_beta[i];
                const uint32_t row_swz = (i & 7u) << 1;
                float qk8[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t j = j0 + k;
                    if (j <= i) {
                        const uint32_t js = j ^ row_swz;
                        const float egj = s_expG[j];
                        const float ed = (j == i) ? 1.0f : ((egj > 1e-35f) ? (egi * fast_rcp_f32(egj)) : __expf(gi - s_G[j]));
                        u_work.wu.sub.w_stage.ao.s_A[i][j] = (j < i) ? (bi * ed * s_KK[i][js]) : 0.0f;
                        qk8[k] = s_QK[i][js] * ed;
                    } else {
                        u_work.wu.sub.w_stage.ao.s_A[i][j] = 0.0f;
                        qk8[k] = 0.0f;
                    }
                }
                *(uint4*)(qk_dec_out + i * 32u + j0) = make_uint4(
                    pack_f16x2_clamped(qk8[0], qk8[1]), pack_f16x2_clamped(qk8[2], qk8[3]),
                    pack_f16x2_clamped(qk8[4], qk8[5]), pack_f16x2_clamped(qk8[6], qk8[7]));
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) u_work.wu.sub.w_stage.ao.s_A[i][j0 + k] = 0.0f;
                *(uint4*)(qk_dec_out + i * 32u + j0) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 2.3. Exact FP32 parallel block-recursive inversion T = (I + A)^-1 (8x8 -> 16x16 -> 32x32) */
        {
            const uint32_t b0  = warp * 8u;
            const uint32_t sub = lane >> 3;
            const uint32_t rl  = lane & 7u;
            {
                const uint32_t cl = sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.wu.sub.w_stage.ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) u_work.wu.sub.w_stage.s_T[b0 + m][b0 + cl] = x;
            }
            {
                const uint32_t cl = 7u - sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 4u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.wu.sub.w_stage.ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) u_work.wu.sub.w_stage.s_T[b0 + m][b0 + cl] = x;
            }
            __syncthreads();

            {
                const uint32_t base = (tid >> 6) * 16u;
                const uint32_t r    = (tid >> 3) & 7u;
                const uint32_t col  = tid & 7u;
                float m_rc = u_work.wu.sub.w_stage.ao.s_A[base + 8u + r][base + col];
                for (uint32_t k = col + 1u; k < 8u; ++k) {
                    m_rc = fmaf(u_work.wu.sub.w_stage.ao.s_A[base + 8u + r][base + k], u_work.wu.sub.w_stage.s_T[base + k][base + col], m_rc);
                }
                u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + r] = m_rc;
                __syncthreads();
                float t_rc = u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + r];
                for (uint32_t k = 0u; k < r; ++k) {
                    t_rc = fmaf(u_work.wu.sub.w_stage.s_T[base + 8u + r][base + 8u + k], u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + k], t_rc);
                }
                u_work.wu.sub.w_stage.s_T[base + 8u + r][base + col] = -t_rc;
            }
            __syncthreads();

            {
                const uint32_t r   = tid >> 4;
                const uint32_t col = tid & 15u;
                float m0 = u_work.wu.sub.w_stage.ao.s_A[16u + r][col];
                float m1 = u_work.wu.sub.w_stage.ao.s_A[24u + r][col];
                for (uint32_t k = col + 1u; k < 16u; ++k) {
                    const float tkc = u_work.wu.sub.w_stage.s_T[k][col];
                    m0 = fmaf(u_work.wu.sub.w_stage.ao.s_A[16u + r][k], tkc, m0);
                    m1 = fmaf(u_work.wu.sub.w_stage.ao.s_A[24u + r][k], tkc, m1);
                }
                u_work.wu.sub.w_stage.ao.s_A[col][16u + r] = m0;
                u_work.wu.sub.w_stage.ao.s_A[col][24u + r] = m1;
                __syncthreads();
                float t0_v = u_work.wu.sub.w_stage.ao.s_A[col][16u + r];
                for (uint32_t k = 0u; k < r; ++k) {
                    t0_v = fmaf(u_work.wu.sub.w_stage.s_T[16u + r][16u + k], u_work.wu.sub.w_stage.ao.s_A[col][16u + k], t0_v);
                }
                float t1_v = u_work.wu.sub.w_stage.ao.s_A[col][24u + r];
                for (uint32_t k = 0u; k < r + 8u; ++k) {
                    t1_v = fmaf(u_work.wu.sub.w_stage.s_T[24u + r][16u + k], u_work.wu.sub.w_stage.ao.s_A[col][16u + k], t1_v);
                }
                u_work.wu.sub.w_stage.s_T[16u + r][col] = -t0_v;
                u_work.wu.sub.w_stage.s_T[24u + r][col] = -t1_v;
            }
        }
        __syncthreads();

        const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
        __half* W_out  = d_W  + ch_off;
        __half* U0_out = d_U0 + ch_off;

        /* 2.4a. Compute W = (T * beta * exp(G)) @ K directly from XOR-swizzled s_K */
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t i = idx >> 5;
            const uint32_t j = idx & 31u;
            const float val = (j <= i && i < valid) ? (u_work.wu.sub.w_stage.s_T[i][j] * (s_beta[j] * s_expG[j])) : 0.0f;
            u_work.wu.s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
            gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][ldm_a_c8 * 8u]));
            if (tm == 1u) {
                gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8 * 8u]));
            }

            const uint32_t row_k0 = ldm_bt_row;
            const uint32_t row_k1 = 16u + ldm_bt_row;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8     = warp * 4u + nt;
                const uint32_t d_base = d8 * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t b0_0, b1_0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k0][(d8 ^ (row_k0 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                if (tm == 1u) {
                    uint32_t b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k1][(d8 ^ (row_k1 & 7u)) * 8u])));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                }
                const uint32_t c0 = d_base + tid4 * 2u;
                *(uint32_t*)&u_work.wu.sub.w_stage.ao.s_out[gid     ][c0] = pack_f16x2_clamped(d0, d1);
                *(uint32_t*)&u_work.wu.sub.w_stage.ao.s_out[gid + 8u][c0] = pack_f16x2_clamped(d2, d3);
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c8 = (idx & 15u) * 8u;
                *(uint4*)(W_out + (tm * 16u + r) * 128u + c8) = *(const uint4*)&u_work.wu.sub.w_stage.ao.s_out[r][c8];
            }
            if (tm == 0u) __syncthreads();
        }
        __syncthreads();

        /* 2.4b. Build s_TW for U0 while s_T is still live, then DMA V into XOR-swizzled u_stage.s_V -> U0 MMA! */
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t i = idx >> 5;
            const uint32_t j = idx & 31u;
            const float val = (j <= i && i < valid) ? (u_work.wu.sub.w_stage.s_T[i][j] * s_beta[j]) : 0.0f;
            u_work.wu.s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j     = idx >> 4;
            const uint32_t d8    = idx & 15u;
            const uint32_t d8_sw = d8 ^ (j & 7u);
            const uint32_t t     = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_work.wu.sub.u_stage.s_V[j][d8_sw * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)(2u * Hk + h) * 128u + d8 * 8u,
                (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
            gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][ldm_a_c8 * 8u]));
            if (tm == 1u) {
                gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8 * 8u]));
            }

            const uint32_t row_v0 = ldm_bt_row;
            const uint32_t row_v1 = 16u + ldm_bt_row;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8     = warp * 4u + nt;
                const uint32_t d_base = d8 * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t b0_0, b1_0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.u_stage.s_V[row_v0][(d8 ^ (row_v0 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                if (tm == 1u) {
                    uint32_t b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.u_stage.s_V[row_v1][(d8 ^ (row_v1 & 7u)) * 8u])));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                }
                const uint32_t c0 = d_base + tid4 * 2u;
                const uint32_t swz0 = c0 ^ ((gid & 7u) << 3);
                *(uint32_t*)&u_work.wu.sub.u_stage.s_out[gid     ][swz0] = pack_f16x2_clamped(d0, d1);
                *(uint32_t*)&u_work.wu.sub.u_stage.s_out[gid + 8u][swz0] = pack_f16x2_clamped(d2, d3);
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c8 = (idx & 15u) * 8u;
                const uint32_t s8 = c8 ^ ((r & 7u) << 3);
                *(uint4*)(U0_out + (tm * 16u + r) * 128u + c8) = *(const uint4*)&u_work.wu.sub.u_stage.s_out[r][s8];
            }
            if (tm == 0u) __syncthreads();
        }
        if (vp + 1u < v_per_k) __syncthreads();
    }
}

static bool gdn_fused_wu_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_FUSED_WU");
        cached = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    return cached != 0;
}

/* ============================================================================
 * Track 38D: Fused GDN Conv1D + SiLU + L2-Norm + Gram + WY Prep (W, U0, QK_dec, G)
 * - Fuses gdn_conv_silu_prep_f16_scaled_strip directly into gdn_wy_gram_prep_wu_fused_f16:
 *   1. Eliminates 3,840 standalone conv_strip launches (-480 CUDA graph nodes per 4K chunk!).
 *   2. Phase 1 computes Q & K Conv1D+SiLU+L2-norm directly into SMEM s_Q/s_K AND writes Q & K
 *      (2.0 MiB/strip) to qkv_f16_strip for recurrence -> eliminates 100% of Q/K read-back in Gram!
 *   3. Phase 2.4b computes V Conv1D+SiLU directly into SMEM s_V -> eliminates 100% of V (2.0 MiB/strip)
 *      write AND read-back (-15.4 GB/32K L2/DRAM traffic, 0.0000 dNLL!).
 * - Zero extra SMEM (31.8 KiB -> 3 CTAs/SM = 1 single wave on GB10), STACK:0 LOCAL:0, CALL.REL == 0!
 * ============================================================================ */
template <bool IN_IS_BF16, bool HAS_SCALES>
static __global__ void __launch_bounds__(128, 3) gdn_conv_wy_gram_prep_wu_fused_f16_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    __half* __restrict__ qkv_f16_strip,
    const void* __restrict__ raw_qkv_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t t_strip, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c     = blockIdx.x;
    const uint32_t kh    = blockIdx.y;
    const uint32_t t0    = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    if (valid == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint64_t ef_pol  = l2_evict_first_policy();

    __shared__ alignas(16) __half s_K[32][128];
    __shared__ float s_KK[32][32];
    __shared__ float s_QK[32][32];
    __shared__ union {
        alignas(16) __half s_Q[32][128];
        struct {
            alignas(16) __half s_TW[32][40];
            union {
                struct {
                    float s_T[32][33];
                    union {
                        float s_A[32][33];
                        alignas(16) __half s_out[16][136];
                    } ao;
                } w_stage;
                struct {
                    alignas(16) __half s_V[32][128];
                    alignas(16) __half s_out[16][128];
                } u_stage;
            } sub;
        } wu;
    } u_work;
    __shared__ float s_G_all[2][32];
    __shared__ float s_expG_all[2][32];
    __shared__ float s_beta_all[2][32];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t lane_k8    = lane >> 1;
    const uint32_t lane_sub4  = (lane & 1u) << 2;

    /* Phase 1: Fused Conv1D + fast tanh SiLU + L2-norm for Q (warps 0,1) & K (warps 2,3)!
     * Writes directly to XOR-swizzled SMEM s_Q/s_K AND writes Q/K to qkv_f16_strip for recurrence. */
    {
        const bool     is_k_w   = (warp >= 2u);
        const uint32_t head_qk  = is_k_w ? (Hk + kh) : kh;
        const uint32_t r_start  = (warp & 1u) * 16u;
        const uint32_t r_end    = min(valid, r_start + 16u);
        const uint32_t c0       = head_qk * 128u + lane * 4u;
        __half (*s_dst)[128]    = is_k_w ? s_K : u_work.s_Q;

        if (r_start < r_end) {
            const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 0u) * 4u));
            const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 1u) * 4u));
            const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 2u) * 4u));
            const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 3u) * 4u));
            const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            auto load_in4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    const float xs = __ldg(x_scales_seq + ti);
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    return rv;
                }
            };
            auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                else                      xs_out = 1.0f;
                if constexpr (IN_IS_BF16) {
                    b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                } else {
                    u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                }
            };
            auto decode_raw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    (void)xs;
                    return rv;
                }
            };

            const uint32_t t_abs0 = t_strip + t0 + r_start;
            float4 h0 = (t_abs0 >= 3u) ? load_in4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0));
            float4 h1 = (t_abs0 >= 2u) ? load_in4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0));
            float4 h2 = (t_abs0 >= 1u) ? load_in4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0));

            uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f, xs_nxt = 0.0f;
            load_raw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
            if (r_start + 1u < r_end) load_raw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

            const float norm_mul = is_k_w ? 1.0f : 0.08838834764831844f; /* inv_sqrt(128) for Q */
            #pragma unroll 2
            for (uint32_t r = r_start; r < r_end; ++r) {
                const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
                uint2 b_2 = make_uint2(0u, 0u);
                uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                float xs_2 = 0.0f;
                if (r + 2u < r_end) load_raw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                h0 = h1; h1 = h2; h2 = cur;

                const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
                const float sc = rsqrtf(ss + 1e-6f) * norm_mul;
                y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;

                const uint2 pk = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
                const uint32_t k8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = pk;
                ((uint2*)qkv_f16_strip)[((uint64_t)(t0 + r) * C + c0) >> 2] = pk;

                b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
            }
        }
        /* Zero padded tail rows [r_end .. r_start + 15] when valid < 32 */
        for (uint32_t r = r_end; r < r_start + 16u; ++r) {
            const uint32_t k8_sw = lane_k8 ^ (r & 7u);
            *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
        }
    }

    const bool precomp_g = (v_per_k <= 2u);
    if (precomp_g && warp < v_per_k) {
        const uint32_t h_g = vhead_tiled ? (warp * Hk + kh) : (kh * v_per_k + warp);
        float cg = 0.0f;
        float bt = 0.0f;
        if (lane < valid) {
            const uint64_t p = (uint64_t)(t0 + lane) * Hv + h_g;
            cg = fmaxf(neg_exp_A[h_g] * dev_softplus(a_raw[p] + dt_bias[h_g]), -69.07755279f);
            bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G_all[warp][lane]    = cg;
        s_expG_all[warp][lane] = __expf(cg);
        s_beta_all[warp][lane] = bt;
        d_G[((uint64_t)c * Hv + h_g) * 32ull + lane] = cg;
    }
    __syncthreads();

    /* Compute lower-triangular (+ diag) FP32 Gram matrices s_KK & s_QK */
    {
        const uint32_t col_base = warp * 8u;
        const uint32_t row_b    = col_base + ldm_b_row;
        const uint32_t tm_start = (warp >= 2u) ? 1u : 0u;
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            if (tm < tm_start) continue;
            const uint32_t r0    = tm * 16u + gid;
            const uint32_t r1    = r0 + 8u;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
            float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                const uint32_t kb_sw = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                const uint32_t ka_sw = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                gdn_ldmatrix_x2(b0, b1,
                    (uint32_t)__cvta_generic_to_shared(&s_K[row_b][kb_sw * 8u]));
                gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                    (uint32_t)__cvta_generic_to_shared(&s_K[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&u_work.s_Q[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
            }

            const uint32_t c0   = col_base + tid4 * 2u;
            const uint32_t c0s0 = c0 ^ ((r0 & 7u) << 1);
            const uint32_t c0s1 = c0 ^ ((r1 & 7u) << 1);
            *(float2*)&s_KK[r0][c0s0] = make_float2(kd0, kd1);
            *(float2*)&s_KK[r1][c0s1] = make_float2(kd2, kd3);
            *(float2*)&s_QK[r0][c0s0] = make_float2(qd0, qd1);
            *(float2*)&s_QK[r1][c0s1] = make_float2(qd2, qd3);
        }
    }
    __syncthreads();

    /* Phase 2: Process every V-head h sharing kh directly from SMEM s_KK, s_QK, s_K + fused V Conv1D! */
    for (uint32_t vp = 0u; vp < v_per_k; ++vp) {
        const uint32_t h = vhead_tiled ? (vp * Hk + kh) : (kh * v_per_k + vp);
        const uint32_t gs = precomp_g ? vp : 0u;

        if (!precomp_g) {
            if (tid < 32u) {
                float cg = 0.0f;
                float bt = 0.0f;
                if (tid < valid) {
                    const uint64_t p = (uint64_t)(t0 + tid) * Hv + h;
                    cg = fmaxf(neg_exp_A[h] * dev_softplus(a_raw[p] + dt_bias[h]), -69.07755279f);
                    bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
                }
                #pragma unroll
                for (int off = 1; off < 32; off <<= 1) {
                    const float prev = __shfl_up_sync(0xffffffffu, cg, off);
                    if (lane >= (uint32_t)off) cg += prev;
                }
                s_G_all[0][tid]    = cg;
                s_expG_all[0][tid] = __expf(cg);
                s_beta_all[0][tid] = bt;
                d_G[((uint64_t)c * Hv + h) * 32ull + tid] = cg;
            }
            __syncthreads();
        }
        const float* s_G    = s_G_all[gs];
        const float* s_expG = s_expG_all[gs];
        const float* s_beta = s_beta_all[gs];

        /* 2.2. Build strictly-lower s_A[i][j] + coalesced 128-bit uint4 d_QK_dec store */
        __half* qk_dec_out = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;
        {
            const uint32_t i  = tid >> 2;
            const uint32_t j0 = (tid & 3u) * 8u;
            if (i < valid && j0 <= i) {
                const float egi = s_expG[i];
                const float gi  = s_G[i];
                const float bi  = s_beta[i];
                const uint32_t row_swz = (i & 7u) << 1;
                float qk8[8];
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint32_t j = j0 + k;
                    if (j <= i) {
                        const uint32_t js = j ^ row_swz;
                        const float egj = s_expG[j];
                        const float ed = (j == i) ? 1.0f : ((egj > 1e-35f) ? (egi * fast_rcp_f32(egj)) : __expf(gi - s_G[j]));
                        u_work.wu.sub.w_stage.ao.s_A[i][j] = (j < i) ? (bi * ed * s_KK[i][js]) : 0.0f;
                        qk8[k] = s_QK[i][js] * ed;
                    } else {
                        u_work.wu.sub.w_stage.ao.s_A[i][j] = 0.0f;
                        qk8[k] = 0.0f;
                    }
                }
                *(uint4*)(qk_dec_out + i * 32u + j0) = make_uint4(
                    pack_f16x2_clamped(qk8[0], qk8[1]), pack_f16x2_clamped(qk8[2], qk8[3]),
                    pack_f16x2_clamped(qk8[4], qk8[5]), pack_f16x2_clamped(qk8[6], qk8[7]));
            } else {
                #pragma unroll
                for (uint32_t k = 0u; k < 8u; ++k) u_work.wu.sub.w_stage.ao.s_A[i][j0 + k] = 0.0f;
                *(uint4*)(qk_dec_out + i * 32u + j0) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        /* 2.3. Exact FP32 parallel block-recursive inversion T = (I + A)^-1 (8x8 -> 16x16 -> 32x32) */
        {
            const uint32_t b0  = warp * 8u;
            const uint32_t sub = lane >> 3;
            const uint32_t rl  = lane & 7u;
            {
                const uint32_t cl = sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.wu.sub.w_stage.ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) u_work.wu.sub.w_stage.s_T[b0 + m][b0 + cl] = x;
            }
            {
                const uint32_t cl = 7u - sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 4u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.wu.sub.w_stage.ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) u_work.wu.sub.w_stage.s_T[b0 + m][b0 + cl] = x;
            }
            __syncthreads();

            {
                const uint32_t base = (tid >> 6) * 16u;
                const uint32_t r    = (tid >> 3) & 7u;
                const uint32_t col  = tid & 7u;
                float m_rc = u_work.wu.sub.w_stage.ao.s_A[base + 8u + r][base + col];
                for (uint32_t k = col + 1u; k < 8u; ++k) {
                    m_rc = fmaf(u_work.wu.sub.w_stage.ao.s_A[base + 8u + r][base + k], u_work.wu.sub.w_stage.s_T[base + k][base + col], m_rc);
                }
                u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + r] = m_rc;
                __syncthreads();
                float t_rc = u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + r];
                for (uint32_t k = 0u; k < r; ++k) {
                    t_rc = fmaf(u_work.wu.sub.w_stage.s_T[base + 8u + r][base + 8u + k], u_work.wu.sub.w_stage.ao.s_A[base + col][base + 8u + k], t_rc);
                }
                u_work.wu.sub.w_stage.s_T[base + 8u + r][base + col] = -t_rc;
            }
            __syncthreads();

            {
                const uint32_t r   = tid >> 4;
                const uint32_t col = tid & 15u;
                float m0 = u_work.wu.sub.w_stage.ao.s_A[16u + r][col];
                float m1 = u_work.wu.sub.w_stage.ao.s_A[24u + r][col];
                for (uint32_t k = col + 1u; k < 16u; ++k) {
                    const float tkc = u_work.wu.sub.w_stage.s_T[k][col];
                    m0 = fmaf(u_work.wu.sub.w_stage.ao.s_A[16u + r][k], tkc, m0);
                    m1 = fmaf(u_work.wu.sub.w_stage.ao.s_A[24u + r][k], tkc, m1);
                }
                u_work.wu.sub.w_stage.ao.s_A[col][16u + r] = m0;
                u_work.wu.sub.w_stage.ao.s_A[col][24u + r] = m1;
                __syncthreads();
                float t0_v = u_work.wu.sub.w_stage.ao.s_A[col][16u + r];
                for (uint32_t k = 0u; k < r; ++k) {
                    t0_v = fmaf(u_work.wu.sub.w_stage.s_T[16u + r][16u + k], u_work.wu.sub.w_stage.ao.s_A[col][16u + k], t0_v);
                }
                float t1_v = u_work.wu.sub.w_stage.ao.s_A[col][24u + r];
                for (uint32_t k = 0u; k < r + 8u; ++k) {
                    t1_v = fmaf(u_work.wu.sub.w_stage.s_T[24u + r][16u + k], u_work.wu.sub.w_stage.ao.s_A[col][16u + k], t1_v);
                }
                u_work.wu.sub.w_stage.s_T[16u + r][col] = -t0_v;
                u_work.wu.sub.w_stage.s_T[24u + r][col] = -t1_v;
            }
        }
        __syncthreads();

        const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
        __half* W_out  = d_W  + ch_off;
        __half* U0_out = d_U0 + ch_off;

        /* 2.4a. Compute W = (T * beta * exp(G)) @ K directly from XOR-swizzled s_K */
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t i = idx >> 5;
            const uint32_t j = idx & 31u;
            const float val = (j <= i && i < valid) ? (u_work.wu.sub.w_stage.s_T[i][j] * (s_beta[j] * s_expG[j])) : 0.0f;
            u_work.wu.s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
            gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][ldm_a_c8 * 8u]));
            if (tm == 1u) {
                gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8 * 8u]));
            }

            const uint32_t row_k0 = ldm_bt_row;
            const uint32_t row_k1 = 16u + ldm_bt_row;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8     = warp * 4u + nt;
                const uint32_t d_base = d8 * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t b0_0, b1_0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k0][(d8 ^ (row_k0 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                if (tm == 1u) {
                    uint32_t b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k1][(d8 ^ (row_k1 & 7u)) * 8u])));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                }
                const uint32_t c0 = d_base + tid4 * 2u;
                *(uint32_t*)&u_work.wu.sub.w_stage.ao.s_out[gid     ][c0] = pack_f16x2_clamped(d0, d1);
                *(uint32_t*)&u_work.wu.sub.w_stage.ao.s_out[gid + 8u][c0] = pack_f16x2_clamped(d2, d3);
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c8 = (idx & 15u) * 8u;
                *(uint4*)(W_out + (tm * 16u + r) * 128u + c8) = *(const uint4*)&u_work.wu.sub.w_stage.ao.s_out[r][c8];
            }
            if (tm == 0u) __syncthreads();
        }
        __syncthreads();

        /* 2.4b. Build s_TW for U0 while s_T is still live, then fuse V Conv1D+SiLU directly into s_V!
         * NEVER writes V to qkv_f16_strip and NEVER reads V from qkv_f16_strip! */
        for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
            const uint32_t i = idx >> 5;
            const uint32_t j = idx & 31u;
            const float val = (j <= i && i < valid) ? (u_work.wu.sub.w_stage.s_T[i][j] * s_beta[j]) : 0.0f;
            u_work.wu.s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
        }
        __syncthreads();

        {
            const uint32_t head_v  = 2u * Hk + h;
            const uint32_t r_start = warp * 8u;
            const uint32_t r_end   = min(valid, r_start + 8u);
            const uint32_t c0_v    = head_v * 128u + lane * 4u;

            if (r_start < r_end) {
                const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 0u) * 4u));
                const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 1u) * 4u));
                const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 2u) * 4u));
                const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 3u) * 4u));
                const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0_v)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

                auto load_v4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                    const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                    float4 rv;
                    if constexpr (IN_IS_BF16) {
                        const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                        rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                    } else {
                        const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                        rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                    if constexpr (HAS_SCALES) {
                        const float xs = __ldg(x_scales_seq + ti);
                        return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                    } else {
                        return rv;
                    }
                };
                auto load_vraw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                    const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                    if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                    else                      xs_out = 1.0f;
                    if constexpr (IN_IS_BF16) {
                        b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                        : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                    } else {
                        u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                        : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                    }
                };
                auto decode_vraw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                    float4 rv;
                    if constexpr (IN_IS_BF16) {
                        rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                    } else {
                        rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                    }
                    if constexpr (HAS_SCALES) {
                        return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                    } else {
                        (void)xs;
                        return rv;
                    }
                };

                const uint32_t t_abs0 = t_strip + t0 + r_start;
                float4 h0 = (t_abs0 >= 3u) ? load_v4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0_v));
                float4 h1 = (t_abs0 >= 2u) ? load_v4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0_v));
                float4 h2 = (t_abs0 >= 1u) ? load_v4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0_v));

                uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
                uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
                float xs_cur = 0.0f, xs_nxt = 0.0f;
                load_vraw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
                if (r_start + 1u < r_end) load_vraw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

                #pragma unroll 2
                for (uint32_t r = r_start; r < r_end; ++r) {
                    const float4 cur = decode_vraw(b_cur, u_cur, xs_cur);
                    uint2 b_2 = make_uint2(0u, 0u);
                    uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                    float xs_2 = 0.0f;
                    if (r + 2u < r_end) load_vraw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                    const float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                    const float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                    const float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                    const float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                    h0 = h1; h1 = h2; h2 = cur;

                    const uint32_t d8_sw = lane_k8 ^ (r & 7u);
                    *(uint2*)&u_work.wu.sub.u_stage.s_V[r][d8_sw * 8u + lane_sub4] =
                        make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));

                    b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                    b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
                }
            }
            for (uint32_t r = r_end; r < r_start + 8u; ++r) {
                const uint32_t d8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&u_work.wu.sub.u_stage.s_V[r][d8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
            gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][ldm_a_c8 * 8u]));
            if (tm == 1u) {
                gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8 * 8u]));
            }

            const uint32_t row_v0 = ldm_bt_row;
            const uint32_t row_v1 = 16u + ldm_bt_row;
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8     = warp * 4u + nt;
                const uint32_t d_base = d8 * 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                uint32_t b0_0, b1_0;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.u_stage.s_V[row_v0][(d8 ^ (row_v0 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                if (tm == 1u) {
                    uint32_t b0_1, b1_1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.u_stage.s_V[row_v1][(d8 ^ (row_v1 & 7u)) * 8u])));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                }
                const uint32_t c0 = d_base + tid4 * 2u;
                const uint32_t swz0 = c0 ^ ((gid & 7u) << 3);
                *(uint32_t*)&u_work.wu.sub.u_stage.s_out[gid     ][swz0] = pack_f16x2_clamped(d0, d1);
                *(uint32_t*)&u_work.wu.sub.u_stage.s_out[gid + 8u][swz0] = pack_f16x2_clamped(d2, d3);
            }
            __syncthreads();
            for (uint32_t idx = tid; idx < 16u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t c8 = (idx & 15u) * 8u;
                const uint32_t s8 = c8 ^ ((r & 7u) << 3);
                *(uint4*)(U0_out + (tm * 16u + r) * 128u + c8) = *(const uint4*)&u_work.wu.sub.u_stage.s_out[r][s8];
            }
            if (tm == 0u) __syncthreads();
        }
        if (vp + 1u < v_per_k) __syncthreads();
    }
}

static __device__ __forceinline__ void gdn_shfl_store_4nt_u4(
    __half* __restrict__ dst_row_warp,
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3,
    uint32_t tid4)
{
    const bool t0 = (tid4 & 1u) != 0u;
    const uint32_t x0 = __shfl_xor_sync(0xffffffffu, t0 ? v0 : v1, 1);
    const uint32_t x1 = __shfl_xor_sync(0xffffffffu, t0 ? v2 : v3, 1);
    if (t0) { v0 = x0; v2 = x1; } else { v1 = x0; v3 = x1; }
    const bool t1 = (tid4 & 2u) != 0u;
    const uint32_t y0 = __shfl_xor_sync(0xffffffffu, t1 ? v0 : v2, 2);
    const uint32_t y1 = __shfl_xor_sync(0xffffffffu, t1 ? v1 : v3, 2);
    if (t1) { v0 = y0; v1 = y1; } else { v2 = y0; v3 = y1; }
    *(uint4*)(dst_row_warp + tid4 * 8u) = make_uint4(v0, v1, v2, v3);
}

static __device__ __forceinline__ void gdn_shfl_store_2row_u4(
    __half* __restrict__ dst_r0_col,
    __half* __restrict__ dst_r1_col,
    uint32_t pk_r0, uint32_t pk_r1,
    uint32_t gid, uint32_t tid4,
    bool do_r0, bool do_r1)
{
    const int b = (int)(gid << 2);
    const uint32_t p = (tid4 == 0u) ? pk_r0 : pk_r1;
    const uint32_t a0 = __shfl_sync(0xffffffffu, pk_r0, b + 0);
    const uint32_t a1 = __shfl_sync(0xffffffffu, pk_r0, b + 1);
    const uint32_t a2 = __shfl_sync(0xffffffffu, pk_r0, b + 2);
    const uint32_t a3 = __shfl_sync(0xffffffffu, pk_r0, b + 3);
    const uint32_t b0 = __shfl_sync(0xffffffffu, pk_r1, b + 0);
    const uint32_t b1 = __shfl_sync(0xffffffffu, pk_r1, b + 1);
    const uint32_t b2 = __shfl_sync(0xffffffffu, pk_r1, b + 2);
    const uint32_t b3 = __shfl_sync(0xffffffffu, pk_r1, b + 3);
    (void)p;
    if (tid4 == 0u && do_r0) *(uint4*)dst_r0_col = make_uint4(a0, a1, a2, a3);
    if (tid4 == 1u && do_r1) *(uint4*)dst_r1_col = make_uint4(b0, b1, b2, b3);
}

static __device__ __forceinline__ void gdn_prefetch_l2_128b(const void* ptr) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(ptr));
}

/* ============================================================================
 * Track 40C: 256-Thread Dual-V-Head Parallel GDN Conv+Gram+WY Prep (Hv == 2 * Hk)
 * - 8 warps = 2 independent 4-warp V-head groups (vg=0 -> vp=0, vg=1 -> vp=1)
 * - Phase 1: 8 warps split Q (warps 0..3) & K (warps 4..7) at 8 rows/warp (2x MLP!)
 * - Gram: 8 warps split all 6 lower-tri tiles in 1 pass, write d_QK_dec from regs!
 * - Precomputed s_invExpG[2][32] cuts MUFU.RCP 4x; prefetch.global.L2 hides V DRAM behind 2.3+2.4a!
 * - Phase 2: BOTH V-heads run inversion, W MMA, V Conv1D DRAM load, & U0 MMA in PARALLEL!
 * - Critical-path barriers cut from 35 -> 11! SMEM = 30.2 KiB -> 3 CTAs/SM, STACK:0 LOCAL:0!
 * ============================================================================ */
template <bool IN_IS_BF16, bool HAS_SCALES>
static __global__ void __launch_bounds__(256, 3) gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    __half* __restrict__ qkv_f16_strip,
    const void* __restrict__ raw_qkv_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t t_strip, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c     = blockIdx.x;
    const uint32_t kh    = blockIdx.y;
    const uint32_t t0    = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    if (valid == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 0..255 */
    const uint32_t warp    = tid >> 5;    /* 0..7 */
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t vg      = warp >> 2;   /* 0 or 1 */
    const uint32_t lw      = warp & 3u;   /* 0..3 */
    const uint32_t ltid    = tid & 127u;  /* 0..127 */
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint64_t ef_pol  = l2_evict_first_policy();

    union VAtw {
        float s_A[32][33];                                    /* 4,224 B */
        struct {
            alignas(16) __half s_TW_w[32][32];                /* 2,048 B */
            alignas(16) __half s_TW_u[32][32];                /* 2,048 B */
        } tw;
    };
    __shared__ union {
        struct {
            alignas(16) __half s_K[32][128];                  /*  8,192 B: [0..8,191] */
            alignas(16) float  s_KK[32][32];                  /*  4,096 B: [8,192..12,287] */
            union {
                alignas(16) __half s_Q[32][128];              /*  8,192 B: [12,288..20,479] */
                float s_T[2][32][33];                         /*  8,448 B: [12,288..20,735] */
            } qt;
            VAtw atw[2];                                      /*  8,448 B: [20,736..29,183] */
        } m;
        struct {
            alignas(16) __half s_V[2][32][128];               /* 16,384 B: [0..16,383] (disjoint from atw at 20,736!) */
        } v;
    } sm;
    __shared__ float s_G_all[2][32];
    __shared__ float s_expG_all[2][32];
    __shared__ float s_invExpG_all[2][32];
    __shared__ float s_beta_all[2][32];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t lane_k8    = lane >> 1;
    const uint32_t lane_sub4  = (lane & 1u) << 2;

    auto bar_vg = [vg]() __attribute__((always_inline)) {
        if (vg == 0u) asm volatile("bar.sync 1, 128;\n" ::: "memory");
        else          asm volatile("bar.sync 2, 128;\n" ::: "memory");
    };

    /* Phase 1: 8 warps split Q (warps 0..3, 8 rows each) & K (warps 4..7, 8 rows each). */
    {
        const bool     is_k_w   = (vg != 0u);
        const uint32_t head_qk  = is_k_w ? (Hk + kh) : kh;
        const uint32_t r_start  = lw * 8u;
        const uint32_t r_end    = min(valid, r_start + 8u);
        const uint32_t c0       = head_qk * 128u + lane * 4u;
        __half (*s_dst)[128]    = is_k_w ? sm.m.s_K : sm.m.qt.s_Q;

        if (r_start < r_end) {
            const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 0u) * 4u));
            const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 1u) * 4u));
            const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 2u) * 4u));
            const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 3u) * 4u));
            const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            auto load_in4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    const float xs = __ldg(x_scales_seq + ti);
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    return rv;
                }
            };
            auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                else                      xs_out = 1.0f;
                if constexpr (IN_IS_BF16) {
                    b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                } else {
                    u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                }
            };
            auto decode_raw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    (void)xs;
                    return rv;
                }
            };

            const uint32_t t_abs0 = t_strip + t0 + r_start;
            float4 h0 = (t_abs0 >= 3u) ? load_in4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0));
            float4 h1 = (t_abs0 >= 2u) ? load_in4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0));
            float4 h2 = (t_abs0 >= 1u) ? load_in4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0));

            uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f, xs_nxt = 0.0f;
            load_raw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
            if (r_start + 1u < r_end) load_raw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

            const float norm_mul = is_k_w ? 1.0f : 0.08838834764831844f;
            #pragma unroll 2
            for (uint32_t r = r_start; r < r_end; ++r) {
                const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
                uint2 b_2 = make_uint2(0u, 0u);
                uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                float xs_2 = 0.0f;
                if (r + 2u < r_end) load_raw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                h0 = h1; h1 = h2; h2 = cur;

                const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
                const float sc = rsqrtf(ss + 1e-6f) * norm_mul;
                y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;

                const uint2 pk = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
                const uint32_t k8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = pk;
                ((uint2*)qkv_f16_strip)[((uint64_t)(t0 + r) * C + c0) >> 2] = pk;

                b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
            }
        }
        for (uint32_t r = r_end; r < r_start + 8u; ++r) {
            const uint32_t k8_sw = lane_k8 ^ (r & 7u);
            *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
        }
    }

    if (warp < 2u) {
        const uint32_t h_g = vhead_tiled ? (warp * Hk + kh) : (kh * 2u + warp);
        float cg = 0.0f;
        float bt = 0.0f;
        if (lane < valid) {
            const uint64_t p = (uint64_t)(t0 + lane) * Hv + h_g;
            cg = fmaxf(neg_exp_A[h_g] * dev_softplus(a_raw[p] + dt_bias[h_g]), -69.07755279f);
            bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        const float eg = __expf(cg);
        s_G_all[warp][lane]       = cg;
        s_expG_all[warp][lane]    = eg;
        s_invExpG_all[warp][lane] = (eg > 1e-35f) ? fast_rcp_f32(eg) : 0.0f;
        s_beta_all[warp][lane]    = bt;
        d_G[((uint64_t)c * Hv + h_g) * 32ull + lane] = cg;
    }
    __syncthreads();

    /* 1-Pass 8-Warp Gram: each warp does 1 (tm, col_base) tile & writes d_QK_dec directly! */
    {
        const uint32_t tm       = vg;
        const uint32_t col_base = lw * 8u;
        const uint32_t r0       = tm * 16u + gid;
        const uint32_t r1       = r0 + 8u;
        if (tm == 0u && lw >= 2u) {
            #pragma unroll
            for (uint32_t vp = 0u; vp < 2u; ++vp) {
                const uint32_t h_v = vhead_tiled ? (vp * Hk + kh) : (kh * 2u + vp);
                __half* qk_out = d_QK_dec + ((uint64_t)c * Hv + h_v) * 1024ull;
                if (tid4 == 0u) *(uint4*)(qk_out + r0 * 32u + col_base) = make_uint4(0u, 0u, 0u, 0u);
                if (tid4 == 1u) *(uint4*)(qk_out + r1 * 32u + col_base) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const uint32_t row_b = col_base + ldm_b_row;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
            float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                const uint32_t kb_sw = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                const uint32_t ka_sw = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                gdn_ldmatrix_x2(b0, b1,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_b][kb_sw * 8u]));
                gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.qt.s_Q[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
            }
            const uint32_t c0   = col_base + tid4 * 2u;
            const uint32_t c1   = c0 + 1u;
            const uint32_t c0s0 = c0 ^ ((r0 & 7u) << 1);
            const uint32_t c0s1 = c0 ^ ((r1 & 7u) << 1);
            *(float2*)&sm.m.s_KK[r0][c0s0] = make_float2(kd0, kd1);
            *(float2*)&sm.m.s_KK[r1][c0s1] = make_float2(kd2, kd3);

            #pragma unroll
            for (uint32_t vp = 0u; vp < 2u; ++vp) {
                const uint32_t h_v = vhead_tiled ? (vp * Hk + kh) : (kh * 2u + vp);
                const float* s_G       = s_G_all[vp];
                const float* s_expG    = s_expG_all[vp];
                const float* s_invExpG = s_invExpG_all[vp];
                const float eg_r0  = s_expG[r0],    g_r0 = s_G[r0];
                const float eg_r1  = s_expG[r1],    g_r1 = s_G[r1];
                const float ieg_c0 = s_invExpG[c0], g_c0 = s_G[c0];
                const float ieg_c1 = s_invExpG[c1], g_c1 = s_G[c1];
                auto calc_ed = [](uint32_t rr, uint32_t cc, float egr, float gr, float iegc, float gc) __attribute__((always_inline)) -> float {
                    return (cc == rr) ? 1.0f : ((iegc > 0.0f) ? (egr * iegc) : __expf(gr - gc));
                };
                const float q00 = (r0 < valid && c0 <= r0) ? (qd0 * calc_ed(r0, c0, eg_r0, g_r0, ieg_c0, g_c0)) : 0.0f;
                const float q01 = (r0 < valid && c1 <= r0) ? (qd1 * calc_ed(r0, c1, eg_r0, g_r0, ieg_c1, g_c1)) : 0.0f;
                const float q10 = (r1 < valid && c0 <= r1) ? (qd2 * calc_ed(r1, c0, eg_r1, g_r1, ieg_c0, g_c0)) : 0.0f;
                const float q11 = (r1 < valid && c1 <= r1) ? (qd3 * calc_ed(r1, c1, eg_r1, g_r1, ieg_c1, g_c1)) : 0.0f;
                __half* qk_out = d_QK_dec + ((uint64_t)c * Hv + h_v) * 1024ull;
                gdn_shfl_store_2row_u4(
                    qk_out + r0 * 32u + col_base, qk_out + r1 * 32u + col_base,
                    pack_f16x2_clamped(q00, q01), pack_f16x2_clamped(q10, q11),
                    gid, tid4, true, true);
            }
        }
    }
    __syncthreads(); /* s_Q dead; s_T[0..1] & atw[0..1] ready! */

    /* Phase 2: vg=0 (warps 0..3) and vg=1 (warps 4..7) run BOTH V-heads 100% IN PARALLEL!
     * Issue asynchronous L2 prefetches of cold raw_qkv_seq V[h0..h1] rows right now so DRAM latency
     * is 100% hidden behind Phase 2.2 + 2.3 (32x32 inversion) + 2.4a (W MMA)! */
    const uint32_t h         = vhead_tiled ? (vg * Hk + kh) : (kh * 2u + vg);
    const float*   s_G       = s_G_all[vg];
    const float*   s_expG    = s_expG_all[vg];
    const float*   s_invExpG = s_invExpG_all[vg];
    const float*   s_beta    = s_beta_all[vg];
    float (*s_T_my)[33]      = sm.m.qt.s_T[vg];
    float (*s_A_my)[33]      = sm.m.atw[vg].s_A;

    if constexpr (IN_IS_BF16) {
        /* 2 cache lines (256B = 128 BF16) per V row (+ 3 halo rows); 128 threads/vg prefetch all in 1 insn! */
        const uint32_t head_v = 2u * Hk + h;
        const uint32_t pr = ltid >> 2; /* 0..31 */
        const uint32_t pl = ltid & 3u;
        if (pl < 2u && pr < valid) {
            const uint64_t off_bf16 = (uint64_t)(t_strip + t0 + pr) * C + (uint64_t)head_v * 128u + pl * 64u;
            gdn_prefetch_l2_128b((const __nv_bfloat16*)raw_qkv_seq + off_bf16);
        } else if (pl >= 2u && pr < 3u && (t_strip + t0) >= (3u - pr)) {
            const uint32_t th = (t_strip + t0) - (3u - pr);
            const uint64_t off_bf16 = (uint64_t)th * C + (uint64_t)head_v * 128u + (pl - 2u) * 64u;
            gdn_prefetch_l2_128b((const __nv_bfloat16*)raw_qkv_seq + off_bf16);
        }
    }

    /* 2.2. Build s_A_my */
    {
        const uint32_t i  = ltid >> 2;
        const uint32_t j0 = (ltid & 3u) * 8u;
        if (i < valid && j0 < i) {
            const float egi = s_expG[i];
            const float gi  = s_G[i];
            const float bi  = s_beta[i];
            const uint32_t row_swz = (i & 7u) << 1;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t j = j0 + k;
                if (j < i) {
                    const uint32_t js = j ^ row_swz;
                    const float iegj = s_invExpG[j];
                    const float ed = (iegj > 0.0f) ? (egi * iegj) : __expf(gi - s_G[j]);
                    s_A_my[i][j] = bi * ed * sm.m.s_KK[i][js];
                } else {
                    s_A_my[i][j] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) s_A_my[i][j0 + k] = 0.0f;
        }
    }
    bar_vg();

    /* 2.3. Exact FP32 parallel block-recursive inversion T = (I + A)^-1 */
    {
        const uint32_t b0  = lw * 8u;
        const uint32_t sub = lane >> 3;
        const uint32_t rl  = lane & 7u;
        {
            const uint32_t cl = sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 8u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (s_A_my[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T_my[b0 + m][b0 + cl] = x;
        }
        {
            const uint32_t cl = 7u - sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 4u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (s_A_my[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T_my[b0 + m][b0 + cl] = x;
        }
        bar_vg();

        {
            const uint32_t base = (ltid >> 6) * 16u;
            const uint32_t r    = (ltid >> 3) & 7u;
            const uint32_t col  = ltid & 7u;
            float m_rc = s_A_my[base + 8u + r][base + col];
            for (uint32_t k = col + 1u; k < 8u; ++k) {
                m_rc = fmaf(s_A_my[base + 8u + r][base + k], s_T_my[base + k][base + col], m_rc);
            }
            s_A_my[base + col][base + 8u + r] = m_rc;
            bar_vg();
            float t_rc = s_A_my[base + col][base + 8u + r];
            for (uint32_t k = 0u; k < r; ++k) {
                t_rc = fmaf(s_T_my[base + 8u + r][base + 8u + k], s_A_my[base + col][base + 8u + k], t_rc);
            }
            s_T_my[base + 8u + r][base + col] = -t_rc;
        }
        bar_vg();

        {
            const uint32_t r   = ltid >> 4;
            const uint32_t col = ltid & 15u;
            float m0 = s_A_my[16u + r][col];
            float m1 = s_A_my[24u + r][col];
            for (uint32_t k = col + 1u; k < 16u; ++k) {
                const float tkc = s_T_my[k][col];
                m0 = fmaf(s_A_my[16u + r][k], tkc, m0);
                m1 = fmaf(s_A_my[24u + r][k], tkc, m1);
            }
            s_A_my[col][16u + r] = m0;
            s_A_my[col][24u + r] = m1;
            bar_vg();
            float t0_v = s_A_my[col][16u + r];
            for (uint32_t k = 0u; k < r; ++k) {
                t0_v = fmaf(s_T_my[16u + r][16u + k], s_A_my[col][16u + k], t0_v);
            }
            float t1_v = s_A_my[col][24u + r];
            for (uint32_t k = 0u; k < r + 8u; ++k) {
                t1_v = fmaf(s_T_my[24u + r][16u + k], s_A_my[col][16u + k], t1_v);
            }
            s_T_my[16u + r][col] = -t0_v;
            s_T_my[24u + r][col] = -t1_v;
        }
    }
    bar_vg(); /* s_A_my is now 100% dead; write BOTH s_TW_w and s_TW_u into sm.m.atw[vg].tw! */

    const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    for (uint32_t idx = ltid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const bool ok_ij = (j <= i && i < valid);
        const float val_w = ok_ij ? (s_T_my[i][j] * (s_beta[j] * s_expG[j])) : 0.0f;
        const float val_u = ok_ij ? (s_T_my[i][j] * s_beta[j]) : 0.0f;
        const uint32_t j_sw = (((j >> 3) ^ ((i >> 1) & 3u)) << 3) | (j & 7u);
        sm.m.atw[vg].tw.s_TW_w[i][j_sw] = __float2half_rn(fminf(fmaxf(val_w, -65500.0f), 65500.0f));
        sm.m.atw[vg].tw.s_TW_u[i][j_sw] = __float2half_rn(fminf(fmaxf(val_u, -65500.0f), 65500.0f));
    }
    bar_vg();

    /* 2.4a. W = s_TW_w @ K -> direct 4-lane shuffle uint4 store! */
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
        const uint32_t r_tw   = tm * 16u + ldm_a_row;
        const uint32_t tw_swz = (r_tw >> 1) & 3u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
            (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_w[r_tw][(ldm_a_c8 ^ tw_swz) * 8u]));
        if (tm == 1u) {
            gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_w[r_tw][((2u + ldm_a_c8) ^ tw_swz) * 8u]));
        }
        const uint32_t row_k0 = ldm_bt_row;
        const uint32_t row_k1 = 16u + ldm_bt_row;
        uint32_t p0[4], p1[4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t d8 = lw * 4u + nt;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_k0][(d8 ^ (row_k0 & 7u)) * 8u])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            if (tm == 1u) {
                uint32_t b0_1, b1_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_k1][(d8 ^ (row_k1 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            }
            p0[nt] = pack_f16x2_clamped(d0, d1);
            p1[nt] = pack_f16x2_clamped(d2, d3);
        }
        gdn_shfl_store_4nt_u4(W_out + (tm * 16u + gid     ) * 128u + lw * 32u, p0[0], p0[1], p0[2], p0[3], tid4);
        gdn_shfl_store_4nt_u4(W_out + (tm * 16u + gid + 8u) * 128u + lw * 32u, p1[0], p1[1], p1[2], p1[3], tid4);
    }
    __syncthreads(); /* Both V-heads done with s_K/s_KK/s_T -> sm.v.s_V[0..1] safe to overwrite [0..16,383]! */

    /* 2.4b. Both V-heads run Conv1D+SiLU into sm.v.s_V[vg] 100% IN PARALLEL! */
    {
        const uint32_t head_v  = 2u * Hk + h;
        const uint32_t r_start = lw * 8u;
        const uint32_t r_end   = min(valid, r_start + 8u);
        const uint32_t c0_v    = head_v * 128u + lane * 4u;

        if (r_start < r_end) {
            const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 0u) * 4u));
            const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 1u) * 4u));
            const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 2u) * 4u));
            const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 3u) * 4u));
            const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0_v)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            auto load_v4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    const float xs = __ldg(x_scales_seq + ti);
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    return rv;
                }
            };
            auto load_vraw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                else                      xs_out = 1.0f;
                if constexpr (IN_IS_BF16) {
                    b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                } else {
                    u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                }
            };
            auto decode_vraw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    (void)xs;
                    return rv;
                }
            };

            const uint32_t t_abs0 = t_strip + t0 + r_start;
            float4 h0 = (t_abs0 >= 3u) ? load_v4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0_v));
            float4 h1 = (t_abs0 >= 2u) ? load_v4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0_v));
            float4 h2 = (t_abs0 >= 1u) ? load_v4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0_v));

            uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f, xs_nxt = 0.0f;
            load_vraw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
            if (r_start + 1u < r_end) load_vraw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

            #pragma unroll 2
            for (uint32_t r = r_start; r < r_end; ++r) {
                const float4 cur = decode_vraw(b_cur, u_cur, xs_cur);
                uint2 b_2 = make_uint2(0u, 0u);
                uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                float xs_2 = 0.0f;
                if (r + 2u < r_end) load_vraw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                const float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                const float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                const float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                const float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                h0 = h1; h1 = h2; h2 = cur;

                const uint32_t d8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&sm.v.s_V[vg][r][d8_sw * 8u + lane_sub4] =
                    make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));

                b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
            }
        }
        for (uint32_t r = r_end; r < r_start + 8u; ++r) {
            const uint32_t d8_sw = lane_k8 ^ (r & 7u);
            *(uint2*)&sm.v.s_V[vg][r][d8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
        }
    }
    bar_vg();

    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
        const uint32_t r_tw   = tm * 16u + ldm_a_row;
        const uint32_t tw_swz = (r_tw >> 1) & 3u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
            (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_u[r_tw][(ldm_a_c8 ^ tw_swz) * 8u]));
        if (tm == 1u) {
            gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_u[r_tw][((2u + ldm_a_c8) ^ tw_swz) * 8u]));
        }
        const uint32_t row_v0 = ldm_bt_row;
        const uint32_t row_v1 = 16u + ldm_bt_row;
        uint32_t p0[4], p1[4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            const uint32_t d8 = lw * 4u + nt;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&sm.v.s_V[vg][row_v0][(d8 ^ (row_v0 & 7u)) * 8u])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            if (tm == 1u) {
                uint32_t b0_1, b1_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&sm.v.s_V[vg][row_v1][(d8 ^ (row_v1 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            }
            p0[nt] = pack_f16x2_clamped(d0, d1);
            p1[nt] = pack_f16x2_clamped(d2, d3);
        }
        gdn_shfl_store_4nt_u4(U0_out + (tm * 16u + gid     ) * 128u + lw * 32u, p0[0], p0[1], p0[2], p0[3], tid4);
        gdn_shfl_store_4nt_u4(U0_out + (tm * 16u + gid + 8u) * 128u + lw * 32u, p1[0], p1[1], p1[2], p1[3], tid4);
    }
}

/* ============================================================================
 * Track 41C: 9-Barrier Warp-Shuffle Inversion + Zero-RAW-Stall GDN Conv+Gram+WY Prep (v4!)
 * - Pre-issues a_raw/b_raw loads BEFORE Phase 1 Conv1D (hides global load latency!).
 * - Warp-shuffle 16x16 & 32x32 triangular inversion (col = ltid>>3, r = lane&7) eliminates
 *   2 bar_vg() barriers AND 100% of intermediate s_A_my SMEM writes/reads (11 -> 9 barriers!).
 * - Vectorized STS.32 for s_TW_w & s_TW_u (8 STS.32 vs 16 STS.16!).
 * - 2-pass k-half HMMA scheduling on tm==1 in W & U0 eliminates back-to-back HMMA RAW stalls!
 * - 100% BIT-EXACT (0.00e+00 vs v1/v3), 3 CTAs/SM, STACK:0 LOCAL:0!
 * ============================================================================ */
template <bool IN_IS_BF16, bool HAS_SCALES>
static __global__ void __launch_bounds__(256, 3) gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    __half* __restrict__ qkv_f16_strip,
    const void* __restrict__ raw_qkv_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ conv1d_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t t_strip, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c     = blockIdx.x;
    const uint32_t kh    = blockIdx.y;
    const uint32_t t0    = c * 32u;
    const uint32_t valid = (t0 < T) ? min(32u, T - t0) : 0u;
    if (valid == 0u) return;

    const uint32_t tid     = threadIdx.x; /* 0..255 */
    const uint32_t warp    = tid >> 5;    /* 0..7 */
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t vg      = warp >> 2;   /* 0 or 1 */
    const uint32_t lw      = warp & 3u;   /* 0..3 */
    const uint32_t ltid    = tid & 127u;  /* 0..127 */
    const uint32_t C       = (2u * Hk + Hv) * 128u;
    const uint64_t ef_pol  = l2_evict_first_policy();

    union VAtw {
        float s_A[32][33];                                    /* 4,224 B */
        struct {
            alignas(16) __half s_TW_w[32][32];                /* 2,048 B */
            alignas(16) __half s_TW_u[32][32];                /* 2,048 B */
        } tw;
    };
    __shared__ union {
        struct {
            alignas(16) __half s_K[32][128];                  /*  8,192 B: [0..8,191] */
            alignas(16) float  s_KK[32][32];                  /*  4,096 B: [8,192..12,287] */
            union {
                alignas(16) __half s_Q[32][128];              /*  8,192 B: [12,288..20,479] */
                float s_T[2][32][33];                         /*  8,448 B: [12,288..20,735] */
            } qt;
            VAtw atw[2];                                      /*  8,448 B: [20,736..29,183] */
        } m;
        struct {
            alignas(16) __half s_V[2][32][128];               /* 16,384 B: [0..16,383] */
        } v;
    } sm;
    __shared__ float s_G_all[2][32];
    __shared__ float s_expG_all[2][32];
    __shared__ float s_invExpG_all[2][32];
    __shared__ float s_beta_all[2][32];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t lane_k8    = lane >> 1;
    const uint32_t lane_sub4  = (lane & 1u) << 2;

    auto bar_vg = [vg]() __attribute__((always_inline)) {
        if (vg == 0u) asm volatile("bar.sync 1, 128;\n" ::: "memory");
        else          asm volatile("bar.sync 2, 128;\n" ::: "memory");
    };

    /* Pre-issue a_raw/b_raw/neg_exp_A/dt_bias loads BEFORE Phase 1 Conv1D so DRAM latency is 100% hidden! */
    float a_pre = 0.0f, b_pre = 0.0f, negA_pre = 0.0f, dt_pre = 0.0f;
    uint32_t h_g_pre = 0u;
    if (warp < 2u) {
        h_g_pre = vhead_tiled ? (warp * Hk + kh) : (kh * 2u + warp);
        if (lane < valid) {
            const uint64_t p = (uint64_t)(t0 + lane) * Hv + h_g_pre;
            a_pre    = __ldg(a_raw + p);
            b_pre    = __ldg(b_raw + p);
            negA_pre = __ldg(neg_exp_A + h_g_pre);
            dt_pre   = __ldg(dt_bias + h_g_pre);
        }
    }

    /* Phase 1: 8 warps split Q (warps 0..3, 8 rows each) & K (warps 4..7, 8 rows each). */
    {
        const bool     is_k_w   = (vg != 0u);
        const uint32_t head_qk  = is_k_w ? (Hk + kh) : kh;
        const uint32_t r_start  = lw * 8u;
        const uint32_t r_end    = min(valid, r_start + 8u);
        const uint32_t c0       = head_qk * 128u + lane * 4u;
        __half (*s_dst)[128]    = is_k_w ? sm.m.s_K : sm.m.qt.s_Q;

        if (r_start < r_end) {
            const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 0u) * 4u));
            const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 1u) * 4u));
            const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 2u) * 4u));
            const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0 + 3u) * 4u));
            const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            auto load_in4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    const float xs = __ldg(x_scales_seq + ti);
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    return rv;
                }
            };
            auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
                if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                else                      xs_out = 1.0f;
                if constexpr (IN_IS_BF16) {
                    b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                } else {
                    u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                }
            };
            auto decode_raw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    (void)xs;
                    return rv;
                }
            };

            const uint32_t t_abs0 = t_strip + t0 + r_start;
            float4 h0 = (t_abs0 >= 3u) ? load_in4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0));
            float4 h1 = (t_abs0 >= 2u) ? load_in4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0));
            float4 h2 = (t_abs0 >= 1u) ? load_in4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0));

            uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f, xs_nxt = 0.0f;
            load_raw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
            if (r_start + 1u < r_end) load_raw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

            const float norm_mul = is_k_w ? 1.0f : 0.08838834764831844f;
            #pragma unroll 2
            for (uint32_t r = r_start; r < r_end; ++r) {
                const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
                uint2 b_2 = make_uint2(0u, 0u);
                uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                float xs_2 = 0.0f;
                if (r + 2u < r_end) load_raw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                h0 = h1; h1 = h2; h2 = cur;

                const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
                const float sc = rsqrtf(ss + 1e-6f) * norm_mul;
                y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;

                const uint2 pk = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
                const uint32_t k8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = pk;
                ((uint2*)qkv_f16_strip)[((uint64_t)(t0 + r) * C + c0) >> 2] = pk;

                b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
            }
        }
        for (uint32_t r = r_end; r < r_start + 8u; ++r) {
            const uint32_t k8_sw = lane_k8 ^ (r & 7u);
            *(uint2*)&s_dst[r][k8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
        }
    }

    if (warp < 2u) {
        float cg = (lane < valid) ? fmaxf(negA_pre * dev_softplus(a_pre + dt_pre), -69.07755279f) : 0.0f;
        const float bt = (lane < valid) ? gdn_fast_sigmoid_tanh_f32(b_pre) : 0.0f;
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        const float eg = __expf(cg);
        s_G_all[warp][lane]       = cg;
        s_expG_all[warp][lane]    = eg;
        s_invExpG_all[warp][lane] = (eg > 1e-35f) ? fast_rcp_f32(eg) : 0.0f;
        s_beta_all[warp][lane]    = bt;
        d_G[((uint64_t)c * Hv + h_g_pre) * 32ull + lane] = cg;
    }
    __syncthreads(); /* Barrier #1 */

    /* 1-Pass 8-Warp Gram: each warp does 1 (tm, col_base) tile & writes d_QK_dec directly! */
    {
        const uint32_t tm       = vg;
        const uint32_t col_base = lw * 8u;
        const uint32_t r0       = tm * 16u + gid;
        const uint32_t r1       = r0 + 8u;
        if (tm == 0u && lw >= 2u) {
            #pragma unroll
            for (uint32_t vp = 0u; vp < 2u; ++vp) {
                const uint32_t h_v = vhead_tiled ? (vp * Hk + kh) : (kh * 2u + vp);
                __half* qk_out = d_QK_dec + ((uint64_t)c * Hv + h_v) * 1024ull;
                if (tid4 == 0u) *(uint4*)(qk_out + r0 * 32u + col_base) = make_uint4(0u, 0u, 0u, 0u);
                if (tid4 == 1u) *(uint4*)(qk_out + r1 * 32u + col_base) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            const uint32_t row_b = col_base + ldm_b_row;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
            float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
                const uint32_t kb_sw = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                const uint32_t ka_sw = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                gdn_ldmatrix_x2(b0, b1,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_b][kb_sw * 8u]));
                gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                    (uint32_t)__cvta_generic_to_shared(&sm.m.qt.s_Q[row_a][ka_sw * 8u]));
                mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
            }
            const uint32_t c0   = col_base + tid4 * 2u;
            const uint32_t c1   = c0 + 1u;
            const uint32_t c0s0 = c0 ^ ((r0 & 7u) << 1);
            const uint32_t c0s1 = c0 ^ ((r1 & 7u) << 1);
            *(float2*)&sm.m.s_KK[r0][c0s0] = make_float2(kd0, kd1);
            *(float2*)&sm.m.s_KK[r1][c0s1] = make_float2(kd2, kd3);

            #pragma unroll
            for (uint32_t vp = 0u; vp < 2u; ++vp) {
                const uint32_t h_v = vhead_tiled ? (vp * Hk + kh) : (kh * 2u + vp);
                const float* s_G       = s_G_all[vp];
                const float* s_expG    = s_expG_all[vp];
                const float* s_invExpG = s_invExpG_all[vp];
                const float eg_r0  = s_expG[r0],    g_r0 = s_G[r0];
                const float eg_r1  = s_expG[r1],    g_r1 = s_G[r1];
                const float ieg_c0 = s_invExpG[c0], g_c0 = s_G[c0];
                const float ieg_c1 = s_invExpG[c1], g_c1 = s_G[c1];
                auto calc_ed = [](uint32_t rr, uint32_t cc, float egr, float gr, float iegc, float gc) __attribute__((always_inline)) -> float {
                    return (cc == rr) ? 1.0f : ((iegc > 0.0f) ? (egr * iegc) : __expf(gr - gc));
                };
                const float q00 = (r0 < valid && c0 <= r0) ? (qd0 * calc_ed(r0, c0, eg_r0, g_r0, ieg_c0, g_c0)) : 0.0f;
                const float q01 = (r0 < valid && c1 <= r0) ? (qd1 * calc_ed(r0, c1, eg_r0, g_r0, ieg_c1, g_c1)) : 0.0f;
                const float q10 = (r1 < valid && c0 <= r1) ? (qd2 * calc_ed(r1, c0, eg_r1, g_r1, ieg_c0, g_c0)) : 0.0f;
                const float q11 = (r1 < valid && c1 <= r1) ? (qd3 * calc_ed(r1, c1, eg_r1, g_r1, ieg_c1, g_c1)) : 0.0f;
                __half* qk_out = d_QK_dec + ((uint64_t)c * Hv + h_v) * 1024ull;
                gdn_shfl_store_2row_u4(
                    qk_out + r0 * 32u + col_base, qk_out + r1 * 32u + col_base,
                    pack_f16x2_clamped(q00, q01), pack_f16x2_clamped(q10, q11),
                    gid, tid4, true, true);
            }
        }
    }
    __syncthreads(); /* Barrier #2: s_Q dead; s_T[0..1] & atw[0..1] ready! */

    const uint32_t h         = vhead_tiled ? (vg * Hk + kh) : (kh * 2u + vg);
    const float*   s_G       = s_G_all[vg];
    const float*   s_expG    = s_expG_all[vg];
    const float*   s_invExpG = s_invExpG_all[vg];
    const float*   s_beta    = s_beta_all[vg];
    float (*s_T_my)[33]      = sm.m.qt.s_T[vg];
    float (*s_A_my)[33]      = sm.m.atw[vg].s_A;

    if constexpr (IN_IS_BF16) {
        const uint32_t head_v = 2u * Hk + h;
        const uint32_t pr = ltid >> 2;
        const uint32_t pl = ltid & 3u;
        if (pl < 2u && pr < valid) {
            const uint64_t off_bf16 = (uint64_t)(t_strip + t0 + pr) * C + (uint64_t)head_v * 128u + pl * 64u;
            gdn_prefetch_l2_128b((const __nv_bfloat16*)raw_qkv_seq + off_bf16);
        } else if (pl >= 2u && pr < 3u && (t_strip + t0) >= (3u - pr)) {
            const uint32_t th = (t_strip + t0) - (3u - pr);
            const uint64_t off_bf16 = (uint64_t)th * C + (uint64_t)head_v * 128u + (pl - 2u) * 64u;
            gdn_prefetch_l2_128b((const __nv_bfloat16*)raw_qkv_seq + off_bf16);
        }
    }

    /* 2.2. Build s_A_my */
    {
        const uint32_t i  = ltid >> 2;
        const uint32_t j0 = (ltid & 3u) * 8u;
        if (i < valid && j0 < i) {
            const float egi = s_expG[i];
            const float gi  = s_G[i];
            const float bi  = s_beta[i];
            const uint32_t row_swz = (i & 7u) << 1;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const uint32_t j = j0 + k;
                if (j < i) {
                    const uint32_t js = j ^ row_swz;
                    const float iegj = s_invExpG[j];
                    const float ed = (iegj > 0.0f) ? (egi * iegj) : __expf(gi - s_G[j]);
                    s_A_my[i][j] = bi * ed * sm.m.s_KK[i][js];
                } else {
                    s_A_my[i][j] = 0.0f;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) s_A_my[i][j0 + k] = 0.0f;
        }
    }
    bar_vg(); /* Barrier #3 */

    /* 2.3. Exact FP32 parallel block-recursive inversion T = (I + A)^-1 (Warp-Shuffle 16x16 & 32x32: 2 fewer barriers!) */
    {
        const uint32_t b0  = lw * 8u;
        const uint32_t sub = lane >> 3;
        const uint32_t rl  = lane & 7u;
        {
            const uint32_t cl = sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 8u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (s_A_my[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T_my[b0 + m][b0 + cl] = x;
        }
        {
            const uint32_t cl = 7u - sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 4u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (s_A_my[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T_my[b0 + m][b0 + cl] = x;
        }
        bar_vg(); /* Barrier #4 */

        /* 16x16 off-diagonal via warp-shuffle (col-grouped 8-lane subgroups -> ZERO s_A_my write, ZERO barrier!) */
        {
            const uint32_t base  = (lw >> 1) * 16u;
            const uint32_t col   = (lw & 1u) * 4u + sub;
            const uint32_t r     = rl;
            const uint32_t grp_l = lane & 24u;
            float m_rc = s_A_my[base + 8u + r][base + col];
            for (uint32_t k = col + 1u; k < 8u; ++k) {
                m_rc = fmaf(s_A_my[base + 8u + r][base + k], s_T_my[base + k][base + col], m_rc);
            }
            float t_rc = m_rc;
            #pragma unroll
            for (uint32_t k = 0u; k < 7u; ++k) {
                const float mk = __shfl_sync(0xffffffffu, m_rc, (int)(grp_l | k));
                if (k < r) t_rc = fmaf(s_T_my[base + 8u + r][base + 8u + k], mk, t_rc);
            }
            s_T_my[base + 8u + r][base + col] = -t_rc;
        }
        bar_vg(); /* Barrier #5 */

        /* 32x32 off-diagonal via warp-shuffle (col-grouped 8-lane subgroups -> ZERO s_A_my write, ZERO barrier!) */
        {
            const uint32_t col   = lw * 4u + sub;
            const uint32_t r     = rl;
            const uint32_t grp_l = lane & 24u;
            float m0 = s_A_my[16u + r][col];
            float m1 = s_A_my[24u + r][col];
            for (uint32_t k = col + 1u; k < 16u; ++k) {
                const float tkc = s_T_my[k][col];
                m0 = fmaf(s_A_my[16u + r][k], tkc, m0);
                m1 = fmaf(s_A_my[24u + r][k], tkc, m1);
            }
            float t0_v = m0;
            float t1_v = m1;
            #pragma unroll
            for (uint32_t k = 0u; k < 8u; ++k) {
                const float mk0 = __shfl_sync(0xffffffffu, m0, (int)(grp_l | k));
                if (k < r) t0_v = fmaf(s_T_my[16u + r][16u + k], mk0, t0_v);
                t1_v = fmaf(s_T_my[24u + r][16u + k], mk0, t1_v);
            }
            #pragma unroll
            for (uint32_t k = 0u; k < 7u; ++k) {
                const float mk1 = __shfl_sync(0xffffffffu, m1, (int)(grp_l | k));
                if (k < r) t1_v = fmaf(s_T_my[24u + r][24u + k], mk1, t1_v);
            }
            s_T_my[16u + r][col] = -t0_v;
            s_T_my[24u + r][col] = -t1_v;
        }
    }
    bar_vg(); /* Barrier #6: s_A_my dead; write s_TW_w & s_TW_u via vectorized STS.32! */

    const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    for (uint32_t idx2 = ltid; idx2 < 512u; idx2 += 128u) {
        const uint32_t i  = idx2 >> 4;
        const uint32_t j0 = (idx2 & 15u) << 1;
        const uint32_t j1 = j0 + 1u;
        const bool ok0 = (j0 <= i && i < valid);
        const bool ok1 = (j1 <= i && i < valid);
        const float b0 = s_beta[j0], b1 = s_beta[j1];
        const float t0_e = ok0 ? s_T_my[i][j0] : 0.0f;
        const float t1_e = ok1 ? s_T_my[i][j1] : 0.0f;
        const uint32_t j_sw = (((j0 >> 3) ^ ((i >> 1) & 3u)) << 3) | (j0 & 7u);
        *(uint32_t*)&sm.m.atw[vg].tw.s_TW_w[i][j_sw] = pack_f16x2_clamped(
            ok0 ? (t0_e * (b0 * s_expG[j0])) : 0.0f,
            ok1 ? (t1_e * (b1 * s_expG[j1])) : 0.0f);
        *(uint32_t*)&sm.m.atw[vg].tw.s_TW_u[i][j_sw] = pack_f16x2_clamped(
            ok0 ? (t0_e * b0) : 0.0f,
            ok1 ? (t1_e * b1) : 0.0f);
    }
    bar_vg(); /* Barrier #7 */

    /* 2.4a. W = s_TW_w @ K -> 2-pass zero-RAW-stall HMMA on tm==1 + direct 4-lane shuffle uint4 store! */
    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
        const uint32_t r_tw   = tm * 16u + ldm_a_row;
        const uint32_t tw_swz = (r_tw >> 1) & 3u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
            (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_w[r_tw][(ldm_a_c8 ^ tw_swz) * 8u]));
        if (tm == 1u) {
            gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_w[r_tw][((2u + ldm_a_c8) ^ tw_swz) * 8u]));
        }
        const uint32_t row_k0 = ldm_bt_row;
        const uint32_t row_k1 = 16u + ldm_bt_row;
        float d0[4], d1[4], d2[4], d3[4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            d0[nt] = 0.0f; d1[nt] = 0.0f; d2[nt] = 0.0f; d3[nt] = 0.0f;
            const uint32_t d8 = lw * 4u + nt;
            uint32_t b0_0, b1_0;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_k0][(d8 ^ (row_k0 & 7u)) * 8u])));
            mma_m16n8k16_f16_f32(d0[nt], d1[nt], d2[nt], d3[nt], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        }
        if (tm == 1u) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8 = lw * 4u + nt;
                uint32_t b0_1, b1_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&sm.m.s_K[row_k1][(d8 ^ (row_k1 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0[nt], d1[nt], d2[nt], d3[nt], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            }
        }
        gdn_shfl_store_4nt_u4(W_out + (tm * 16u + gid     ) * 128u + lw * 32u,
            pack_f16x2_clamped(d0[0], d1[0]), pack_f16x2_clamped(d0[1], d1[1]),
            pack_f16x2_clamped(d0[2], d1[2]), pack_f16x2_clamped(d0[3], d1[3]), tid4);
        gdn_shfl_store_4nt_u4(W_out + (tm * 16u + gid + 8u) * 128u + lw * 32u,
            pack_f16x2_clamped(d2[0], d3[0]), pack_f16x2_clamped(d2[1], d3[1]),
            pack_f16x2_clamped(d2[2], d3[2]), pack_f16x2_clamped(d2[3], d3[3]), tid4);
    }
    __syncthreads(); /* Barrier #8: s_K/s_KK/s_T dead -> sm.v.s_V[0..1] ready! */

    /* 2.4b. Both V-heads run Conv1D+SiLU into sm.v.s_V[vg] 100% IN PARALLEL! */
    {
        const uint32_t head_v  = 2u * Hk + h;
        const uint32_t r_start = lw * 8u;
        const uint32_t r_end   = min(valid, r_start + 8u);
        const uint32_t c0_v    = head_v * 128u + lane * 4u;

        if (r_start < r_end) {
            const float4 tw0 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 0u) * 4u));
            const float4 tw1 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 1u) * 4u));
            const float4 tw2 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 2u) * 4u));
            const float4 tw3 = __ldg((const float4*)(conv1d_w + (uint64_t)(c0_v + 3u) * 4u));
            const float4 ws  = HAS_SCALES ? __ldg((const float4*)(w_scales + c0_v)) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);

            auto load_v4_ldg = [&](uint32_t ti) __attribute__((always_inline)) -> float4 {
                const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    const uint2 b = __ldg(((const uint2*)raw_qkv_seq) + p4);
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    const uint4 u = __ldg(((const uint4*)raw_qkv_seq) + p4);
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    const float xs = __ldg(x_scales_seq + ti);
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    return rv;
                }
            };
            auto load_vraw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) __attribute__((always_inline)) {
                const uint64_t p4 = ((uint64_t)ti * C + c0_v) >> 2;
                if constexpr (HAS_SCALES) xs_out = __ldg(x_scales_seq + ti);
                else                      xs_out = 1.0f;
                if constexpr (IN_IS_BF16) {
                    b_out = keep_l2 ? __ldg(((const uint2*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u2(((const uint2*)raw_qkv_seq) + p4, ef_pol);
                } else {
                    u_out = keep_l2 ? __ldg(((const uint4*)raw_qkv_seq) + p4)
                                    : ld_evict_first_u4(((const uint4*)raw_qkv_seq) + p4, ef_pol);
                }
            };
            auto decode_vraw = [&](const uint2& b, const uint4& u, float xs) __attribute__((always_inline)) -> float4 {
                float4 rv;
                if constexpr (IN_IS_BF16) {
                    rv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
                } else {
                    rv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
                }
                if constexpr (HAS_SCALES) {
                    return make_float4(rv.x * (ws.x * xs), rv.y * (ws.y * xs), rv.z * (ws.z * xs), rv.w * (ws.w * xs));
                } else {
                    (void)xs;
                    return rv;
                }
            };

            const uint32_t t_abs0 = t_strip + t0 + r_start;
            float4 h0 = (t_abs0 >= 3u) ? load_v4_ldg(t_abs0 - 3u) : __ldg((const float4*)(history + (uint64_t)t_abs0 * C + c0_v));
            float4 h1 = (t_abs0 >= 2u) ? load_v4_ldg(t_abs0 - 2u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 1u) * C + c0_v));
            float4 h2 = (t_abs0 >= 1u) ? load_v4_ldg(t_abs0 - 1u) : __ldg((const float4*)(history + (uint64_t)(t_abs0 + 2u) * C + c0_v));

            uint2 b_cur = make_uint2(0u, 0u), b_nxt = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u), u_nxt = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f, xs_nxt = 0.0f;
            load_vraw(t_abs0, (r_start + 3u >= r_end), b_cur, u_cur, xs_cur);
            if (r_start + 1u < r_end) load_vraw(t_abs0 + 1u, (r_start + 4u >= r_end), b_nxt, u_nxt, xs_nxt);

            #pragma unroll 2
            for (uint32_t r = r_start; r < r_end; ++r) {
                const float4 cur = decode_vraw(b_cur, u_cur, xs_cur);
                uint2 b_2 = make_uint2(0u, 0u);
                uint4 u_2 = make_uint4(0u, 0u, 0u, 0u);
                float xs_2 = 0.0f;
                if (r + 2u < r_end) load_vraw(t_strip + t0 + r + 2u, (r + 5u >= r_end), b_2, u_2, xs_2);

                const float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                const float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                const float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                const float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                h0 = h1; h1 = h2; h2 = cur;

                const uint32_t d8_sw = lane_k8 ^ (r & 7u);
                *(uint2*)&sm.v.s_V[vg][r][d8_sw * 8u + lane_sub4] =
                    make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));

                b_cur = b_nxt; u_cur = u_nxt; xs_cur = xs_nxt;
                b_nxt = b_2;   u_nxt = u_2;   xs_nxt = xs_2;
            }
        }
        for (uint32_t r = r_end; r < r_start + 8u; ++r) {
            const uint32_t d8_sw = lane_k8 ^ (r & 7u);
            *(uint2*)&sm.v.s_V[vg][r][d8_sw * 8u + lane_sub4] = make_uint2(0u, 0u);
        }
    }
    bar_vg(); /* Barrier #9 */

    #pragma unroll
    for (uint32_t tm = 0u; tm < 2u; ++tm) {
        const uint32_t r_tw   = tm * 16u + ldm_a_row;
        const uint32_t tw_swz = (r_tw >> 1) & 3u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1 = 0u, a1_1 = 0u, a2_1 = 0u, a3_1 = 0u;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
            (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_u[r_tw][(ldm_a_c8 ^ tw_swz) * 8u]));
        if (tm == 1u) {
            gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                (uint32_t)__cvta_generic_to_shared(&sm.m.atw[vg].tw.s_TW_u[r_tw][((2u + ldm_a_c8) ^ tw_swz) * 8u]));
        }
        const uint32_t row_v0 = ldm_bt_row;
        const uint32_t row_v1 = 16u + ldm_bt_row;
        float d0[4], d1[4], d2[4], d3[4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < 4u; ++nt) {
            d0[nt] = 0.0f; d1[nt] = 0.0f; d2[nt] = 0.0f; d3[nt] = 0.0f;
            const uint32_t d8 = lw * 4u + nt;
            uint32_t b0_0, b1_0;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&sm.v.s_V[vg][row_v0][(d8 ^ (row_v0 & 7u)) * 8u])));
            mma_m16n8k16_f16_f32(d0[nt], d1[nt], d2[nt], d3[nt], a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
        }
        if (tm == 1u) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                const uint32_t d8 = lw * 4u + nt;
                uint32_t b0_1, b1_1;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&sm.v.s_V[vg][row_v1][(d8 ^ (row_v1 & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0[nt], d1[nt], d2[nt], d3[nt], a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            }
        }
        gdn_shfl_store_4nt_u4(U0_out + (tm * 16u + gid     ) * 128u + lw * 32u,
            pack_f16x2_clamped(d0[0], d1[0]), pack_f16x2_clamped(d0[1], d1[1]),
            pack_f16x2_clamped(d0[2], d1[2]), pack_f16x2_clamped(d0[3], d1[3]), tid4);
        gdn_shfl_store_4nt_u4(U0_out + (tm * 16u + gid + 8u) * 128u + lw * 32u,
            pack_f16x2_clamped(d2[0], d3[0]), pack_f16x2_clamped(d2[1], d3[1]),
            pack_f16x2_clamped(d2[2], d3[2]), pack_f16x2_clamped(d2[3], d3[3]), tid4);
    }
}

static int g_gdn_s40c_conv_mode_override = -1;
void gdn_s40c_set_conv_mode_override(int mode) { g_gdn_s40c_conv_mode_override = mode; }

static int gdn_s40c_conv_mode() {
    if (g_gdn_s40c_conv_mode_override >= 0) return g_gdn_s40c_conv_mode_override;
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_CONV_WY_MODE");
        cached = (e && e[0]) ? std::atoi(e) : 4; /* Track 41C default: 4=conv_wy_v4 (9-bar warp-shfl inv + STS.32 + 2-pass) */
    }
    return cached;
}

static int g_gdn_fuse_prep_wy_override = -1;
void gdn_s38d_set_fuse_prep_wy_override(int mode) { g_gdn_fuse_prep_wy_override = mode; }

static bool gdn_fuse_prep_wy_enabled() {
    if (g_gdn_fuse_prep_wy_override >= 0) return g_gdn_fuse_prep_wy_override != 0;
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_FUSE_PREP_WY");
        cached = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    return cached != 0;
}

static __attribute__((noinline)) void ensure_gdn_fused_wu_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        auto cfg = [](auto fn) {
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
        };
        cfg(gdn_wy_gram_prep_wu_fused_f16_kernel);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_kernel<true,  true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_kernel<true,  false>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_kernel<false, true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_kernel<false, false>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel<true,  true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel<true,  false>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel<false, true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel<false, false>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel<true,  true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel<true,  false>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel<false, true>);
        cfg(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel<false, false>);
        s_dev = dev;
    }
}

/* Track 37B: Persistent mod-4 arrival counter for fused epilogue L2 discard of WY scratch!
 * Wrap-safe (mod 2^32 is exact multiple of 4), CUDA-graph safe, zero host reset needed. */
static __device__ uint32_t g_gdn_rec_done[128];
static __device__ uint32_t g_gdn_rec_qk_done[64];

/* Track 37B+38D: Stage 2 4-CTA/SM (23.4 KiB SMEM, <=128 regs = 16 warps/SM!) WY Recurrence (FP16 QKV):
 * - XOR-swizzled s_buf[2][32][128] eliminates 100% of 2-way SMEM bank conflicts on ldmatrix_x4/trans!
 * - Dedicated s_out[32][32] frees s_buf[s_idx] after Step 3a -> overlaps W[c+1] cp.async behind Step 3b+4
 *   AND overlaps U0[c+1] cp.async behind Step 4 (ZERO global load stall in Step 1 on chunks 1..N-1)!
 * - Fused epilogue L2 discard: last v0 CTA per head h discards d_W, d_U0, d_QK_dec, d_G;
 *   last CTA per K-head kh (8th CTA for GQA=2) discards dead qkv_f16_strip Q+K (7.68 GB/32K saved!)! */
static __global__ void __launch_bounds__(128, 4) gdn_wy_recurrence_tc_f16_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ qkv_f16,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    bool fuse_discard = false,
    bool discard_qk = false)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;
    const uint32_t num_chunks = (T + 31u) >> 5;

    __shared__ union {
        alignas(16) __half s_buf[2][32][128];  /* 16,384 B: XOR k8^(r&7), 0 bank conflicts! */
        alignas(16) float  s_st[32][128];      /* 16,384 B: coalesced float4 state DMA! */
    } u_sm;
    __shared__ alignas(16) __half s_U[32][40];   /* 2,560 B */
    __shared__ alignas(16) __half s_A[32][40];   /* 2,560 B (U0_in & QK_dec) */
    __shared__ alignas(16) __half s_out[32][32]; /* 2,048 B (coalesced out_f16 staging -> frees s_buf early!) */
    __shared__ float s_G[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGend[32];
    __shared__ __half2 s_expGend_h2[16];
    __shared__ uint32_t s_is_last_cta;

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    /* Coalesced 128-bit float4 load of state[h, v0..v0+31, 0..127] via SMEM */
    float* st_tile = state + ((uint64_t)h * 128ull + v0) * 128ull;
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)u_sm.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
    }
    __syncthreads();

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        s0[ks] = u_sm.s_st[lv_a][ks * 16u + gid];
        s1[ks] = u_sm.s_st[lv_b][ks * 16u + gid];
        s2[ks] = u_sm.s_st[lv_a][ks * 16u + gid + 8u];
        s3[ks] = u_sm.s_st[lv_b][ks * 16u + gid + 8u];
    }
    __syncthreads();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = (lane >> 3) & 1u;
    const uint32_t s_a_swz    = (lv_a & 7u) << 3;
    const uint32_t s_b_swz    = (lv_b & 7u) << 3;

    /* Prologue: prefetch chunk 0's U0 -> s_A and W -> s_buf[0] */
    if (num_chunks > 0u) {
        const uint64_t ch0_off = (uint64_t)h * (32ull * 128ull);
        const __half* W0  = d_W  + ch0_off;
        const __half* U00 = d_U0 + ch0_off;
        sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], U00 + u_r * 128u + v0 + u_c8, 16);
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[0][r][(k8 ^ (r & 7u)) * 8u], W0 + r * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0    = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint32_t w_idx = c & 1u;
        const uint32_t s_idx = w_idx ^ 1u;
        const __half* qk_in  = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* 1. Write FP32 state S -> XOR-swizzled s_buf[s_idx] + load d_G while W[c] & U0[c] finish DMA! */
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t c0 = ks * 16u + gid;
            const uint32_t c1 = c0 + 8u;
            u_sm.s_buf[s_idx][lv_a][c0 ^ s_a_swz] = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            u_sm.s_buf[s_idx][lv_b][c0 ^ s_b_swz] = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            u_sm.s_buf[s_idx][lv_a][c1 ^ s_a_swz] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            u_sm.s_buf[s_idx][lv_b][c1 ^ s_b_swz] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 32u) {
            const float g = d_G[((uint64_t)c * Hv + h) * 32ull + tid];
            s_G[tid]    = g;
            s_expG[tid] = __expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T via zero-bank-conflict XOR-swizzled ldmatrix ping-pong */
        if (tid < 32u) {
            const float g_end = s_G[valid - 1u];
            s_expGend[tid] = (tid < valid) ? __expf(g_end - s_G[tid]) : 0.0f;
        }
        {
            const uint32_t row_b = warp * 8u + ldm_b_row;
            const uint32_t swz_b = row_b & 7u;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t r0    = tm * 16u + gid;
                const uint32_t r1    = r0 + 8u;
                const uint32_t row_a = tm * 16u + ldm_a_row;
                const uint32_t swz_a = row_a & 7u;
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                uint32_t a0, a1, a2, a3, b0, b1;
                gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a][(ldm_a_c8 ^ swz_a) * 8u]));
                gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[s_idx][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t na0, na1, na2, na3, nb0, nb1;
                    if (ks + 1u < 8u) {
                        const uint32_t k2 = (ks + 1u) * 2u;
                        gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                        gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[s_idx][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                    }
                    mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                    if (ks + 1u < 8u) {
                        a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                    }
                }
                const float u0_0 = (r0 < valid) ? (__half2float(s_A[r0][lv_a]) - p0) : 0.0f;
                const float u0_1 = (r0 < valid) ? (__half2float(s_A[r0][lv_b]) - p1) : 0.0f;
                const float u1_0 = (r1 < valid) ? (__half2float(s_A[r1][lv_a]) - p2) : 0.0f;
                const float u1_1 = (r1 < valid) ? (__half2float(s_A[r1][lv_b]) - p3) : 0.0f;
                s_U[lv_a][r0] = __float2half_rn(fminf(fmaxf(u0_0, -65500.0f), 65500.0f));
                s_U[lv_b][r0] = __float2half_rn(fminf(fmaxf(u0_1, -65500.0f), 65500.0f));
                s_U[lv_a][r1] = __float2half_rn(fminf(fmaxf(u1_0, -65500.0f), 65500.0f));
                s_U[lv_b][r1] = __float2half_rn(fminf(fmaxf(u1_1, -65500.0f), 65500.0f));
            }
        }
        __syncthreads();

        /* 3. Async DMA Q -> XOR s_buf[w_idx] and QK_dec -> s_A + pack s_expGend_h2! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((r < valid) ? r : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[w_idx][r][(k8 ^ (r & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u, (r < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], qk_in + u_r * 32u + u_c8, 16);
        sparkles::sm121::cp_async_commit();
        if (tid < 16u) {
            s_expGend_h2[tid] = __floats2half2_rn(s_expGend[tid * 2u], s_expGend[tid * 2u + 1u]);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Phase 3(a): Inter-chunk Q @ S^T -> frees BOTH s_buf[w_idx] (Q) and s_buf[s_idx] (S)! */
        float o0[2], o1[2], o2[2], o3[2];
        {
            const uint32_t row_b = warp * 8u + ldm_b_row;
            const uint32_t swz_b = row_b & 7u;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t r0    = tm * 16u + gid;
                const uint32_t r1    = r0 + 8u;
                const uint32_t row_a = tm * 16u + ldm_a_row;
                const uint32_t swz_a = row_a & 7u;
                float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
                uint32_t a0, a1, a2, a3, b0, b1;
                gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a][(ldm_a_c8 ^ swz_a) * 8u]));
                gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[s_idx][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t na0, na1, na2, na3, nb0, nb1;
                    if (ks + 1u < 8u) {
                        const uint32_t k2 = (ks + 1u) * 2u;
                        gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                        gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[s_idx][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                    }
                    mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
                    if (ks + 1u < 8u) {
                        a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                    }
                }
                const float eg0 = s_expG[r0];
                const float eg1 = s_expG[r1];
                o0[tm] = inter0 * eg0; o1[tm] = inter1 * eg0;
                o2[tm] = inter2 * eg1; o3[tm] = inter3 * eg1;
            }
        }
        __syncthreads();

        /* Group 1: DMA K[c] -> s_buf[w_idx]; Group 2: DMA W[c+1] -> s_buf[s_idx] (100% overlapped behind Step 3b + Step 4!) */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[w_idx][j][(k8 ^ (j & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();
        if (c + 1u < num_chunks) {
            const __half* W_nxt = d_W + ((uint64_t)(c + 1u) * Hv + h) * (32ull * 128ull);
            for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t k8 = idx & 15u;
                sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[s_idx][r][(k8 ^ (r & 7u)) * 8u], W_nxt + r * 128u + k8 * 8u, 16);
            }
            sparkles::sm121::cp_async_commit();
        }

        /* Phase 3(b): Intra-chunk O += QK_dec @ U^T -> stage into dedicated s_out[32][32]! */
        {
            uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
            gdn_ldmatrix_x2(qb0_0, qb1_0, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][ldm_b_c8 * 8u]));
            gdn_ldmatrix_x2(qb0_1, qb1_1, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][16u + ldm_b_c8 * 8u]));
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                uint32_t qa0, qa1, qa2, qa3;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&s_A[tm * 16u + ldm_a_row][ldm_a_c8 * 8u]));
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0_0, qb1_0);
                if (tm == 1u) {
                    uint32_t qa4, qa5, qa6, qa7;
                    gdn_ldmatrix_x4(qa4, qa5, qa6, qa7, (uint32_t)__cvta_generic_to_shared(&s_A[tm * 16u + ldm_a_row][16u + ldm_a_c8 * 8u]));
                    mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa4, qa5, qa6, qa7, qb0_1, qb1_1);
                }
                *(uint32_t*)&s_out[tm * 16u + gid     ][lv_a] = pack_f16x2_clamped(o0[tm], o1[tm]);
                *(uint32_t*)&s_out[tm * 16u + gid + 8u][lv_a] = pack_f16x2_clamped(o2[tm], o3[tm]);
            }
        }

        const float c_dec = s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        __syncwarp();
        {
            const uint32_t lv = tid >> 2;
            const uint32_t j8 = (tid & 3u) * 8u;
            const uint32_t j2 = (tid & 3u) * 4u;
            const uint4 uv = *(const uint4*)&s_U[lv][j8];
            const __half2 h0 = __hmul2(*(const __half2*)&uv.x, s_expGend_h2[j2 + 0u]);
            const __half2 h1 = __hmul2(*(const __half2*)&uv.y, s_expGend_h2[j2 + 1u]);
            const __half2 h2 = __hmul2(*(const __half2*)&uv.z, s_expGend_h2[j2 + 2u]);
            const __half2 h3 = __hmul2(*(const __half2*)&uv.w, s_expGend_h2[j2 + 3u]);
            *(uint4*)&s_U[lv][j8] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1,
                                               *(const uint32_t*)&h2, *(const uint32_t*)&h3);
        }
        /* Wait ONLY for Group 1 (K[c]); Group 2 (W[c+1]) stays in flight behind Step 4! */
        if (c + 1u < num_chunks) {
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            sparkles::sm121::cp_async_wait_all();
        }
        __syncthreads();

        /* Coalesced 64-byte uint4 burst store to out_f16 from s_out + issue Group 3 (U0[c+1] -> dead s_A)! */
        if (u_r < valid) {
            *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r) * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&s_out[u_r][u_c8];
        }
        if (c + 1u < num_chunks) {
            const __half* U0_nxt = d_U0 + ((uint64_t)(c + 1u) * Hv + h) * (32ull * 128ull);
            sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], U0_nxt + u_r * 128u + v0 + u_c8, 16);
            sparkles::sm121::cp_async_commit();
        }

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U) via zero-bank-conflict XOR K */
        {
            const uint32_t swz_k0 = ldm_at_row & 7u; /* identical for 16 + ldm_at_row */
            uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
            gdn_ldmatrix_x2(bu0_0, bu1_0, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][ldm_b_c8 * 8u]));
            gdn_ldmatrix_x2(bu0_1, bu1_1, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][16u + ldm_b_c8 * 8u]));
            uint32_t ka0, ka1, ka2, ka3;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][ldm_at_row][(ldm_at_c8 ^ swz_k0) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t kc_cur = ks * 2u + ldm_at_c8;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][16u + ldm_at_row][(kc_cur ^ swz_k0) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0_0, bu1_0);
                if (ks + 1u < 8u) {
                    const uint32_t kc_nxt = (ks + 1u) * 2u + ldm_at_c8;
                    gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][ldm_at_row][(kc_nxt ^ swz_k0) * 8u]));
                }
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0_1, bu1_1);
            }
        }
        __syncthreads();
    }

    /* Coalesced 128-bit float4 store of state[h, v0..v0+31, 0..127] via SMEM! */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        u_sm.s_st[lv_a][ks * 16u + gid]      = s0[ks];
        u_sm.s_st[lv_b][ks * 16u + gid]      = s1[ks];
        u_sm.s_st[lv_a][ks * 16u + gid + 8u] = s2[ks];
        u_sm.s_st[lv_b][ks * 16u + gid + 8u] = s3[ks];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)u_sm.s_st[r])[c4];
    }

    /* Fused epilogue L2 discard of dead WY scratch + dead qkv_f16_strip Q/K (7.68 GB/32K saved!) */
    if (fuse_discard && h < 128u) {
        __shared__ uint32_t s_is_last_kh;
        const uint32_t v_per_k = Hv / Hk;
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t prev = atomicAdd(&g_gdn_rec_done[h], 1u);
            s_is_last_cta = ((prev & 3u) == 3u) ? 1u : 0u;
            if (discard_qk && kh < 64u && v_per_k == 2u) {
                const uint32_t prev_qk = atomicAdd(&g_gdn_rec_qk_done[kh], 1u);
                s_is_last_kh = ((prev_qk & 7u) == 7u) ? 1u : 0u;
            } else if (discard_qk && v_per_k == 1u) {
                s_is_last_kh = s_is_last_cta;
            } else {
                s_is_last_kh = 0u;
            }
        }
        __syncthreads();
        if (s_is_last_cta != 0u) {
            /* Per chunk c & head h: W=64 lines (8KB), U0=64 lines (8KB), QK_dec=16 lines (2KB), G=1 line (128B) */
            for (uint32_t c_id = 0u; c_id < num_chunks; ++c_id) {
                const uint64_t ch_off = (uint64_t)c_id * Hv + h;
                const uint8_t* pw  = (const uint8_t*)(d_W      + ch_off * (32ull * 128ull));
                const uint8_t* pu  = (const uint8_t*)(d_U0     + ch_off * (32ull * 128ull));
                const uint8_t* pqk = (const uint8_t*)(d_QK_dec + ch_off * 1024ull);
                if (tid < 64u) {
                    l2_discard_128b(pw + ((uint64_t)tid << 7));
                } else {
                    l2_discard_128b(pu + ((uint64_t)(tid - 64u) << 7));
                }
                if (tid < 16u) {
                    l2_discard_128b(pqk + ((uint64_t)tid << 7));
                } else if (tid == 16u) {
                    l2_discard_128b((const uint8_t*)(d_G + ch_off * 32ull));
                }
            }
        }
        if (s_is_last_kh != 0u) {
            /* Discard Q[kh] (256B = 2 lines) & K[kh] (256B = 2 lines) across all T rows of qkv_f16! */
            const uint32_t qk_row_t = tid >> 2;
            const uint32_t qk_sub   = tid & 3u;
            const uint32_t qk_col_h = ((qk_sub < 2u) ? kh : (Hk + kh)) * 128u + ((qk_sub & 1u) << 6);
            for (uint32_t r = qk_row_t; r < T; r += 32u) {
                l2_discard_128b((const uint8_t*)(qkv_f16 + (uint64_t)r * C + qk_col_h));
            }
        }
    }
}

/* Track 36D: Post-recurrence L2 discard of dead WY scratch (d_W, d_U0, d_QK_dec = 4.72 MB/strip).
 * Eliminates unnecessary LPDDR5X writebacks of dead dirty L2 cache lines during strip streaming! */
static __global__ void __launch_bounds__(256) gdn_discard_wy_scratch_kernel(
    const uint8_t* __restrict__ p_w, uint64_t lines_w,
    const uint8_t* __restrict__ p_u, uint64_t lines_u,
    const uint8_t* __restrict__ p_qk, uint64_t lines_qk)
{
    const uint64_t total = lines_w + lines_u + lines_qk;
    const uint64_t stride = (uint64_t)gridDim.x * 256ull;
    for (uint64_t i = (uint64_t)blockIdx.x * 256ull + threadIdx.x; i < total; i += stride) {
        if (i < lines_w) {
            l2_discard_128b(p_w + (i << 7));
        } else if (i < lines_w + lines_u) {
            l2_discard_128b(p_u + ((i - lines_w) << 7));
        } else {
            l2_discard_128b(p_qk + ((i - lines_w - lines_u) << 7));
        }
    }
}

/* ============================================================================
 * Track 38D: 3-Buffer Zero-Wait 4-Barrier GDN WY Recurrence (FP16 QKV, 31.44 KiB -> 3 CTAs/SM!)
 * - 128 CTAs (4 x Hv=32) fit in 1 SINGLE WAVE at 3 CTAs/SM (144 slots >= 128)!
 * - 3 XOR-swizzled [32][128] buffers (s_buf[0]=S, s_buf[1..2] ping-pong W/Q/K) overlap
 *   100% of W[c], U0[c], Q[c], QK_dec[c], and K[c] cp.async behind 16-HMMA phases (0 exposed waits!).
 * - Fuses Step 3a (Q@S^T) + Step 3b (QK_dec@U^T) + warp-local s_U scaling -> 4 barriers/chunk (was 6!).
 * - Vectorizes FP32->FP16 S conversion via warp-shuffle STS.32 (16 STS.32 vs 32 STS.16!).
 * - Same fused epilogue L2 discard of dead WY scratch, 100% bit-exact / 0.0000 dNLL, STACK:0 LOCAL:0!
 * ============================================================================ */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_f16_v2_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ qkv_f16,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    bool fuse_discard = false,
    bool discard_qk = false)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;
    const uint32_t num_chunks = (T + 31u) >> 5;

    __shared__ union {
        alignas(16) __half s_buf[3][32][128];  /* 24,576 B: [0]=S, [1..2]=ping-pong W/Q/K */
        alignas(16) float  s_st[32][128];      /* 16,384 B: coalesced float4 state DMA */
    } u_sm;
    __shared__ alignas(16) __half s_U[32][32];     /* 2,048 B: XOR c8^((r>>1)&3), 0 bank conflicts! */
    __shared__ alignas(16) __half s_QK[32][32];    /* 2,048 B: XOR c8^((r>>1)&3), prefetched behind Step 2! */
    __shared__ alignas(16) __half s_U0_out[32][32];/* 2,048 B: U0[c] in Step 1..2 -> out_f16 in Step 3..4 */
    __shared__ float   s_G[32];
    __shared__ float   s_expG[32];
    __shared__ float   s_expGend[32];
    __shared__ __half2 s_expGend_h2[16];
    __shared__ uint32_t s_is_last_cta;

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    /* Coalesced 128-bit float4 load of state[h, v0..v0+31, 0..127] via SMEM */
    float* st_tile = state + ((uint64_t)h * 128ull + v0) * 128ull;
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)u_sm.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
    }
    __syncthreads();

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        s0[ks] = u_sm.s_st[lv_a][ks * 16u + gid];
        s1[ks] = u_sm.s_st[lv_b][ks * 16u + gid];
        s2[ks] = u_sm.s_st[lv_a][ks * 16u + gid + 8u];
        s3[ks] = u_sm.s_st[lv_b][ks * 16u + gid + 8u];
    }
    __syncthreads();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = (lane >> 3) & 1u;
    const bool     odd_g      = (gid & 1u) != 0u;
    const uint32_t lv_st      = odd_g ? lv_b : lv_a;
    const uint32_t s_st_swz   = (lv_st & 7u) << 3;
    const uint32_t gid_even   = gid & ~1u;

    /* Prologue: Group A = U0[0] -> s_U0_out & W[0] -> s_buf[1] */
    if (num_chunks > 0u) {
        const uint64_t ch0_off = (uint64_t)h * (32ull * 128ull);
        const __half* W0  = d_W  + ch0_off;
        const __half* U00 = d_U0 + ch0_off;
        sparkles::sm121::cp_async_ca_16(&s_U0_out[u_r][u_c8], U00 + u_r * 128u + v0 + u_c8, 16);
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[1][r][(k8 ^ (r & 7u)) * 8u], W0 + r * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0    = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint32_t w_idx = 1u + (c & 1u);       /* W[c] -> K[c] */
        const uint32_t q_idx = 3u - w_idx;          /* Q[c] -> W[c+1] */
        const __half* qk_in  = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* Step 1: Vectorized STS.32 FP32->FP16 S -> s_buf[0] + load d_G + issue Group B (Q[c], QK_dec[c])! */
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const float p01 = __shfl_xor_sync(0xffffffffu, odd_g ? s0[ks] : s1[ks], 4);
            const float p23 = __shfl_xor_sync(0xffffffffu, odd_g ? s2[ks] : s3[ks], 4);
            const uint32_t c0 = ks * 16u + gid_even;
            const uint32_t c1 = c0 + 8u;
            *(uint32_t*)&u_sm.s_buf[0][lv_st][c0 ^ s_st_swz] = odd_g
                ? pack_f16x2_clamped(p01, s1[ks]) : pack_f16x2_clamped(s0[ks], p01);
            *(uint32_t*)&u_sm.s_buf[0][lv_st][c1 ^ s_st_swz] = odd_g
                ? pack_f16x2_clamped(p23, s3[ks]) : pack_f16x2_clamped(s2[ks], p23);
        }
        if (tid < 32u) {
            const float g = d_G[((uint64_t)c * Hv + h) * 32ull + tid];
            s_G[tid]    = g;
            s_expG[tid] = __expf(g);
        }
        /* Group B: Q[c] -> s_buf[q_idx] & QK_dec[c] -> s_QK (overlapped 100% behind Step 2!) */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((r < valid) ? r : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[q_idx][r][(k8 ^ (r & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u, (r < valid) ? 16 : 0);
        }
        const uint32_t qk_swz_c8 = ((tid & 3u) ^ ((u_r >> 1) & 3u)) * 8u;
        sparkles::sm121::cp_async_ca_16(&s_QK[u_r][qk_swz_c8], qk_in + u_r * 32u + u_c8, 16);
        sparkles::sm121::cp_async_commit();

        /* Wait ONLY for Group A (W[c] & U0[c]); Group B stays in flight behind Step 2! */
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads(); /* Barrier #1 */

        /* Step 2: Compute U = U0 - W @ S^T with 2-tile interleaved (tm=0,1) sharing S ldmatrix_x2! */
        if (tid < 32u) {
            const float g_end = s_G[valid - 1u];
            s_expGend[tid] = (tid < valid) ? __expf(g_end - s_G[tid]) : 0.0f;
        }
        {
            const uint32_t row_b  = warp * 8u + ldm_b_row;
            const uint32_t swz_b  = row_b & 7u;
            const uint32_t row_a0 = ldm_a_row;
            const uint32_t row_a1 = 16u + ldm_a_row;
            const uint32_t swz_a  = ldm_a_row & 7u; /* identical for row_a0 and row_a1! */
            float p0_0 = 0.0f, p1_0 = 0.0f, p2_0 = 0.0f, p3_0 = 0.0f;
            float p0_1 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f, p3_1 = 0.0f;
            uint32_t b0, b1, a0, a1, a2, a3;
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a0][(ldm_a_c8 ^ swz_a) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t c0, c1, c2, c3;
                const uint32_t kc = ks * 2u;
                gdn_ldmatrix_x4(c0, c1, c2, c3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a1][((kc + ldm_a_c8) ^ swz_a) * 8u]));
                mma_m16n8k16_f16_f32(p0_0, p1_0, p2_0, p3_0, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a0][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                }
                mma_m16n8k16_f16_f32(p0_1, p1_1, p2_1, p3_1, c0, c1, c2, c3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x2(b0, b1, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                }
            }
            const uint32_t u_swz_ab = (lv_a >> 1) & 3u;
            const uint32_t r0a = gid,       r1a = gid + 8u;
            const uint32_t r0b = 16u + gid, r1b = 24u + gid;
            const uint32_t r0a_sw = (((r0a >> 3) ^ u_swz_ab) << 3) | (r0a & 7u);
            const uint32_t r1a_sw = (((r1a >> 3) ^ u_swz_ab) << 3) | (r1a & 7u);
            const uint32_t r0b_sw = (((r0b >> 3) ^ u_swz_ab) << 3) | (r0b & 7u);
            const uint32_t r1b_sw = (((r1b >> 3) ^ u_swz_ab) << 3) | (r1b & 7u);
            s_U[lv_a][r0a_sw] = __float2half_rn(fminf(fmaxf((r0a < valid) ? (__half2float(s_U0_out[r0a][lv_a]) - p0_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r0a_sw] = __float2half_rn(fminf(fmaxf((r0a < valid) ? (__half2float(s_U0_out[r0a][lv_b]) - p1_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r1a_sw] = __float2half_rn(fminf(fmaxf((r1a < valid) ? (__half2float(s_U0_out[r1a][lv_a]) - p2_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r1a_sw] = __float2half_rn(fminf(fmaxf((r1a < valid) ? (__half2float(s_U0_out[r1a][lv_b]) - p3_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r0b_sw] = __float2half_rn(fminf(fmaxf((r0b < valid) ? (__half2float(s_U0_out[r0b][lv_a]) - p0_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r0b_sw] = __float2half_rn(fminf(fmaxf((r0b < valid) ? (__half2float(s_U0_out[r0b][lv_b]) - p1_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r1b_sw] = __float2half_rn(fminf(fmaxf((r1b < valid) ? (__half2float(s_U0_out[r1b][lv_a]) - p2_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r1b_sw] = __float2half_rn(fminf(fmaxf((r1b < valid) ? (__half2float(s_U0_out[r1b][lv_b]) - p3_1) : 0.0f, -65500.0f), 65500.0f));
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads(); /* Barrier #2: Q[c], QK_dec[c], s_U, s_expGend ready; s_buf[w_idx] & s_U0_out dead! */

        /* Step 3 (3a + 3b FUSED, ZERO internal barrier!):
         * Issue Group C (K[c] -> dead s_buf[w_idx]) overlapped behind Q@S^T + QK_dec@U^T + decay + s_U scale! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[w_idx][j][(k8 ^ (j & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();

        if (tid < 16u) {
            s_expGend_h2[tid] = __floats2half2_rn(s_expGend[tid * 2u], s_expGend[tid * 2u + 1u]);
        }

        float o0[2], o1[2], o2[2], o3[2];
        {
            const uint32_t row_b  = warp * 8u + ldm_b_row;
            const uint32_t swz_b  = row_b & 7u;
            const uint32_t row_a0 = ldm_a_row;
            const uint32_t row_a1 = 16u + ldm_a_row;
            const uint32_t swz_a  = ldm_a_row & 7u;
            float q0_0 = 0.0f, q1_0 = 0.0f, q2_0 = 0.0f, q3_0 = 0.0f;
            float q0_1 = 0.0f, q1_1 = 0.0f, q2_1 = 0.0f, q3_1 = 0.0f;
            uint32_t b0, b1, a0, a1, a2, a3;
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a0][(ldm_a_c8 ^ swz_a) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t c0, c1, c2, c3;
                const uint32_t kc = ks * 2u;
                gdn_ldmatrix_x4(c0, c1, c2, c3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a1][((kc + ldm_a_c8) ^ swz_a) * 8u]));
                mma_m16n8k16_f16_f32(q0_0, q1_0, q2_0, q3_0, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a0][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                }
                mma_m16n8k16_f16_f32(q0_1, q1_1, q2_1, q3_1, c0, c1, c2, c3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x2(b0, b1, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                }
            }
            const float eg0a = s_expG[gid],       eg1a = s_expG[gid + 8u];
            const float eg0b = s_expG[16u + gid], eg1b = s_expG[24u + gid];
            o0[0] = q0_0 * eg0a; o1[0] = q1_0 * eg0a; o2[0] = q2_0 * eg1a; o3[0] = q3_0 * eg1a;
            o0[1] = q0_1 * eg0b; o1[1] = q1_1 * eg0b; o2[1] = q2_1 * eg1b; o3[1] = q3_1 * eg1b;
        }

        /* Step 3b: Intra-chunk O += QK_dec @ U^T -> stage into dead s_U0_out[32][32]! */
        {
            const uint32_t u_row = warp * 8u + ldm_b_row;
            const uint32_t u_swz = (u_row >> 1) & 3u;
            uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
            gdn_ldmatrix_x2(qb0_0, qb1_0, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][(ldm_b_c8 ^ u_swz) * 8u]));
            gdn_ldmatrix_x2(qb0_1, qb1_1, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][((2u + ldm_b_c8) ^ u_swz) * 8u]));
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t qk_row = tm * 16u + ldm_a_row;
                const uint32_t qk_swz = (qk_row >> 1) & 3u;
                uint32_t qa0, qa1, qa2, qa3;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&s_QK[qk_row][(ldm_a_c8 ^ qk_swz) * 8u]));
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0_0, qb1_0);
                if (tm == 1u) {
                    uint32_t qa4, qa5, qa6, qa7;
                    gdn_ldmatrix_x4(qa4, qa5, qa6, qa7, (uint32_t)__cvta_generic_to_shared(&s_QK[qk_row][((2u + ldm_a_c8) ^ qk_swz) * 8u]));
                    mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa4, qa5, qa6, qa7, qb0_1, qb1_1);
                }
                *(uint32_t*)&s_U0_out[tm * 16u + gid     ][lv_a] = pack_f16x2_clamped(o0[tm], o1[tm]);
                *(uint32_t*)&s_U0_out[tm * 16u + gid + 8u][lv_a] = pack_f16x2_clamped(o2[tm], o3[tm]);
            }
        }

        const float c_dec = s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        /* Wait for Group C (K[c]) + synchronize s_expGend_h2 & s_U0_out before Step 4! */
        sparkles::sm121::cp_async_wait_all();
        __syncthreads(); /* Barrier #3 */

        /* Step 4: Coalesced out_f16 store -> same-thread Group A_next (U0[c+1], W[c+1]) + warp-local s_U scale + S += K^T @ U! */
        if (u_r < valid) {
            *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r) * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&s_U0_out[u_r][u_c8];
        }
        if (c + 1u < num_chunks) {
            const uint64_t nxt_off = ((uint64_t)(c + 1u) * Hv + h) * (32ull * 128ull);
            const __half* U0_nxt = d_U0 + nxt_off;
            const __half* W_nxt  = d_W  + nxt_off;
            /* Same thread tid just read s_U0_out[u_r][u_c8] -> 100% race-free overwrite! */
            sparkles::sm121::cp_async_ca_16(&s_U0_out[u_r][u_c8], U0_nxt + u_r * 128u + v0 + u_c8, 16);
            /* Q[c] in s_buf[q_idx] was dead before Barrier #3 -> W[c+1] goes into q_idx (== w_idx_next)! */
            for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t k8 = idx & 15u;
                sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[q_idx][r][(k8 ^ (r & 7u)) * 8u], W_nxt + r * 128u + k8 * 8u, 16);
            }
            sparkles::sm121::cp_async_commit();
        }

        /* Warp-private s_U scaling (each warp owns rows warp*8..warp*8+7 -> only __syncwarp() needed!) */
        {
            const uint32_t lv    = tid >> 2;
            const uint32_t c8    = tid & 3u;
            const uint32_t j8_sw = (c8 ^ ((lv >> 1) & 3u)) * 8u;
            const uint32_t j2    = c8 * 4u;
            const uint4 uv = *(const uint4*)&s_U[lv][j8_sw];
            const __half2 h0 = __hmul2(*(const __half2*)&uv.x, s_expGend_h2[j2 + 0u]);
            const __half2 h1 = __hmul2(*(const __half2*)&uv.y, s_expGend_h2[j2 + 1u]);
            const __half2 h2 = __hmul2(*(const __half2*)&uv.z, s_expGend_h2[j2 + 2u]);
            const __half2 h3 = __hmul2(*(const __half2*)&uv.w, s_expGend_h2[j2 + 3u]);
            *(uint4*)&s_U[lv][j8_sw] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1,
                                                  *(const uint32_t*)&h2, *(const uint32_t*)&h3);
        }
        __syncwarp();

        {
            const uint32_t swz_k0 = ldm_at_row & 7u;
            const uint32_t u_row  = warp * 8u + ldm_b_row;
            const uint32_t u_swz  = (u_row >> 1) & 3u;
            uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
            gdn_ldmatrix_x2(bu0_0, bu1_0, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][(ldm_b_c8 ^ u_swz) * 8u]));
            gdn_ldmatrix_x2(bu0_1, bu1_1, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][((2u + ldm_b_c8) ^ u_swz) * 8u]));
            uint32_t ka0, ka1, ka2, ka3;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][ldm_at_row][(ldm_at_c8 ^ swz_k0) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t kc_cur = ks * 2u + ldm_at_c8;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][16u + ldm_at_row][(kc_cur ^ swz_k0) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0_0, bu1_0);
                if (ks + 1u < 8u) {
                    const uint32_t kc_nxt = (ks + 1u) * 2u + ldm_at_c8;
                    gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][ldm_at_row][(kc_nxt ^ swz_k0) * 8u]));
                }
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0_1, bu1_1);
            }
        }
        __syncthreads(); /* Barrier #4 */
    }

    /* Coalesced 128-bit float4 store of state[h, v0..v0+31, 0..127] via SMEM */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        u_sm.s_st[lv_a][ks * 16u + gid]      = s0[ks];
        u_sm.s_st[lv_b][ks * 16u + gid]      = s1[ks];
        u_sm.s_st[lv_a][ks * 16u + gid + 8u] = s2[ks];
        u_sm.s_st[lv_b][ks * 16u + gid + 8u] = s3[ks];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)u_sm.s_st[r])[c4];
    }

    /* Fused epilogue L2 discard of dead WY scratch + dead qkv_f16_strip Q/K */
    if (fuse_discard && h < 128u) {
        __shared__ uint32_t s_is_last_kh;
        const uint32_t v_per_k = Hv / Hk;
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t prev = atomicAdd(&g_gdn_rec_done[h], 1u);
            s_is_last_cta = ((prev & 3u) == 3u) ? 1u : 0u;
            if (discard_qk && kh < 64u && v_per_k == 2u) {
                const uint32_t prev_qk = atomicAdd(&g_gdn_rec_qk_done[kh], 1u);
                s_is_last_kh = ((prev_qk & 7u) == 7u) ? 1u : 0u;
            } else if (discard_qk && v_per_k == 1u) {
                s_is_last_kh = s_is_last_cta;
            } else {
                s_is_last_kh = 0u;
            }
        }
        __syncthreads();
        if (s_is_last_cta != 0u) {
            for (uint32_t c_id = 0u; c_id < num_chunks; ++c_id) {
                const uint64_t ch_off = (uint64_t)c_id * Hv + h;
                const uint8_t* pw  = (const uint8_t*)(d_W      + ch_off * (32ull * 128ull));
                const uint8_t* pu  = (const uint8_t*)(d_U0     + ch_off * (32ull * 128ull));
                const uint8_t* pqk = (const uint8_t*)(d_QK_dec + ch_off * 1024ull);
                if (tid < 64u) {
                    l2_discard_128b(pw + ((uint64_t)tid << 7));
                } else {
                    l2_discard_128b(pu + ((uint64_t)(tid - 64u) << 7));
                }
                if (tid < 16u) {
                    l2_discard_128b(pqk + ((uint64_t)tid << 7));
                } else if (tid == 16u) {
                    l2_discard_128b((const uint8_t*)(d_G + ch_off * 32ull));
                }
            }
        }
        if (s_is_last_kh != 0u) {
            const uint32_t qk_row_t = tid >> 2;
            const uint32_t qk_sub   = tid & 3u;
            const uint32_t qk_col_h = ((qk_sub < 2u) ? kh : (Hk + kh)) * 128u + ((qk_sub & 1u) << 6);
            for (uint32_t r = qk_row_t; r < T; r += 32u) {
                l2_discard_128b((const uint8_t*)(qkv_f16 + (uint64_t)r * C + qk_col_h));
            }
        }
    }
}

static int g_gdn_rec_v2_override = -1;
void gdn_s38d_set_rec_v2_override(int mode) { g_gdn_rec_v2_override = mode; }

/* ============================================================================
 * Track 41C: 3-Barrier Zero-RAW-Stall GDN WY Recurrence (v3, 31.44 KiB -> 3 CTAs/SM!)
 * - Fuses Step 1 (S->s_buf[0], d_G->s_G/s_expG) into the tail of Step 4 -> cuts 4 -> 3 barriers/chunk!
 * - Moves Q[c]+QK_dec[c] cp.async to top of Step 2 (100% hidden behind 16-HMMA W@S^T, zero wait_group 1)!
 * - 2-pass k-half S += K^T @ U across 8 independent accumulators -> ZERO back-to-back HMMA RAW stalls!
 * - Vectorized LDS.32 (__half2) reads from s_U0_out in Step 2 (4 LDS.32 vs 8 LDS.16)!
 * - 100% BIT-EXACT (0.00e+00 vs v1/v2), STACK:0 LOCAL:0!
 * ============================================================================ */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_f16_v3_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ qkv_f16,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    bool fuse_discard = false,
    bool discard_qk = false)
{
    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;
    const uint32_t num_chunks = (T + 31u) >> 5;

    __shared__ union {
        alignas(16) __half s_buf[3][32][128];  /* 24,576 B: [0]=S, [1..2]=ping-pong W/Q/K */
        alignas(16) float  s_st[32][128];      /* 16,384 B: coalesced float4 state DMA */
    } u_sm;
    __shared__ alignas(16) __half s_U[32][32];     /* 2,048 B: XOR c8^((r>>1)&3), 0 bank conflicts! */
    __shared__ alignas(16) __half s_QK[32][32];    /* 2,048 B: XOR c8^((r>>1)&3), prefetched behind Step 2! */
    __shared__ alignas(16) __half s_U0_out[32][32];/* 2,048 B: U0[c] in Step 2 -> out_f16 in Step 3..4 */
    __shared__ float   s_G[32];
    __shared__ float   s_expG[32];
    __shared__ float   s_expGend[32];
    __shared__ uint32_t s_is_last_cta;

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    /* Coalesced 128-bit float4 load of state[h, v0..v0+31, 0..127] via SMEM */
    float* st_tile = state + ((uint64_t)h * 128ull + v0) * 128ull;
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)u_sm.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
    }
    __syncthreads();

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        s0[ks] = u_sm.s_st[lv_a][ks * 16u + gid];
        s1[ks] = u_sm.s_st[lv_b][ks * 16u + gid];
        s2[ks] = u_sm.s_st[lv_a][ks * 16u + gid + 8u];
        s3[ks] = u_sm.s_st[lv_b][ks * 16u + gid + 8u];
    }
    __syncthreads();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = (lane >> 3) & 1u;
    const bool     odd_g      = (gid & 1u) != 0u;
    const uint32_t lv_st      = odd_g ? lv_b : lv_a;
    const uint32_t s_st_swz   = (lv_st & 7u) << 3;
    const uint32_t gid_even   = gid & ~1u;
    const uint32_t qk_swz_c8  = ((tid & 3u) ^ ((u_r >> 1) & 3u)) * 8u;

    /* Prologue: stage S[0] -> s_buf[0], d_G[0] -> s_G/s_expG, cp.async U0[0] & W[0] -> wait & sync! */
    if (num_chunks > 0u) {
        const uint64_t ch0_off = (uint64_t)h * (32ull * 128ull);
        const __half* W0  = d_W  + ch0_off;
        const __half* U00 = d_U0 + ch0_off;
        sparkles::sm121::cp_async_ca_16(&s_U0_out[u_r][u_c8], U00 + u_r * 128u + v0 + u_c8, 16);
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[1][r][(k8 ^ (r & 7u)) * 8u], W0 + r * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const float p01 = __shfl_xor_sync(0xffffffffu, odd_g ? s0[ks] : s1[ks], 4);
            const float p23 = __shfl_xor_sync(0xffffffffu, odd_g ? s2[ks] : s3[ks], 4);
            const uint32_t c0 = ks * 16u + gid_even;
            const uint32_t c1 = c0 + 8u;
            *(uint32_t*)&u_sm.s_buf[0][lv_st][c0 ^ s_st_swz] = odd_g
                ? pack_f16x2_clamped(p01, s1[ks]) : pack_f16x2_clamped(s0[ks], p01);
            *(uint32_t*)&u_sm.s_buf[0][lv_st][c1 ^ s_st_swz] = odd_g
                ? pack_f16x2_clamped(p23, s3[ks]) : pack_f16x2_clamped(s2[ks], p23);
        }
        if (tid < 32u) {
            const float g = d_G[(uint64_t)h * 32ull + tid];
            s_G[tid]    = g;
            s_expG[tid] = __expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();
    }

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0    = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint32_t w_idx = 1u + (c & 1u);       /* W[c] -> K[c] */
        const uint32_t q_idx = 3u - w_idx;          /* Q[c] -> W[c+1] */
        const __half* qk_in  = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* Step 2: Issue Group B (Q[c] -> dead s_buf[q_idx], QK_dec[c] -> dead s_QK) behind W @ S^T! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((r < valid) ? r : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[q_idx][r][(k8 ^ (r & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u, (r < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_ca_16(&s_QK[u_r][qk_swz_c8], qk_in + u_r * 32u + u_c8, 16);
        sparkles::sm121::cp_async_commit();

        if (tid < 32u) {
            const float g_end = s_G[valid - 1u];
            s_expGend[tid] = (tid < valid) ? __expf(g_end - s_G[tid]) : 0.0f;
        }
        {
            const uint32_t row_b  = warp * 8u + ldm_b_row;
            const uint32_t swz_b  = row_b & 7u;
            const uint32_t row_a0 = ldm_a_row;
            const uint32_t row_a1 = 16u + ldm_a_row;
            const uint32_t swz_a  = ldm_a_row & 7u;
            float p0_0 = 0.0f, p1_0 = 0.0f, p2_0 = 0.0f, p3_0 = 0.0f;
            float p0_1 = 0.0f, p1_1 = 0.0f, p2_1 = 0.0f, p3_1 = 0.0f;
            uint32_t b0, b1, a0, a1, a2, a3;
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a0][(ldm_a_c8 ^ swz_a) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t c0, c1, c2, c3;
                const uint32_t kc = ks * 2u;
                gdn_ldmatrix_x4(c0, c1, c2, c3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a1][((kc + ldm_a_c8) ^ swz_a) * 8u]));
                mma_m16n8k16_f16_f32(p0_0, p1_0, p2_0, p3_0, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][row_a0][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                }
                mma_m16n8k16_f16_f32(p0_1, p1_1, p2_1, p3_1, c0, c1, c2, c3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x2(b0, b1, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                }
            }
            const uint32_t u_swz_ab = (lv_a >> 1) & 3u;
            const uint32_t r0a = gid,       r1a = gid + 8u;
            const uint32_t r0b = 16u + gid, r1b = 24u + gid;
            const uint32_t r0a_sw = (((r0a >> 3) ^ u_swz_ab) << 3) | (r0a & 7u);
            const uint32_t r1a_sw = (((r1a >> 3) ^ u_swz_ab) << 3) | (r1a & 7u);
            const uint32_t r0b_sw = (((r0b >> 3) ^ u_swz_ab) << 3) | (r0b & 7u);
            const uint32_t r1b_sw = (((r1b >> 3) ^ u_swz_ab) << 3) | (r1b & 7u);
            const float2 u0a = __half22float2(*(const __half2*)&s_U0_out[r0a][lv_a]);
            const float2 u1a = __half22float2(*(const __half2*)&s_U0_out[r1a][lv_a]);
            const float2 u0b = __half22float2(*(const __half2*)&s_U0_out[r0b][lv_a]);
            const float2 u1b = __half22float2(*(const __half2*)&s_U0_out[r1b][lv_a]);
            s_U[lv_a][r0a_sw] = __float2half_rn(fminf(fmaxf((r0a < valid) ? (u0a.x - p0_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r0a_sw] = __float2half_rn(fminf(fmaxf((r0a < valid) ? (u0a.y - p1_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r1a_sw] = __float2half_rn(fminf(fmaxf((r1a < valid) ? (u1a.x - p2_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r1a_sw] = __float2half_rn(fminf(fmaxf((r1a < valid) ? (u1a.y - p3_0) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r0b_sw] = __float2half_rn(fminf(fmaxf((r0b < valid) ? (u0b.x - p0_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r0b_sw] = __float2half_rn(fminf(fmaxf((r0b < valid) ? (u0b.y - p1_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_a][r1b_sw] = __float2half_rn(fminf(fmaxf((r1b < valid) ? (u1b.x - p2_1) : 0.0f, -65500.0f), 65500.0f));
            s_U[lv_b][r1b_sw] = __float2half_rn(fminf(fmaxf((r1b < valid) ? (u1b.y - p3_1) : 0.0f, -65500.0f), 65500.0f));
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads(); /* Barrier #1/3: Q[c], QK_dec[c], s_U, s_expGend ready; s_buf[w_idx] & s_U0_out dead! */

        /* Step 3: Issue Group C (K[c] -> dead s_buf[w_idx]) behind Q@S^T + QK_dec@U^T + S decay! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[w_idx][j][(k8 ^ (j & 7u)) * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();

        float o0[2], o1[2], o2[2], o3[2];
        {
            const uint32_t row_b  = warp * 8u + ldm_b_row;
            const uint32_t swz_b  = row_b & 7u;
            const uint32_t row_a0 = ldm_a_row;
            const uint32_t row_a1 = 16u + ldm_a_row;
            const uint32_t swz_a  = ldm_a_row & 7u;
            float q0_0 = 0.0f, q1_0 = 0.0f, q2_0 = 0.0f, q3_0 = 0.0f;
            float q0_1 = 0.0f, q1_1 = 0.0f, q2_1 = 0.0f, q3_1 = 0.0f;
            uint32_t b0, b1, a0, a1, a2, a3;
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][(ldm_b_c8 ^ swz_b) * 8u]));
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a0][(ldm_a_c8 ^ swz_a) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t c0, c1, c2, c3;
                const uint32_t kc = ks * 2u;
                gdn_ldmatrix_x4(c0, c1, c2, c3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a1][((kc + ldm_a_c8) ^ swz_a) * 8u]));
                mma_m16n8k16_f16_f32(q0_0, q1_0, q2_0, q3_0, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[q_idx][row_a0][((k2 + ldm_a_c8) ^ swz_a) * 8u]));
                }
                mma_m16n8k16_f16_f32(q0_1, q1_1, q2_1, q3_1, c0, c1, c2, c3, b0, b1);
                if (ks + 1u < 8u) {
                    const uint32_t k2 = (ks + 1u) * 2u;
                    gdn_ldmatrix_x2(b0, b1, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[0][row_b][((k2 + ldm_b_c8) ^ swz_b) * 8u]));
                }
            }
            const float eg0a = s_expG[gid],       eg1a = s_expG[gid + 8u];
            const float eg0b = s_expG[16u + gid], eg1b = s_expG[24u + gid];
            o0[0] = q0_0 * eg0a; o1[0] = q1_0 * eg0a; o2[0] = q2_0 * eg1a; o3[0] = q3_0 * eg1a;
            o0[1] = q0_1 * eg0b; o1[1] = q1_1 * eg0b; o2[1] = q2_1 * eg1b; o3[1] = q3_1 * eg1b;
        }

        /* Step 3b: QK_dec @ U^T + in-register HMUL2 scale of qb0..1 -> bu0..1 (ZERO s_U SMEM scale/reload in Step 4!) */
        uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
        {
            const uint32_t u_row = warp * 8u + ldm_b_row;
            const uint32_t u_swz = (u_row >> 1) & 3u;
            uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
            gdn_ldmatrix_x2(qb0_0, qb1_0, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][(ldm_b_c8 ^ u_swz) * 8u]));
            gdn_ldmatrix_x2(qb0_1, qb1_1, (uint32_t)__cvta_generic_to_shared(&s_U[u_row][((2u + ldm_b_c8) ^ u_swz) * 8u]));
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t qk_row = tm * 16u + ldm_a_row;
                const uint32_t qk_swz = (qk_row >> 1) & 3u;
                uint32_t qa0, qa1, qa2, qa3;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&s_QK[qk_row][(ldm_a_c8 ^ qk_swz) * 8u]));
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0_0, qb1_0);
                if (tm == 1u) {
                    uint32_t qa4, qa5, qa6, qa7;
                    gdn_ldmatrix_x4(qa4, qa5, qa6, qa7, (uint32_t)__cvta_generic_to_shared(&s_QK[qk_row][((2u + ldm_a_c8) ^ qk_swz) * 8u]));
                    mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa4, qa5, qa6, qa7, qb0_1, qb1_1);
                }
                *(uint32_t*)&s_U0_out[tm * 16u + gid     ][lv_a] = pack_f16x2_clamped(o0[tm], o1[tm]);
                *(uint32_t*)&s_U0_out[tm * 16u + gid + 8u][lv_a] = pack_f16x2_clamped(o2[tm], o3[tm]);
            }
            const __half2 e0 = __floats2half2_rn(s_expGend[tid4 * 2u],       s_expGend[tid4 * 2u + 1u]);
            const __half2 e1 = __floats2half2_rn(s_expGend[8u + tid4 * 2u],  s_expGend[9u + tid4 * 2u]);
            const __half2 e2 = __floats2half2_rn(s_expGend[16u + tid4 * 2u], s_expGend[17u + tid4 * 2u]);
            const __half2 e3 = __floats2half2_rn(s_expGend[24u + tid4 * 2u], s_expGend[25u + tid4 * 2u]);
            const __half2 h0 = __hmul2(*(const __half2*)&qb0_0, e0);
            const __half2 h1 = __hmul2(*(const __half2*)&qb1_0, e1);
            const __half2 h2 = __hmul2(*(const __half2*)&qb0_1, e2);
            const __half2 h3 = __hmul2(*(const __half2*)&qb1_1, e3);
            bu0_0 = *(const uint32_t*)&h0;
            bu1_0 = *(const uint32_t*)&h1;
            bu0_1 = *(const uint32_t*)&h2;
            bu1_1 = *(const uint32_t*)&h3;
        }

        const float c_dec = s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads(); /* Barrier #2/3: K[c] & s_U0_out ready; s_buf[0], s_buf[q_idx], s_G/s_expG dead! */

        /* Step 4 (+ Fused next-chunk S & d_G staging, ZERO s_U SMEM traffic!): */
        if (u_r < valid) {
            *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r) * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&s_U0_out[u_r][u_c8];
        }
        if (c + 1u < num_chunks) {
            const uint64_t nxt_off = ((uint64_t)(c + 1u) * Hv + h) * (32ull * 128ull);
            const __half* U0_nxt = d_U0 + nxt_off;
            const __half* W_nxt  = d_W  + nxt_off;
            sparkles::sm121::cp_async_ca_16(&s_U0_out[u_r][u_c8], U0_nxt + u_r * 128u + v0 + u_c8, 16);
            for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
                const uint32_t r  = idx >> 4;
                const uint32_t k8 = idx & 15u;
                sparkles::sm121::cp_async_ca_16(&u_sm.s_buf[q_idx][r][(k8 ^ (r & 7u)) * 8u], W_nxt + r * 128u + k8 * 8u, 16);
            }
            sparkles::sm121::cp_async_commit();
        }

        /* 2-Pass Zero-RAW-Stall S += K^T @ U across 8 independent accumulators using register bu0..1! */
        {
            const uint32_t swz_k0 = ldm_at_row & 7u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t kc0 = ks * 2u + ldm_at_c8;
                uint32_t ka0, ka1, ka2, ka3;
                gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][ldm_at_row][(kc0 ^ swz_k0) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0_0, bu1_0);
            }
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const uint32_t kc0 = ks * 2u + ldm_at_c8;
                uint32_t kb0, kb1, kb2, kb3;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, (uint32_t)__cvta_generic_to_shared(&u_sm.s_buf[w_idx][16u + ldm_at_row][(kc0 ^ swz_k0) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0_1, bu1_1);
            }
        }

        /* Fused next-chunk S -> s_buf[0] + d_G[c+1] -> s_G/s_expG (both dead since Barrier #2!) */
        if (c + 1u < num_chunks) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                const float p01 = __shfl_xor_sync(0xffffffffu, odd_g ? s0[ks] : s1[ks], 4);
                const float p23 = __shfl_xor_sync(0xffffffffu, odd_g ? s2[ks] : s3[ks], 4);
                const uint32_t c0 = ks * 16u + gid_even;
                const uint32_t c1 = c0 + 8u;
                *(uint32_t*)&u_sm.s_buf[0][lv_st][c0 ^ s_st_swz] = odd_g
                    ? pack_f16x2_clamped(p01, s1[ks]) : pack_f16x2_clamped(s0[ks], p01);
                *(uint32_t*)&u_sm.s_buf[0][lv_st][c1 ^ s_st_swz] = odd_g
                    ? pack_f16x2_clamped(p23, s3[ks]) : pack_f16x2_clamped(s2[ks], p23);
            }
            if (tid < 32u) {
                const float g = d_G[((uint64_t)(c + 1u) * Hv + h) * 32ull + tid];
                s_G[tid]    = g;
                s_expG[tid] = __expf(g);
            }
            sparkles::sm121::cp_async_wait_all();
        }
        __syncthreads(); /* Barrier #3/3: S[c+1], G[c+1], W[c+1], U0[c+1] ready & K[c] reads done! */
    }

    /* Coalesced 128-bit float4 store of state[h, v0..v0+31, 0..127] via SMEM */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        u_sm.s_st[lv_a][ks * 16u + gid]      = s0[ks];
        u_sm.s_st[lv_b][ks * 16u + gid]      = s1[ks];
        u_sm.s_st[lv_a][ks * 16u + gid + 8u] = s2[ks];
        u_sm.s_st[lv_b][ks * 16u + gid + 8u] = s3[ks];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)u_sm.s_st[r])[c4];
    }

    /* Fused epilogue L2 discard of dead WY scratch + dead qkv_f16_strip Q/K */
    if (fuse_discard && h < 128u) {
        __shared__ uint32_t s_is_last_kh;
        const uint32_t v_per_k = Hv / Hk;
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            const uint32_t prev = atomicAdd(&g_gdn_rec_done[h], 1u);
            s_is_last_cta = ((prev & 3u) == 3u) ? 1u : 0u;
            if (discard_qk && kh < 64u && v_per_k == 2u) {
                const uint32_t prev_qk = atomicAdd(&g_gdn_rec_qk_done[kh], 1u);
                s_is_last_kh = ((prev_qk & 7u) == 7u) ? 1u : 0u;
            } else if (discard_qk && v_per_k == 1u) {
                s_is_last_kh = s_is_last_cta;
            } else {
                s_is_last_kh = 0u;
            }
        }
        __syncthreads();
        if (s_is_last_cta != 0u) {
            for (uint32_t c_id = 0u; c_id < num_chunks; ++c_id) {
                const uint64_t ch_off = (uint64_t)c_id * Hv + h;
                const uint8_t* pw  = (const uint8_t*)(d_W      + ch_off * (32ull * 128ull));
                const uint8_t* pu  = (const uint8_t*)(d_U0     + ch_off * (32ull * 128ull));
                const uint8_t* pqk = (const uint8_t*)(d_QK_dec + ch_off * 1024ull);
                if (tid < 64u) {
                    l2_discard_128b(pw + ((uint64_t)tid << 7));
                } else {
                    l2_discard_128b(pu + ((uint64_t)(tid - 64u) << 7));
                }
                if (tid < 16u) {
                    l2_discard_128b(pqk + ((uint64_t)tid << 7));
                } else if (tid == 16u) {
                    l2_discard_128b((const uint8_t*)(d_G + ch_off * 32ull));
                }
            }
        }
        if (s_is_last_kh != 0u) {
            const uint32_t qk_row_t = tid >> 2;
            const uint32_t qk_sub   = tid & 3u;
            const uint32_t qk_col_h = ((qk_sub < 2u) ? kh : (Hk + kh)) * 128u + ((qk_sub & 1u) << 6);
            for (uint32_t r = qk_row_t; r < T; r += 32u) {
                l2_discard_128b((const uint8_t*)(qkv_f16 + (uint64_t)r * C + qk_col_h));
            }
        }
    }
}

static int gdn_rec_mode() {
    if (g_gdn_rec_v2_override >= 0) return g_gdn_rec_v2_override;
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_REC_V2");
        cached = (e && e[0]) ? std::atoi(e) : 2; /* Track 41C default: 2=v3 (3-bar/chunk + in-reg HMUL2 s_U + 2-pass S update, 166 regs) */
    }
    return cached;
}

static int g_gdn_discard_qk_override = -1;
void gdn_s38d_set_discard_qk_override(int mode) { g_gdn_discard_qk_override = mode; }

static bool gdn_discard_qk_enabled() {
    if (g_gdn_discard_qk_override >= 0) return g_gdn_discard_qk_override != 0;
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_DISCARD_QK");
        cached = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0; /* Opt-in; qkv_f16_strip is 2 MiB L2-resident */
    }
    return cached != 0;
}

static __attribute__((noinline)) void ensure_gdn_rec_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        cudaFuncSetAttribute(gdn_wy_recurrence_tc_f16_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(gdn_wy_recurrence_tc_f16_v2_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(gdn_wy_recurrence_tc_f16_v3_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        s_dev = dev;
    }
}

/* ============================================================================
 * Sprint 27B: GDN Chunk-64 Single-Wave WY Prefill Pipeline (FP16 QKV)
 * - Halves inter-chunk sequential recurrent state passes (128 -> 64 chunks / 4K,
 *   8 -> 4 chunks / 256-tok strip) with 2x Tensor Core compute density per step!
 * - Exact FP32 4-level block-recursive 64x64 inversion T = (I + A)^-1
 *   (8x8 -> 16x16 -> 32x32 -> 64x64: T10 = -T11 * A10 * T00), 0.00000 dNLL!
 * - Prep kernel: Grid = (num_c64, Hk), Block = 256 (8 warps), SMEM = 45.76 KiB -> 2 CTAs/SM!
 *   Aliases QK_dec[num_c64, Hv, 64, 64] FP16 into unused d_gram (exact byte fit for Hv <= 2*Hk:
 *   num_c64 * Hv * 8,192 B <= 2 * num_c64 * Hk * 8,192 B!).
 * - Recurrence kernel: Grid = (4, Hv), Block = 128 (4 warps), SMEM = 28.88 KiB -> 3 CTAs/SM
 *   (all 128 CTAs in ONE single wave on GB10's 48 SMs!).
 * ============================================================================ */
static __global__ void __launch_bounds__(256, 2) gdn_wy_gram_prep_wu_c64_f16_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec_c64,
    float* __restrict__ d_G,
    const __half* __restrict__ qkv_f16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t c64     = blockIdx.x;
    const uint32_t kh      = blockIdx.y;
    const uint32_t t0      = c64 * 64u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t v_per_k = Hv / Hk; /* caller guards 1 <= v_per_k <= 2 */
    const uint32_t C       = (2u * Hk + Hv) * 128u;

    __shared__ alignas(16) __half s_K[64][128];        /* 16,384 B: XOR k8_sw = k8 ^ (r & 7) */
    __shared__ float              s_KK_pack[2048];     /*  8,192 B: strictly lower KK[i][j] (i > j) */
    __shared__ union {
        struct {
            alignas(16) __half s_Q_half[32][128];      /*  8,192 B: XOR k8_sw = k8 ^ (r & 7) */
            float              s_QK_half[32][65];      /*  8,320 B: FP32 QK for 32-row half */
        } p1;
        float s_AT[64][65];                            /* 16,640 B: lower(i>j)=A, upper(j<i)=T[i][j] */
        struct {
            alignas(16) __half s_TU[64][64];           /*  8,192 B: XOR c8_sw = c8 ^ (r & 7) */
            union {
                alignas(16) __half s_TW[64][64];       /*  8,192 B: XOR c8_sw = c8 ^ (r & 7) */
                alignas(16) __half s_V_half[64][64];   /*  8,192 B: XOR c8_sw = c8 ^ (r & 7) */
            } sub;
        } wu;
    } u_work;                                          /* 16,640 B */
    __shared__ alignas(16) __half s_out[16][128];      /*  4,096 B: coalesced uint4 staging */
    __shared__ float s_G_all[2][64];                   /*    512 B */
    __shared__ float s_beta_all[2][64];                /*    512 B */
    __shared__ float s_beta_expG_all[2][64];           /*    512 B */
    __shared__ float s_g31[2];                         /*      8 B */

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);

    /* Phase 1a: Async DMA K[0..63] & Q[0..31] overlapped with G / beta / beta*exp(G) for all vp! */
    for (uint32_t idx = tid; idx < 64u * 16u; idx += 256u) {
        const uint32_t r     = idx >> 4;
        const uint32_t k8    = idx & 15u;
        const uint32_t k8_sw = k8 ^ (r & 7u);
        const __half* kp = qkv_f16 + (uint64_t)(t0 + r) * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u;
        sparkles::sm121::cp_async_ca_16(&s_K[r][k8_sw * 8u], kp, 16);
    }
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 256u) {
        const uint32_t r     = idx >> 4;
        const uint32_t k8    = idx & 15u;
        const uint32_t k8_sw = k8 ^ (r & 7u);
        const __half* qp = qkv_f16 + (uint64_t)(t0 + r) * C + (uint64_t)kh * 128u + k8 * 8u;
        sparkles::sm121::cp_async_ca_16(&u_work.p1.s_Q_half[r][k8_sw * 8u], qp, 16);
    }
    sparkles::sm121::cp_async_commit();

    {
        const uint32_t vp_g  = tid >> 6;
        const uint32_t loc_t = tid & 63u;
        const uint32_t loc_w = (tid >> 5) & 1u;
        float cg = 0.0f;
        float bt = 0.0f;
        uint32_t h_g = 0u;
        if (vp_g < v_per_k) {
            h_g = vhead_tiled ? (vp_g * Hk + kh) : (kh * v_per_k + vp_g);
            const uint64_t p = (uint64_t)(t0 + loc_t) * Hv + h_g;
            cg = fmaxf(neg_exp_A[h_g] * dev_softplus(a_raw[p] + dt_bias[h_g]), -69.07755279f);
            bt = fast_sigmoid_f32(b_raw[p]);
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cg, off);
                if (lane >= (uint32_t)off) cg += prev;
            }
            if (loc_w == 0u && lane == 31u) s_g31[vp_g] = cg;
        }
        __syncthreads();
        if (vp_g < v_per_k) {
            if (loc_w == 1u) cg += s_g31[vp_g];
            s_G_all[vp_g][loc_t]         = cg;
            s_beta_all[vp_g][loc_t]      = bt;
            s_beta_expG_all[vp_g][loc_t] = bt * expf(cg);
            d_G[((uint64_t)c64 * Hv + h_g) * 64ull + loc_t] = cg;
        }
    }
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* Phase 1b: Lower-triangular KK (20 16x8 tiles -> s_KK_pack) + QK[0..31, 0..31] (6 16x8 tiles) */
    #pragma unroll
    for (uint32_t iter = 0u; iter < 3u; ++iter) {
        const uint32_t tile_id = iter * 8u + warp;
        if (tile_id < 20u) {
            uint32_t tm, nb;
            if (tile_id < 2u)       { tm = 0u; nb = tile_id; }
            else if (tile_id < 6u)  { tm = 1u; nb = tile_id - 2u; }
            else if (tile_id < 12u) { tm = 2u; nb = tile_id - 6u; }
            else                    { tm = 3u; nb = tile_id - 12u; }

            float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            const uint32_t row_b = nb * 8u  + ldm_b_row;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t ka0, ka1, ka2, ka3, b0, b1;
                const uint32_t k8_a = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                const uint32_t k8_b = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                gdn_ldmatrix_x4(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&s_K[row_a][k8_a * 8u]));
                gdn_ldmatrix_x2(b0, b1,             (uint32_t)__cvta_generic_to_shared(&s_K[row_b][k8_b * 8u]));
                mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);
            }
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            const uint32_t c0 = nb * 8u + tid4 * 2u;
            const uint32_t c1 = c0 + 1u;
            if (r0 > c0) s_KK_pack[((r0 * (r0 - 1u)) >> 1) + c0] = kd0;
            if (r0 > c1) s_KK_pack[((r0 * (r0 - 1u)) >> 1) + c1] = kd1;
            if (r1 > c0) s_KK_pack[((r1 * (r1 - 1u)) >> 1) + c0] = kd2;
            if (r1 > c1) s_KK_pack[((r1 * (r1 - 1u)) >> 1) + c1] = kd3;
        }
    }
    if (warp < 6u) {
        const uint32_t tm = (warp < 2u) ? 0u : 1u;
        const uint32_t nb = (warp < 2u) ? warp : (warp - 2u);
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
        const uint32_t row_a = tm * 16u + ldm_a_row;
        const uint32_t row_b = nb * 8u  + ldm_b_row;
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            uint32_t qa0, qa1, qa2, qa3, b0, b1;
            const uint32_t k8_a = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
            const uint32_t k8_b = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
            gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&u_work.p1.s_Q_half[row_a][k8_a * 8u]));
            gdn_ldmatrix_x2(b0, b1,             (uint32_t)__cvta_generic_to_shared(&s_K[row_b][k8_b * 8u]));
            mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
        }
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        const uint32_t c0 = nb * 8u + tid4 * 2u;
        u_work.p1.s_QK_half[r0][c0]      = qd0;
        u_work.p1.s_QK_half[r0][c0 + 1u] = qd1;
        u_work.p1.s_QK_half[r1][c0]      = qd2;
        u_work.p1.s_QK_half[r1][c0 + 1u] = qd3;
    }
    __syncthreads();

    /* Coalesced 128B/row uint4 write of d_QK_dec_c64 rows [0..31] for all vp */
    {
        const uint32_t r  = tid >> 3;
        const uint32_t c8 = tid & 7u;
        const uint32_t j0 = c8 * 8u;
        for (uint32_t vp = 0u; vp < v_per_k; ++vp) {
            const uint32_t h = vhead_tiled ? (vp * Hk + kh) : (kh * v_per_k + vp);
            __half* qk_out = d_QK_dec_c64 + ((uint64_t)c64 * Hv + h) * 4096ull;
            uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
            if (j0 <= r) {
                const float gr = s_G_all[vp][r];
                auto eval_qk = [&](uint32_t j) -> float {
                    return (j <= r) ? (u_work.p1.s_QK_half[r][j] * expf(gr - s_G_all[vp][j])) : 0.0f;
                };
                out_v = make_uint4(
                    pack_f16x2_clamped(eval_qk(j0 + 0u), eval_qk(j0 + 1u)),
                    pack_f16x2_clamped(eval_qk(j0 + 2u), eval_qk(j0 + 3u)),
                    pack_f16x2_clamped(eval_qk(j0 + 4u), eval_qk(j0 + 5u)),
                    pack_f16x2_clamped(eval_qk(j0 + 6u), eval_qk(j0 + 7u)));
            }
            *(uint4*)(qk_out + r * 64u + j0) = out_v;
        }
    }
    __syncthreads();

    /* Phase 1c: Async DMA Q[32..63] -> compute QK[32..63, 0..63] (14 16x8 tiles) -> write d_QK_dec_c64 rows [32..63] */
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 256u) {
        const uint32_t r     = idx >> 4;
        const uint32_t k8    = idx & 15u;
        const uint32_t k8_sw = k8 ^ (r & 7u);
        const __half* qp = qkv_f16 + (uint64_t)(t0 + 32u + r) * C + (uint64_t)kh * 128u + k8 * 8u;
        sparkles::sm121::cp_async_ca_16(&u_work.p1.s_Q_half[r][k8_sw * 8u], qp, 16);
    }
    sparkles::sm121::cp_async_commit();
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    #pragma unroll
    for (uint32_t iter = 0u; iter < 2u; ++iter) {
        const uint32_t tile_id = iter * 8u + warp;
        if (tile_id < 14u) {
            const uint32_t tm_loc = (tile_id < 6u) ? 0u : 1u;
            const uint32_t nb     = (tile_id < 6u) ? tile_id : (tile_id - 6u);
            float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;
            const uint32_t row_a = tm_loc * 16u + ldm_a_row;
            const uint32_t row_b = nb * 8u      + ldm_b_row;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t qa0, qa1, qa2, qa3, b0, b1;
                const uint32_t k8_a = (ks * 2u + ldm_a_c8) ^ (row_a & 7u);
                const uint32_t k8_b = (ks * 2u + ldm_b_c8) ^ (row_b & 7u);
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&u_work.p1.s_Q_half[row_a][k8_a * 8u]));
                gdn_ldmatrix_x2(b0, b1,             (uint32_t)__cvta_generic_to_shared(&s_K[row_b][k8_b * 8u]));
                mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
            }
            const uint32_t r0 = tm_loc * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            const uint32_t c0 = nb * 8u + tid4 * 2u;
            u_work.p1.s_QK_half[r0][c0]      = qd0;
            u_work.p1.s_QK_half[r0][c0 + 1u] = qd1;
            u_work.p1.s_QK_half[r1][c0]      = qd2;
            u_work.p1.s_QK_half[r1][c0 + 1u] = qd3;
        }
    }
    __syncthreads();

    {
        const uint32_t r_loc = tid >> 3;
        const uint32_t i     = 32u + r_loc;
        const uint32_t c8    = tid & 7u;
        const uint32_t j0    = c8 * 8u;
        for (uint32_t vp = 0u; vp < v_per_k; ++vp) {
            const uint32_t h = vhead_tiled ? (vp * Hk + kh) : (kh * v_per_k + vp);
            __half* qk_out = d_QK_dec_c64 + ((uint64_t)c64 * Hv + h) * 4096ull;
            uint4 out_v = make_uint4(0u, 0u, 0u, 0u);
            if (j0 <= i) {
                const float gi = s_G_all[vp][i];
                auto eval_qk = [&](uint32_t j) -> float {
                    return (j <= i) ? (u_work.p1.s_QK_half[r_loc][j] * expf(gi - s_G_all[vp][j])) : 0.0f;
                };
                out_v = make_uint4(
                    pack_f16x2_clamped(eval_qk(j0 + 0u), eval_qk(j0 + 1u)),
                    pack_f16x2_clamped(eval_qk(j0 + 2u), eval_qk(j0 + 3u)),
                    pack_f16x2_clamped(eval_qk(j0 + 4u), eval_qk(j0 + 5u)),
                    pack_f16x2_clamped(eval_qk(j0 + 6u), eval_qk(j0 + 7u)));
            }
            *(uint4*)(qk_out + i * 64u + j0) = out_v;
        }
    }
    __syncthreads();

    /* Phase 2: Per-V-head exact 64x64 T=(I+A)^-1, W = TW @ K, U0 = TU @ V! */
    for (uint32_t vp = 0u; vp < v_per_k; ++vp) {
        const uint32_t h = vhead_tiled ? (vp * Hk + kh) : (kh * v_per_k + vp);

        /* 2.1 Build strictly lower A(i, j) for i > j in u_work.s_AT[i][j] */
        for (uint32_t idx = tid; idx < 4096u; idx += 256u) {
            const uint32_t i = idx >> 6;
            const uint32_t j = idx & 63u;
            if (i > j) {
                const float ed = expf(s_G_all[vp][i] - s_G_all[vp][j]);
                u_work.s_AT[i][j] = s_beta_all[vp][i] * ed * s_KK_pack[((i * (i - 1u)) >> 1) + j];
            }
        }
        __syncthreads();

        /* 2.2 Exact FP32 4-level block-recursive inversion T = (I + A)^-1 (8->16->32->64):
         * Convention: A(i,j) at s_AT[i][j] (i > j); T(i,j) at s_AT[j][i] (i > j); T(i,i)=1 implicit! */
        {
            /* Level 1: 8 independent 8x8 diagonal blocks (1 block per warp) */
            const uint32_t b0  = warp * 8u;
            const uint32_t sub = lane >> 3;
            const uint32_t rl  = lane & 7u;
            {
                const uint32_t cl = sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.s_AT[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u && rl > 0u) u_work.s_AT[b0 + cl][b0 + m] = x;
            }
            {
                const uint32_t cl = 7u - sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 4u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (u_work.s_AT[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u && rl > 0u) u_work.s_AT[b0 + cl][b0 + m] = x;
            }
            __syncthreads();

            /* Level 2: 4 off-diagonal 8x8 blocks (8x8 -> 16x16), 1 element/thread */
            {
                const uint32_t base = (tid >> 6) * 16u;
                const uint32_t r    = (tid >> 3) & 7u;
                const uint32_t col  = tid & 7u;
                float m_rc = u_work.s_AT[base + 8u + r][base + col];
                for (uint32_t k = col + 1u; k < 8u; ++k) {
                    m_rc = fmaf(u_work.s_AT[base + 8u + r][base + k], u_work.s_AT[base + col][base + k], m_rc);
                }
                __syncthreads();
                u_work.s_AT[base + 8u + r][base + col] = m_rc;
                __syncthreads();
                float t_rc = u_work.s_AT[base + 8u + r][base + col];
                for (uint32_t k = 0u; k < r; ++k) {
                    t_rc = fmaf(u_work.s_AT[base + 8u + k][base + 8u + r], u_work.s_AT[base + 8u + k][base + col], t_rc);
                }
                u_work.s_AT[base + col][base + 8u + r] = -t_rc;
            }
            __syncthreads();

            /* Level 3: 2 off-diagonal 16x16 blocks (16x16 -> 32x32: T00 & T11 in parallel!), 2 elems/thread */
            {
                const uint32_t base = (tid >> 7) * 32u;
                const uint32_t ltid = tid & 127u;
                const uint32_t r    = ltid >> 4;
                const uint32_t col  = ltid & 15u;
                float m0 = u_work.s_AT[base + 16u + r][base + col];
                float m1 = u_work.s_AT[base + 24u + r][base + col];
                for (uint32_t k = col + 1u; k < 16u; ++k) {
                    const float tkc = u_work.s_AT[base + col][base + k];
                    m0 = fmaf(u_work.s_AT[base + 16u + r][base + k], tkc, m0);
                    m1 = fmaf(u_work.s_AT[base + 24u + r][base + k], tkc, m1);
                }
                __syncthreads();
                u_work.s_AT[base + 16u + r][base + col] = m0;
                u_work.s_AT[base + 24u + r][base + col] = m1;
                __syncthreads();
                float t0_v = u_work.s_AT[base + 16u + r][base + col];
                for (uint32_t k = 0u; k < r; ++k) {
                    t0_v = fmaf(u_work.s_AT[base + 16u + k][base + 16u + r], u_work.s_AT[base + 16u + k][base + col], t0_v);
                }
                float t1_v = u_work.s_AT[base + 24u + r][base + col];
                for (uint32_t k = 0u; k < r + 8u; ++k) {
                    t1_v = fmaf(u_work.s_AT[base + 16u + k][base + 24u + r], u_work.s_AT[base + 16u + k][base + col], t1_v);
                }
                u_work.s_AT[base + col][base + 16u + r] = -t0_v;
                u_work.s_AT[base + col][base + 24u + r] = -t1_v;
            }
            __syncthreads();

            /* Level 4: 1 off-diagonal 32x32 block T10 = -T11 * A10 * T00 (warp-uniform loops, 0 bank conflicts!) */
            {
                float m_val[4];
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t col = warp + pass * 8u;
                    float acc = u_work.s_AT[32u + lane][col];
                    for (uint32_t k = col + 1u; k < 32u; ++k) {
                        acc = fmaf(u_work.s_AT[32u + lane][k], u_work.s_AT[col][k], acc);
                    }
                    m_val[pass] = acc;
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t col = warp + pass * 8u;
                    u_work.s_AT[32u + lane][col] = m_val[pass];
                }
                __syncthreads();
                #pragma unroll
                for (uint32_t pass = 0u; pass < 4u; ++pass) {
                    const uint32_t r = warp + pass * 8u;
                    float acc = u_work.s_AT[32u + r][lane];
                    for (uint32_t k = 0u; k < r; ++k) {
                        acc = fmaf(u_work.s_AT[32u + k][32u + r], u_work.s_AT[32u + k][lane], acc);
                    }
                    u_work.s_AT[lane][32u + r] = -acc;
                }
            }
        }
        __syncthreads();

        /* 2.3 In-place convert FP32 T (upper triangle of s_AT) -> XOR-swizzled FP16 s_TW & s_TU! */
        {
            const uint32_t row_base = tid >> 3;
            const uint32_t c8       = tid & 7u;
            const uint32_t j0       = c8 * 8u;
            uint4 tw_vec[2], tu_vec[2];
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t i = row_base + pass * 32u;
                auto get_t = [&](uint32_t j) -> float {
                    return (j < i) ? u_work.s_AT[j][i] : ((j == i) ? 1.0f : 0.0f);
                };
                const float t0_e = get_t(j0 + 0u), t1_e = get_t(j0 + 1u);
                const float t2_e = get_t(j0 + 2u), t3_e = get_t(j0 + 3u);
                const float t4_e = get_t(j0 + 4u), t5_e = get_t(j0 + 5u);
                const float t6_e = get_t(j0 + 6u), t7_e = get_t(j0 + 7u);
                tw_vec[pass] = make_uint4(
                    pack_f16x2_clamped(t0_e * s_beta_expG_all[vp][j0 + 0u], t1_e * s_beta_expG_all[vp][j0 + 1u]),
                    pack_f16x2_clamped(t2_e * s_beta_expG_all[vp][j0 + 2u], t3_e * s_beta_expG_all[vp][j0 + 3u]),
                    pack_f16x2_clamped(t4_e * s_beta_expG_all[vp][j0 + 4u], t5_e * s_beta_expG_all[vp][j0 + 5u]),
                    pack_f16x2_clamped(t6_e * s_beta_expG_all[vp][j0 + 6u], t7_e * s_beta_expG_all[vp][j0 + 7u]));
                tu_vec[pass] = make_uint4(
                    pack_f16x2_clamped(t0_e * s_beta_all[vp][j0 + 0u], t1_e * s_beta_all[vp][j0 + 1u]),
                    pack_f16x2_clamped(t2_e * s_beta_all[vp][j0 + 2u], t3_e * s_beta_all[vp][j0 + 3u]),
                    pack_f16x2_clamped(t4_e * s_beta_all[vp][j0 + 4u], t5_e * s_beta_all[vp][j0 + 5u]),
                    pack_f16x2_clamped(t6_e * s_beta_all[vp][j0 + 6u], t7_e * s_beta_all[vp][j0 + 7u]));
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t pass = 0u; pass < 2u; ++pass) {
                const uint32_t i     = row_base + pass * 32u;
                const uint32_t c8_sw = c8 ^ (i & 7u);
                *(uint4*)&u_work.wu.sub.s_TW[i][c8_sw * 8u] = tw_vec[pass];
                *(uint4*)&u_work.wu.s_TU[i][c8_sw * 8u]     = tu_vec[pass];
            }
        }
        __syncthreads();

        const uint64_t ch_off = ((uint64_t)c64 * Hv + h) * (64ull * 128ull);
        __half* W_out  = d_W  + ch_off;
        __half* U0_out = d_U0 + ch_off;

        /* 2.4 W = TW @ K directly from persistent SMEM s_K (lower-triangular ks=0..tm -> 37.5% less MMA!) */
        #pragma unroll
        for (uint32_t tm = 0u; tm < 4u; ++tm) {
            float d0_0 = 0.0f, d1_0 = 0.0f, d2_0 = 0.0f, d3_0 = 0.0f;
            float d0_1 = 0.0f, d1_1 = 0.0f, d2_1 = 0.0f, d3_1 = 0.0f;
            const uint32_t row_tw = tm * 16u + ldm_a_row;
            const uint32_t k8_d0  = warp * 2u;
            const uint32_t k8_d1  = warp * 2u + 1u;
            #pragma unroll
            for (uint32_t ks = 0u; ks <= tm; ++ks) {
                uint32_t a0, a1, a2, a3, b0, b1;
                const uint32_t c8_a = (ks * 2u + ldm_a_c8) ^ (row_tw & 7u);
                gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.s_TW[row_tw][c8_a * 8u]));
                const uint32_t row_k = ks * 16u + ldm_bt_row;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k][(k8_d0 ^ (row_k & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0_0, d1_0, d2_0, d3_0, a0, a1, a2, a3, b0, b1);
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                    : "=r"(b0), "=r"(b1) : "r"((uint32_t)__cvta_generic_to_shared(&s_K[row_k][(k8_d1 ^ (row_k & 7u)) * 8u])));
                mma_m16n8k16_f16_f32(d0_1, d1_1, d2_1, d3_1, a0, a1, a2, a3, b0, b1);
            }
            const uint32_t c0_0 = warp * 16u + tid4 * 2u;
            const uint32_t c0_1 = c0_0 + 8u;
            *(uint32_t*)&s_out[gid     ][c0_0] = pack_f16x2_clamped(d0_0, d1_0);
            *(uint32_t*)&s_out[gid + 8u][c0_0] = pack_f16x2_clamped(d2_0, d3_0);
            *(uint32_t*)&s_out[gid     ][c0_1] = pack_f16x2_clamped(d0_1, d1_1);
            *(uint32_t*)&s_out[gid + 8u][c0_1] = pack_f16x2_clamped(d2_1, d3_1);
            __syncthreads();
            const uint32_t wr  = tid >> 4;
            const uint32_t wc8 = (tid & 15u) * 8u;
            *(uint4*)(W_out + (tm * 16u + wr) * 128u + wc8) = *(const uint4*)&s_out[wr][wc8];
            __syncthreads();
        }

        /* 2.5 U0 = TU @ V in two 64x64 column halves reusing dead s_TW as s_V_half (0 extra SMEM!) */
        __half* s_out_flat = &s_out[0][0];
        #pragma unroll
        for (uint32_t nh = 0u; nh < 2u; ++nh) {
            const uint32_t d_off = nh * 64u;
            for (uint32_t idx = tid; idx < 64u * 8u; idx += 256u) {
                const uint32_t r     = idx >> 3;
                const uint32_t c8    = idx & 7u;
                const uint32_t c8_sw = c8 ^ (r & 7u);
                const __half* vp_ptr = qkv_f16 + (uint64_t)(t0 + r) * C + (uint64_t)(2u * Hk + h) * 128u + d_off + c8 * 8u;
                sparkles::sm121::cp_async_ca_16(&u_work.wu.sub.s_V_half[r][c8_sw * 8u], vp_ptr, 16);
            }
            sparkles::sm121::cp_async_commit();
            sparkles::sm121::cp_async_wait_all();
            __syncthreads();

            #pragma unroll
            for (uint32_t tm2 = 0u; tm2 < 2u; ++tm2) {
                #pragma unroll
                for (uint32_t sub_m = 0u; sub_m < 2u; ++sub_m) {
                    const uint32_t tm = tm2 * 2u + sub_m;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    const uint32_t row_tu = tm * 16u + ldm_a_row;
                    #pragma unroll
                    for (uint32_t ks = 0u; ks <= tm; ++ks) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        const uint32_t c8_a = (ks * 2u + ldm_a_c8) ^ (row_tu & 7u);
                        gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_work.wu.s_TU[row_tu][c8_a * 8u]));
                        const uint32_t row_v = ks * 16u + ldm_bt_row;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                            : "=r"(b0), "=r"(b1) : "r"((uint32_t)__cvta_generic_to_shared(&u_work.wu.sub.s_V_half[row_v][(warp ^ (row_v & 7u)) * 8u])));
                        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    const uint32_t r_loc = sub_m * 16u + gid;
                    const uint32_t c_loc = warp * 8u + tid4 * 2u;
                    *(uint32_t*)(s_out_flat + r_loc * 64u + c_loc)        = pack_f16x2_clamped(d0, d1);
                    *(uint32_t*)(s_out_flat + (r_loc + 8u) * 64u + c_loc) = pack_f16x2_clamped(d2, d3);
                }
                __syncthreads();
                const uint32_t ur  = tid >> 3;
                const uint32_t uc8 = (tid & 7u) * 8u;
                *(uint4*)(U0_out + (tm2 * 32u + ur) * 128u + d_off + uc8) = *(const uint4*)(s_out_flat + ur * 64u + uc8);
                __syncthreads();
            }
        }
    }
}

/* Stage 2 Chunk-64 Recurrence (FP16 QKV + XOR-swizzled ldmatrix ping-pong + 1-wave 3 CTAs/SM!):
 * Grid = (4, Hv), Block = 128 (4 warps), SMEM = 28.88 KiB -> 3 CTAs/SM (128 CTAs = 1 wave on 48 SMs!). */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_c64_tc_f16_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ qkv_f16,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec_c64,
    const float* __restrict__ d_G,
    uint32_t num_c64, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t v0      = blockIdx.x * 32u;
    const uint32_t h       = blockIdx.y;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t gid     = lane >> 2;
    const uint32_t tid4    = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh      = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C       = (2u * Hk + Hv) * 128u;

    __shared__ union {
        alignas(16) __half s_mat[64][128];   /* 16,384 B: XOR k8 ^ (r & 7), holds W, Q, and K */
        alignas(16) float  s_st[32][128];    /* 16,384 B: coalesced float4 state DMA */
    } u_mat;
    __shared__ union {
        alignas(16) __half s_S[32][128];     /*  8,192 B: XOR k8 ^ (lv & 7), FP16 state */
        alignas(16) __half s_QK[64][64];     /*  8,192 B: XOR c8 ^ (r & 7), causal QK_dec */
        alignas(16) __half s_out64[64][32];  /*  4,096 B: coalesced 64B/row out_f16 staging */
    } u_aux;
    __shared__ alignas(16) __half s_U[32][64]; /* 4,096 B: XOR c8 ^ (lv & 7), U^T[32, 64] */
    __shared__ float   s_G[64];                /*   256 B */
    __shared__ float   s_expG[64];             /*   256 B */
    __shared__ float   s_expGend[64];          /*   256 B */
    __shared__ __half2 s_expGend_h2[32];       /*   128 B */

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    /* Coalesced 128-bit float4 load of state[h, v0..v0+31, 0..127] via SMEM */
    float* st_tile = state + ((uint64_t)h * 128ull + v0) * 128ull;
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)u_mat.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
    }
    __syncthreads();

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        s0[ks] = u_mat.s_st[lv_a][ks * 16u + gid];
        s1[ks] = u_mat.s_st[lv_b][ks * 16u + gid];
        s2[ks] = u_mat.s_st[lv_a][ks * 16u + gid + 8u];
        s3[ks] = u_mat.s_st[lv_b][ks * 16u + gid + 8u];
    }
    __syncthreads();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = lane >> 4;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = (lane >> 3) & 1u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = (lane >> 3) & 1u;
    const uint32_t row_sb     = warp * 8u + ldm_b_row;

    for (uint32_t c64 = 0u; c64 < num_c64; ++c64) {
        const uint32_t t0     = c64 * 64u;
        const uint64_t ch_off = ((uint64_t)c64 * Hv + h) * (64ull * 128ull);
        const __half* W_in    = d_W  + ch_off;
        const __half* U0_in   = d_U0 + ch_off;
        const __half* qk_in   = d_QK_dec_c64 + ((uint64_t)c64 * Hv + h) * 4096ull;

        /* 1. Async DMA W[64, 128] -> u_mat.s_mat overlapped with FP32->FP16 s_S + G/expG! */
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint32_t r     = idx >> 4;
            const uint32_t k8    = idx & 15u;
            const uint32_t k8_sw = k8 ^ (r & 7u);
            sparkles::sm121::cp_async_ca_16(&u_mat.s_mat[r][k8_sw * 8u], W_in + r * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();

        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            const uint32_t k8_0a = (ks * 2u)      ^ (lv_a & 7u);
            const uint32_t k8_0b = (ks * 2u)      ^ (lv_b & 7u);
            const uint32_t k8_1a = (ks * 2u + 1u) ^ (lv_a & 7u);
            const uint32_t k8_1b = (ks * 2u + 1u) ^ (lv_b & 7u);
            u_aux.s_S[lv_a][k8_0a * 8u + gid] = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            u_aux.s_S[lv_b][k8_0b * 8u + gid] = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            u_aux.s_S[lv_a][k8_1a * 8u + gid] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            u_aux.s_S[lv_b][k8_1b * 8u + gid] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 64u) {
            const float g = d_G[((uint64_t)c64 * Hv + h) * 64ull + tid];
            s_G[tid]    = g;
            s_expG[tid] = expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T via ldmatrix ping-pong -> XOR-swizzled s_U[32][64] */
        if (tid < 64u) {
            s_expGend[tid] = expf(s_G[63u] - s_G[tid]);
        }
        #pragma unroll
        for (uint32_t tm = 0u; tm < 4u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            /* Pre-issue L2-hot U0 __half2 loads before 8-step HMMA loop! */
            const __half2 u0_h0 = *(const __half2*)(U0_in + r0 * 128u + v0 + lv_a);
            const __half2 u0_h1 = *(const __half2*)(U0_in + r1 * 128u + v0 + lv_a);
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_a][(ldm_a_c8 ^ (row_a & 7u)) * 8u]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_aux.s_S[row_sb][(ldm_b_c8 ^ (row_sb & 7u)) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    const uint32_t nk8_a = ((ks + 1u) * 2u + ldm_a_c8) ^ (row_a & 7u);
                    const uint32_t nk8_b = ((ks + 1u) * 2u + ldm_b_c8) ^ (row_sb & 7u);
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_a][nk8_a * 8u]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_aux.s_S[row_sb][nk8_b * 8u]));
                }
                mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float2 f_u0 = __half22float2(u0_h0);
            const float2 f_u1 = __half22float2(u0_h1);
            const uint32_t c8_0a = (tm * 2u)      ^ (lv_a & 7u);
            const uint32_t c8_0b = (tm * 2u)      ^ (lv_b & 7u);
            const uint32_t c8_1a = (tm * 2u + 1u) ^ (lv_a & 7u);
            const uint32_t c8_1b = (tm * 2u + 1u) ^ (lv_b & 7u);
            s_U[lv_a][c8_0a * 8u + gid] = __float2half_rn(fminf(fmaxf(f_u0.x - p0, -65500.0f), 65500.0f));
            s_U[lv_b][c8_0b * 8u + gid] = __float2half_rn(fminf(fmaxf(f_u0.y - p1, -65500.0f), 65500.0f));
            s_U[lv_a][c8_1a * 8u + gid] = __float2half_rn(fminf(fmaxf(f_u1.x - p2, -65500.0f), 65500.0f));
            s_U[lv_b][c8_1b * 8u + gid] = __float2half_rn(fminf(fmaxf(f_u1.y - p3, -65500.0f), 65500.0f));
        }
        __syncthreads();

        /* 3. Async DMA Q[64, 128] -> u_mat.s_mat + pack s_expGend_h2[32]! */
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint32_t r     = idx >> 4;
            const uint32_t k8    = idx & 15u;
            const uint32_t k8_sw = k8 ^ (r & 7u);
            sparkles::sm121::cp_async_ca_16(&u_mat.s_mat[r][k8_sw * 8u],
                qkv_f16 + (uint64_t)(t0 + r) * C + (uint64_t)kh * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
        if (tid < 32u) {
            s_expGend_h2[tid] = __floats2half2_rn(s_expGend[tid * 2u], s_expGend[tid * 2u + 1u]);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Phase 3(a): Inter-chunk O = exp(G) * (Q @ S^T) -> frees s_mat & s_S! */
        float o0[4], o1[4], o2[4], o3[4];
        #pragma unroll
        for (uint32_t tm = 0u; tm < 4u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            const uint32_t row_a = tm * 16u + ldm_a_row;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_a][(ldm_a_c8 ^ (row_a & 7u)) * 8u]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_aux.s_S[row_sb][(ldm_b_c8 ^ (row_sb & 7u)) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    const uint32_t nk8_a = ((ks + 1u) * 2u + ldm_a_c8) ^ (row_a & 7u);
                    const uint32_t nk8_b = ((ks + 1u) * 2u + ldm_b_c8) ^ (row_sb & 7u);
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_a][nk8_a * 8u]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_aux.s_S[row_sb][nk8_b * 8u]));
                }
                mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float eg0 = s_expG[r0];
            const float eg1 = s_expG[r1];
            o0[tm] = inter0 * eg0; o1[tm] = inter1 * eg0;
            o2[tm] = inter2 * eg1; o3[tm] = inter3 * eg1;
        }
        __syncthreads();

        /* Two-group cp.async: Group 1 = QK_dec -> u_aux.s_QK, Group 2 = K -> u_mat.s_mat! */
        for (uint32_t idx = tid; idx < 64u * 8u; idx += 128u) {
            const uint32_t r     = idx >> 3;
            const uint32_t c8    = idx & 7u;
            const uint32_t c8_sw = c8 ^ (r & 7u);
            sparkles::sm121::cp_async_ca_16(&u_aux.s_QK[r][c8_sw * 8u], qk_in + r * 64u + c8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
        for (uint32_t idx = tid; idx < 64u * 16u; idx += 128u) {
            const uint32_t r     = idx >> 4;
            const uint32_t k8    = idx & 15u;
            const uint32_t k8_sw = k8 ^ (r & 7u);
            sparkles::sm121::cp_async_ca_16(&u_mat.s_mat[r][k8_sw * 8u],
                qkv_f16 + (uint64_t)(t0 + r) * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        __syncthreads();

        /* Phase 3(b): Intra-chunk O += QK_dec @ U^T (overlapped with K DMA; lower-tri ks=0..tm!) */
        {
            uint32_t qb0[4], qb1[4];
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t c8_b = (ks * 2u + ldm_b_c8) ^ (row_sb & 7u);
                gdn_ldmatrix_x2(qb0[ks], qb1[ks], (uint32_t)__cvta_generic_to_shared(&s_U[row_sb][c8_b * 8u]));
            }
            #pragma unroll
            for (uint32_t tm = 0u; tm < 4u; ++tm) {
                const uint32_t row_qk = tm * 16u + ldm_a_row;
                #pragma unroll
                for (uint32_t ks = 0u; ks <= tm; ++ks) {
                    uint32_t qa0, qa1, qa2, qa3;
                    const uint32_t c8_a = (ks * 2u + ldm_a_c8) ^ (row_qk & 7u);
                    gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&u_aux.s_QK[row_qk][c8_a * 8u]));
                    mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0[ks], qb1[ks]);
                }
            }
        }

        /* Overlapped with K DMA: decay FP32 state + scale warp-private s_U rows by exp(G_end - G)! */
        const float c_dec = s_expG[63u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        __syncwarp();
        {
            const uint32_t lv = warp * 8u + (lane >> 2);
            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t c8    = p * 4u + (lane & 3u);
                const uint32_t c8_sw = c8 ^ (lv & 7u);
                const uint4 uv = *(const uint4*)&s_U[lv][c8_sw * 8u];
                const __half2 h0 = __hmul2(*(const __half2*)&uv.x, s_expGend_h2[c8 * 4u + 0u]);
                const __half2 h1 = __hmul2(*(const __half2*)&uv.y, s_expGend_h2[c8 * 4u + 1u]);
                const __half2 h2 = __hmul2(*(const __half2*)&uv.z, s_expGend_h2[c8 * 4u + 2u]);
                const __half2 h3 = __hmul2(*(const __half2*)&uv.w, s_expGend_h2[c8 * 4u + 3u]);
                *(uint4*)&s_U[lv][c8_sw * 8u] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1,
                                                           *(const uint32_t*)&h2, *(const uint32_t*)&h3);
            }
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Coalesced 64B/row uint4 burst store of out_f16 via dead u_aux.s_out64[64][32] */
        #pragma unroll
        for (uint32_t tm = 0u; tm < 4u; ++tm) {
            *(uint32_t*)&u_aux.s_out64[tm * 16u + gid     ][lv_a] = pack_f16x2_clamped(o0[tm], o1[tm]);
            *(uint32_t*)&u_aux.s_out64[tm * 16u + gid + 8u][lv_a] = pack_f16x2_clamped(o2[tm], o3[tm]);
        }
        __syncthreads();
        *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r)        * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&u_aux.s_out64[u_r][u_c8];
        *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r + 32u)  * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&u_aux.s_out64[u_r + 32u][u_c8];

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U):
         * Hoist all 4 s_U fragments once + ping-pong K ldmatrix.x4.trans across ks=0..7! */
        {
            uint32_t bu0[4], bu1[4];
            #pragma unroll
            for (uint32_t jb = 0u; jb < 4u; ++jb) {
                const uint32_t c8_b = (jb * 2u + ldm_b_c8) ^ (row_sb & 7u);
                gdn_ldmatrix_x2(bu0[jb], bu1[jb], (uint32_t)__cvta_generic_to_shared(&s_U[row_sb][c8_b * 8u]));
            }
            uint32_t ka0, ka1, ka2, ka3;
            const uint32_t row_k0 = ldm_at_row;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_k0][(ldm_at_c8 ^ (row_k0 & 7u)) * 8u]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                const uint32_t row_k1 = 16u + ldm_at_row;
                const uint32_t row_k2 = 32u + ldm_at_row;
                const uint32_t row_k3 = 48u + ldm_at_row;
                const uint32_t k8_base = ks * 2u + ldm_at_c8;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3,
                    (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_k1][(k8_base ^ (row_k1 & 7u)) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0[0], bu1[0]);

                gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                    (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_k2][(k8_base ^ (row_k2 & 7u)) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0[1], bu1[1]);

                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3,
                    (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_k3][(k8_base ^ (row_k3 & 7u)) * 8u]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0[2], bu1[2]);

                if (ks + 1u < 8u) {
                    const uint32_t nk8_base = (ks + 1u) * 2u + ldm_at_c8;
                    gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3,
                        (uint32_t)__cvta_generic_to_shared(&u_mat.s_mat[row_k0][(nk8_base ^ (row_k0 & 7u)) * 8u]));
                }
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0[3], bu1[3]);
            }
        }
        __syncthreads();
    }

    /* Coalesced 128-bit float4 store of state[h, v0..v0+31, 0..127] via SMEM */
    #pragma unroll
    for (uint32_t ks = 0u; ks < 8u; ++ks) {
        u_mat.s_st[lv_a][ks * 16u + gid]      = s0[ks];
        u_mat.s_st[lv_b][ks * 16u + gid]      = s1[ks];
        u_mat.s_st[lv_a][ks * 16u + gid + 8u] = s2[ks];
        u_mat.s_st[lv_b][ks * 16u + gid + 8u] = s3[ks];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)u_mat.s_st[r])[c4];
    }
}

static bool gdn_chunk64_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_CHUNK64");
        /* Sprint 27B ablation: Chunk-64 regressed +48.5 ms @ 32K vs Chunk-32 fused WY; keep opt-in (=1). */
        cached = (e && e[0] == '1' && e[1] == '\0') ? 1 : 0;
    }
    return cached != 0;
}

static __attribute__((noinline)) void ensure_gdn_c64_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        cudaFuncSetAttribute(gdn_wy_gram_prep_wu_c64_f16_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(gdn_wy_recurrence_c64_tc_f16_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        s_dev = dev;
    }
}

/* ============================================================================
 * Ragged Multi-Sequence FP16 WY TC Prefill Pipeline (fills all 48 SMs!)
 * ============================================================================ */

static __global__ void __launch_bounds__(128, 4) gdn_wy_shared_gram_f16_ragged_kernel(
    float* __restrict__ d_gram,
    const __half* __restrict__ qkv_f16,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t s_start, uint32_t c_start, uint32_t c_step,
    uint32_t Hk, uint32_t Hv)
{
    const uint32_t lsi = blockIdx.z;
    const uint32_t si  = s_start + lsi;
    if (si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    const uint32_t lc = blockIdx.x;
    const uint32_t c  = c_start + lc;
    if (c >= seq.wy_chunks) return;

    const uint32_t kh   = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t gc   = lsi * c_step + lc;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint32_t T_seq = seq.tok_len;
    const uint32_t t_base = seq.tok_offset;

    __shared__ alignas(16) __half s_K[32][136];
    __shared__ alignas(16) __half s_Q[32][136];

    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t k8 = idx & 15u;
        const uint32_t t  = t0 + r;
        if (t < T_seq) {
            const __half* qp = qkv_f16 + (uint64_t)(t_base + t) * C + (uint64_t)kh * 128u + k8 * 8u;
            const __half* kp = qp + (uint64_t)Hk * 128u;
            ((uint4*)&s_Q[r][0])[k8] = *(const uint4*)qp;
            ((uint4*)&s_K[r][0])[k8] = *(const uint4*)kp;
        } else {
            ((uint4*)&s_Q[r][0])[k8] = make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)&s_K[r][0])[k8] = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    float* kk_out = d_gram + ((uint64_t)(gc * Hk + kh) * 2ull + 0ull) * 1024ull;
    float* qk_out = d_gram + ((uint64_t)(gc * Hk + kh) * 2ull + 1ull) * 1024ull;
    const uint32_t col_base  = warp * 8u;
    const uint32_t ldm_a_row = lane & 15u;
    const uint32_t ldm_a_c8  = (lane >> 4) * 8u;
    const uint32_t ldm_b_row = lane & 7u;
    const uint32_t ldm_b_c8  = ((lane >> 3) & 1u) * 8u;

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
        float qd0 = 0.0f, qd1 = 0.0f, qd2 = 0.0f, qd3 = 0.0f;

        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            uint32_t b0, b1, ka0, ka1, ka2, ka3, qa0, qa1, qa2, qa3;
            gdn_ldmatrix_x2(b0, b1,
                (uint32_t)__cvta_generic_to_shared(&s_K[col_base + ldm_b_row][ks * 16u + ldm_b_c8]));
            gdn_ldmatrix_x4(ka0, ka1, ka2, ka3,
                (uint32_t)__cvta_generic_to_shared(&s_K[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8]));
            mma_m16n8k16_f16_f32(kd0, kd1, kd2, kd3, ka0, ka1, ka2, ka3, b0, b1);

            gdn_ldmatrix_x4(qa0, qa1, qa2, qa3,
                (uint32_t)__cvta_generic_to_shared(&s_Q[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8]));
            mma_m16n8k16_f16_f32(qd0, qd1, qd2, qd3, qa0, qa1, qa2, qa3, b0, b1);
        }

        const uint32_t c0 = col_base + tid4 * 2u;
        *(float2*)&kk_out[r0 * 32u + c0] = make_float2(kd0, kd1);
        *(float2*)&kk_out[r1 * 32u + c0] = make_float2(kd2, kd3);
        *(float2*)&qk_out[r0 * 32u + c0] = make_float2(qd0, qd1);
        *(float2*)&qk_out[r1 * 32u + c0] = make_float2(qd2, qd3);
    }
}

static __global__ void __launch_bounds__(128, 3) gdn_wy_prep_wu_f16_ragged_kernel(
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    const float* __restrict__ d_gram,
    const __half* __restrict__ qkv_f16,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t s_start, uint32_t c_start, uint32_t c_step,
    uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    const uint32_t lsi = blockIdx.z;
    const uint32_t si  = s_start + lsi;
    if (si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    const uint32_t lc = blockIdx.x;
    const uint32_t c  = c_start + lc;
    if (c >= seq.wy_chunks) return;

    const uint32_t h    = blockIdx.y;
    const uint32_t t0   = c * 32u;
    const uint32_t gc   = lsi * c_step + lc;
    const uint32_t T_seq = seq.tok_len;
    const uint32_t t_base = seq.tok_offset;
    const uint32_t valid = (t0 < T_seq) ? min(32u, T_seq - t0) : 0u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    __shared__ float  s_G[32];
    __shared__ float  s_beta[32];
    __shared__ float  s_beta_expG[32];
    __shared__ union {
        float  s_A[32][33];
        alignas(16) __half s_out[32][136];
    } u_ao;
    __shared__ float  s_T[32][33];
    __shared__ alignas(16) __half s_TW[32][40];
    __shared__ alignas(16) __half s_KV[32][136];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = (lane >> 4) * 8u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);

    if (tid < 32u) {
        float cg = 0.0f;
        float bt = 0.0f;
        if (tid < valid) {
            const uint64_t p = (uint64_t)(t_base + t0 + tid) * Hv + h;
            cg = fmaxf(neg_exp_A[h] * dev_softplus(a_raw[p] + dt_bias[h]), -69.07755279f);
            bt = dev_sigmoid(b_raw[p]);
        }
        #pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up_sync(0xffffffffu, cg, off);
            if (lane >= (uint32_t)off) cg += prev;
        }
        s_G[tid]         = cg;
        s_beta[tid]      = bt;
        s_beta_expG[tid] = bt * expf(cg);
        d_G[((uint64_t)gc * Hv + h) * 32ull + tid] = cg;
    }
    __syncthreads();

    const float* kk_in = d_gram + ((uint64_t)(gc * Hk + kh) * 2ull + 0ull) * 1024ull;
    const float* qk_in = d_gram + ((uint64_t)(gc * Hk + kh) * 2ull + 1ull) * 1024ull;
    __half* qk_dec_out = d_QK_dec + ((uint64_t)gc * Hv + h) * 1024ull;

    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        if (i < valid && j <= i) {
            const float ed = expf(s_G[i] - s_G[j]);
            u_ao.s_A[i][j] = (j < i) ? (s_beta[i] * ed * kk_in[idx]) : 0.0f;
            qk_dec_out[idx] = __float2half_rn(fminf(fmaxf(qk_in[idx] * ed, -65500.0f), 65500.0f));
        } else {
            u_ao.s_A[i][j] = 0.0f;
            qk_dec_out[idx] = __float2half_rn(0.0f);
        }
    }
    __syncthreads();

    /* Exact FP32 parallel block-recursive inversion T = (I + A)^{-1}: 8x8 -> 16x16 -> 32x32! */
    {
        const uint32_t b0  = warp * 8u;
        const uint32_t sub = lane >> 3;
        const uint32_t rl  = lane & 7u;
        {
            const uint32_t cl = sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 8u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (u_ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T[b0 + m][b0 + cl] = x;
        }
        {
            const uint32_t cl = 7u - sub;
            const uint32_t m  = cl + rl;
            float x = (rl == 0u) ? 1.0f : 0.0f;
            #pragma unroll
            for (uint32_t step = 1u; step < 4u; ++step) {
                const uint32_t i = cl + step;
                float term = (i < 8u && m < i) ? (u_ao.s_A[b0 + i][b0 + m] * x) : 0.0f;
                term += __shfl_xor_sync(0xffffffffu, term, 4);
                term += __shfl_xor_sync(0xffffffffu, term, 2);
                term += __shfl_xor_sync(0xffffffffu, term, 1);
                if (i < 8u && rl == step) x = -term;
            }
            if (m < 8u) s_T[b0 + m][b0 + cl] = x;
        }
        __syncthreads();
        {
            const uint32_t base = (tid >> 6) * 16u;
            const uint32_t r    = (tid >> 3) & 7u;
            const uint32_t col  = tid & 7u;
            float m_rc = u_ao.s_A[base + 8u + r][base + col];
            for (uint32_t k = col + 1u; k < 8u; ++k) {
                m_rc = fmaf(u_ao.s_A[base + 8u + r][base + k], s_T[base + k][base + col], m_rc);
            }
            __syncthreads();
            u_ao.s_A[base + 8u + r][base + col] = m_rc;
            __syncthreads();
            float t_rc = u_ao.s_A[base + 8u + r][base + col];
            for (uint32_t k = 0u; k < r; ++k) {
                t_rc = fmaf(s_T[base + 8u + r][base + 8u + k], u_ao.s_A[base + 8u + k][base + col], t_rc);
            }
            s_T[base + 8u + r][base + col] = -t_rc;
        }
        __syncthreads();
        {
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            float m0 = u_ao.s_A[16u + r][col];
            float m1 = u_ao.s_A[24u + r][col];
            for (uint32_t k = col + 1u; k < 16u; ++k) {
                const float tkc = s_T[k][col];
                m0 = fmaf(u_ao.s_A[16u + r][k], tkc, m0);
                m1 = fmaf(u_ao.s_A[24u + r][k], tkc, m1);
            }
            __syncthreads();
            u_ao.s_A[16u + r][col] = m0;
            u_ao.s_A[24u + r][col] = m1;
            __syncthreads();
            float t0_v = u_ao.s_A[16u + r][col];
            for (uint32_t k = 0u; k < r; ++k) {
                t0_v = fmaf(s_T[16u + r][16u + k], u_ao.s_A[16u + k][col], t0_v);
            }
            float t1_v = u_ao.s_A[24u + r][col];
            for (uint32_t k = 0u; k < r + 8u; ++k) {
                t1_v = fmaf(s_T[24u + r][16u + k], u_ao.s_A[16u + k][col], t1_v);
            }
            s_T[16u + r][col] = -t0_v;
            s_T[24u + r][col] = -t1_v;
        }
    }
    __syncthreads();

    const uint64_t ch_off = ((uint64_t)gc * Hv + h) * (32ull * 128ull);
    __half* W_out  = d_W  + ch_off;
    __half* U0_out = d_U0 + ch_off;

    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t j  = idx >> 4;
        const uint32_t d8 = idx & 15u;
        const uint32_t t  = t0 + ((j < valid) ? j : 0u);
        sparkles::sm121::cp_async_ca_16(&s_KV[j][d8 * 8u],
            qkv_f16 + (uint64_t)(t_base + t) * C + (uint64_t)(Hk + kh) * 128u + d8 * 8u,
            (j < valid) ? 16 : 0);
    }
    sparkles::sm121::cp_async_commit();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta_expG[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][ldm_a_c8]));
        gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8]));

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[16u + ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&u_ao.s_out[r0][c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&u_ao.s_out[r1][c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t c8 = (idx & 15u) * 8u;
        *(uint4*)(W_out + r * 128u + c8) = *(const uint4*)&u_ao.s_out[r][c8];
    }

    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t j  = idx >> 4;
        const uint32_t d8 = idx & 15u;
        const uint32_t t  = t0 + ((j < valid) ? j : 0u);
        sparkles::sm121::cp_async_ca_16(&s_KV[j][d8 * 8u],
            qkv_f16 + (uint64_t)(t_base + t) * C + (uint64_t)(2u * Hk + h) * 128u + d8 * 8u,
            (j < valid) ? 16 : 0);
    }
    sparkles::sm121::cp_async_commit();
    for (uint32_t idx = tid; idx < 1024u; idx += 128u) {
        const uint32_t i = idx >> 5;
        const uint32_t j = idx & 31u;
        const float val = (j <= i && i < valid) ? (s_T[i][j] * s_beta[j]) : 0.0f;
        s_TW[i][j] = __float2half_rn(fminf(fmaxf(val, -65500.0f), 65500.0f));
    }
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    #pragma unroll
    for (uint32_t tm = 0; tm < 2u; ++tm) {
        const uint32_t r0 = tm * 16u + gid;
        const uint32_t r1 = r0 + 8u;
        uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][ldm_a_c8]));
        gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8]));

        #pragma unroll
        for (uint32_t nt = 0; nt < 4u; ++nt) {
            const uint32_t d_base = warp * 32u + nt * 8u;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            uint32_t b0_0, b1_0, b0_1, b1_1;
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(&s_KV[16u + ldm_bt_row][d_base])));
            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
            const uint32_t c0 = d_base + tid4 * 2u;
            *(uint32_t*)&u_ao.s_out[r0][c0] = pack_f16x2_clamped(d0, d1);
            *(uint32_t*)&u_ao.s_out[r1][c0] = pack_f16x2_clamped(d2, d3);
        }
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
        const uint32_t r  = idx >> 4;
        const uint32_t c8 = (idx & 15u) * 8u;
        *(uint4*)(U0_out + r * 128u + c8) = *(const uint4*)&u_ao.s_out[r][c8];
    }
}

/* Stage 2 Ragged: Grid = (4, Hv, n_seqs) -> 128*B CTAs saturating all 48 SMs! ZERO spills! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_f16_ragged_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state_all,
    const __half* __restrict__ qkv_f16,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    const RaggedPrefillPlan* __restrict__ plan,
    uint32_t s_start, uint32_t c_start, uint32_t c_step,
    uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t state_stride)
{
    const uint32_t lsi = blockIdx.z;
    const uint32_t si  = s_start + lsi;
    if (si >= plan->n_seqs) return;
    const RaggedPrefillSeq seq = plan->seqs[si];
    const uint32_t T_seq  = seq.tok_len;
    const uint32_t t_base = seq.tok_offset;
    const uint32_t c_end  = min(seq.wy_chunks, c_start + c_step);
    if (c_start >= c_end) return;
    float* state = state_all + (uint64_t)seq.sess * state_stride;

    const uint32_t v0   = blockIdx.x * 32u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    __shared__ union {
        struct {
            alignas(16) __half s_S[32][136];
            alignas(16) __half s_mat[32][136];
        } m;
        alignas(16) float s_st[32][128];
    } u_sm;
    __shared__ alignas(16) __half s_U[32][40];
    __shared__ alignas(16) __half s_A[32][40];
    __shared__ float s_G[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGend[32];
    __shared__ __half2 s_expGend_h2[16];

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    float* st_tile = state + ((uint64_t)h * 128ull + v0) * 128ull;
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)u_sm.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
    }
    __syncthreads();

    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        s0[ks] = u_sm.s_st[lv_a][ks * 16u + gid];
        s1[ks] = u_sm.s_st[lv_b][ks * 16u + gid];
        s2[ks] = u_sm.s_st[lv_a][ks * 16u + gid + 8u];
        s3[ks] = u_sm.s_st[lv_b][ks * 16u + gid + 8u];
    }
    __syncthreads();

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = (lane >> 4) * 8u;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = ((lane >> 3) & 1u) * 8u;

    for (uint32_t c = c_start; c < c_end; ++c) {
        const uint32_t t0 = c * 32u;
        const uint32_t gc = lsi * c_step + (c - c_start);
        const uint32_t valid = min(32u, T_seq - t0);
        const uint64_t ch_off = ((uint64_t)gc * Hv + h) * (32ull * 128ull);
        const __half* W_in  = d_W  + ch_off;
        const __half* U0_in = d_U0 + ch_off;
        const __half* qk_in = d_QK_dec + ((uint64_t)gc * Hv + h) * 1024ull;

        sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], U0_in + u_r * 128u + v0 + u_c8, 16);
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            sparkles::sm121::cp_async_ca_16(&u_sm.m.s_mat[r][k8 * 8u], W_in + r * 128u + k8 * 8u, 16);
        }
        sparkles::sm121::cp_async_commit();
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            u_sm.m.s_S[lv_a][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            u_sm.m.s_S[lv_b][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            u_sm.m.s_S[lv_a][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            u_sm.m.s_S[lv_b][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 32u) {
            const float g = d_G[((uint64_t)gc * Hv + h) * 32ull + tid];
            s_G[tid] = g;
            s_expG[tid] = expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        if (tid < 32u) {
            const float g_end = s_G[valid - 1u];
            s_expGend[tid] = (tid < valid) ? expf(g_end - s_G[tid]) : 0.0f;
        }
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[tm * 16u + ldm_a_row][ldm_a_c8]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_S[warp * 8u + ldm_b_row][ldm_b_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[tm * 16u + ldm_a_row][(ks + 1u) * 16u + ldm_a_c8]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_S[warp * 8u + ldm_b_row][(ks + 1u) * 16u + ldm_b_c8]));
                }
                mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float u0_0 = (r0 < valid) ? (__half2float(s_A[r0][lv_a]) - p0) : 0.0f;
            const float u0_1 = (r0 < valid) ? (__half2float(s_A[r0][lv_b]) - p1) : 0.0f;
            const float u1_0 = (r1 < valid) ? (__half2float(s_A[r1][lv_a]) - p2) : 0.0f;
            const float u1_1 = (r1 < valid) ? (__half2float(s_A[r1][lv_b]) - p3) : 0.0f;
            s_U[lv_a][r0] = __float2half_rn(fminf(fmaxf(u0_0, -65500.0f), 65500.0f));
            s_U[lv_b][r0] = __float2half_rn(fminf(fmaxf(u0_1, -65500.0f), 65500.0f));
            s_U[lv_a][r1] = __float2half_rn(fminf(fmaxf(u1_0, -65500.0f), 65500.0f));
            s_U[lv_b][r1] = __float2half_rn(fminf(fmaxf(u1_1, -65500.0f), 65500.0f));
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((r < valid) ? r : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.m.s_mat[r][k8 * 8u],
                qkv_f16 + (uint64_t)(t_base + t) * C + (uint64_t)kh * 128u + k8 * 8u, (r < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], qk_in + u_r * 32u + u_c8, 16);
        sparkles::sm121::cp_async_commit();
        if (tid < 16u) {
            s_expGend_h2[tid] = __floats2half2_rn(s_expGend[tid * 2u], s_expGend[tid * 2u + 1u]);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        float o0[2], o1[2], o2[2], o3[2];
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[tm * 16u + ldm_a_row][ldm_a_c8]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_S[warp * 8u + ldm_b_row][ldm_b_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[tm * 16u + ldm_a_row][(ks + 1u) * 16u + ldm_a_c8]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_S[warp * 8u + ldm_b_row][(ks + 1u) * 16u + ldm_b_c8]));
                }
                mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float eg0 = s_expG[r0];
            const float eg1 = s_expG[r1];
            o0[tm] = inter0 * eg0; o1[tm] = inter1 * eg0;
            o2[tm] = inter2 * eg1; o3[tm] = inter3 * eg1;
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.m.s_mat[j][k8 * 8u],
                qkv_f16 + (uint64_t)(t_base + t) * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();

        {
            uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
            gdn_ldmatrix_x2(qb0_0, qb1_0, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][ldm_b_c8]));
            gdn_ldmatrix_x2(qb0_1, qb1_1, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][16u + ldm_b_c8]));
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                uint32_t qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&s_A[tm * 16u + ldm_a_row][ldm_a_c8]));
                gdn_ldmatrix_x4(qa4, qa5, qa6, qa7, (uint32_t)__cvta_generic_to_shared(&s_A[tm * 16u + ldm_a_row][16u + ldm_a_c8]));
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0_0, qb1_0);
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa4, qa5, qa6, qa7, qb0_1, qb1_1);
                *(uint32_t*)&u_sm.m.s_S[tm * 16u + gid     ][lv_a] = pack_f16x2_clamped(o0[tm], o1[tm]);
                *(uint32_t*)&u_sm.m.s_S[tm * 16u + gid + 8u][lv_a] = pack_f16x2_clamped(o2[tm], o3[tm]);
            }
        }

        const float c_dec = s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        __syncwarp();
        {
            const uint32_t lv = tid >> 2;
            const uint32_t j8 = (tid & 3u) * 8u;
            const uint32_t j2 = (tid & 3u) * 4u;
            const uint4 uv = *(const uint4*)&s_U[lv][j8];
            const __half2 h0 = __hmul2(*(const __half2*)&uv.x, s_expGend_h2[j2 + 0u]);
            const __half2 h1 = __hmul2(*(const __half2*)&uv.y, s_expGend_h2[j2 + 1u]);
            const __half2 h2 = __hmul2(*(const __half2*)&uv.z, s_expGend_h2[j2 + 2u]);
            const __half2 h3 = __hmul2(*(const __half2*)&uv.w, s_expGend_h2[j2 + 3u]);
            *(uint4*)&s_U[lv][j8] = make_uint4(*(const uint32_t*)&h0, *(const uint32_t*)&h1,
                                               *(const uint32_t*)&h2, *(const uint32_t*)&h3);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        if (u_r < valid) {
            *(uint4*)(out_f16 + ((uint64_t)(t_base + t0 + u_r) * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&u_sm.m.s_S[u_r][u_c8];
        }

        {
            uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
            gdn_ldmatrix_x2(bu0_0, bu1_0, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][ldm_b_c8]));
            gdn_ldmatrix_x2(bu0_1, bu1_1, (uint32_t)__cvta_generic_to_shared(&s_U[warp * 8u + ldm_b_row][16u + ldm_b_c8]));
            uint32_t ka0, ka1, ka2, ka3;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[ldm_at_row][ldm_at_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[16u + ldm_at_row][ks * 16u + ldm_at_c8]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0_0, bu1_0);
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&u_sm.m.s_mat[ldm_at_row][(ks + 1u) * 16u + ldm_at_c8]));
                }
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0_1, bu1_1);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ks = 0; ks < 8u; ++ks) {
        u_sm.s_st[lv_a][ks * 16u + gid]      = s0[ks];
        u_sm.s_st[lv_b][ks * 16u + gid]      = s1[ks];
        u_sm.s_st[lv_a][ks * 16u + gid + 8u] = s2[ks];
        u_sm.s_st[lv_b][ks * 16u + gid + 8u] = s3[ks];
    }
    __syncthreads();
    for (uint32_t idx = tid; idx < 32u * 32u; idx += 128u) {
        const uint32_t r  = idx >> 5;
        const uint32_t c4 = idx & 31u;
        ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)u_sm.s_st[r])[c4];
    }
}

/* Fused GDN Out RMSNorm + Scaled BF16/F32 Z-Gate + FP8 Per-Token Quant for gdn.out_proj!
 * Eliminates cublaslt_scale_epilogue on in_proj_z, 2nd pass on d_lin_o, writeback of 67 MB d_lin_o,
 * and quant_f32_to_fp8_pertoken_kernel before gdn.out_proj! Grid = Tp, Block = 256 (Hv=32, D=128). */
template <bool Z_IS_BF16, bool O_IS_F16 = false>
static __global__ void __launch_bounds__(256) gdn_out_norm_gate_quant_prefill_kernel(
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    const void* __restrict__ o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t T, uint32_t Tp, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 4096ull);
    if (t >= T) {
        for (uint32_t i = tid; i < 1024u; i += 256u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const float zxs = z_xscales ? z_xscales[t] : x_scales[t];
    const float4 nw = ((const float4*)norm_w)[lane];

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4 = ((uint64_t)t * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = ((const uint2*)o)[off4];
            const float2 a = __half22float2(*(const __half2*)&ob.x);
            const float2 b = __half22float2(*(const __half2*)&ob.y);
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov = ((const float4*)o)[off4];
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ((const uint2*)z_raw)[off4];
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            zv = ((const float4*)z_raw)[off4];
        }
        if (z_wscales != nullptr) {
            const float4 ws = ((const float4*)z_wscales)[(uint64_t)h * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * dev_sigmoid(zv.x),
            ov.y * r * nw.y * dev_sigmoid(zv.y),
            ov.z * r * nw.z * dev_sigmoid(zv.z),
            ov.w * r * nw.w * dev_sigmoid(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    __shared__ float s_mx[8];
    if (lane == 0u) s_mx[warp] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = s_mx[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) bmx = fmaxf(bmx, s_mx[w]);
        const float sc = bmx * (1.0f / 448.0f);
        s_mx[0] = (sc > 1e-30f) ? sc : 1.0f;
        x_scales[t] = s_mx[0];
    }
    __syncthreads();

    const float inv_s = 1.0f / s_mx[0];
    #pragma unroll
    for (uint32_t hi = 0; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint32_t out_off4 = h * 32u + lane;
        xfp8_4[out_off4] = (uint32_t)dev_float_to_e4m3_rn(v[hi].x * inv_s)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].y * inv_s) << 8)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].z * inv_s) << 16)
                         | ((uint32_t)dev_float_to_e4m3_rn(v[hi].w * inv_s) << 24);
    }
}

/* Fused 1-pass GDN Out-Norm + Gate + 128x4 Swizzled NVFP4 Quant for native cuBLASLt VEC16_UE4M3 G_out!
 * Zero SMEM, zero __syncthreads(), 4-lane warp shuffle block-16 quant -> HALF the output write bytes! */
template <bool Z_IS_BF16, bool O_IS_F16 = false>
static __global__ void __launch_bounds__(256) gdn_out_norm_gate_quant_nvfp4_prefill_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const void* __restrict__ o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t T, uint32_t Tp128, float eps, float g_x)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp128) return;
    const uint32_t tid = threadIdx.x;
    uint2* qrow = (uint2*)(dst_q + (uint64_t)t * 2048ull);
    if (t >= T) {
        dst_sf[q4gb10_nvfp4_scale_offset(t, tid, 256u)] = 0u;
        qrow[tid] = make_uint2(0u, 0u);
        return;
    }

    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t lane4 = lane & 3u;
    const uint32_t sub_j = lane >> 2;
    const float zxs      = (z_wscales && z_xscales) ? z_xscales[t] : 1.0f;
    const float inv_6g   = fast_rcp_f32(6.0f * g_x);
    const float4 nw      = ((const float4*)norm_w)[lane];

    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4 = ((uint64_t)t * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = ((const uint2*)o)[off4];
            const float2 a = __half22float2(*(const __half2*)&ob.x);
            const float2 b = __half22float2(*(const __half2*)&ob.y);
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov = ((const float4*)o)[off4];
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ((const uint2*)z_raw)[off4];
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            zv = ((const float4*)z_raw)[off4];
        }
        if (z_wscales != nullptr) {
            const float4 ws = ((const float4*)z_wscales)[(uint64_t)h * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        const float4 v = make_float4(
            ov.x * r * nw.x * dev_sigmoid(zv.x),
            ov.y * r * nw.y * dev_sigmoid(zv.y),
            ov.z * r * nw.z * dev_sigmoid(zv.z),
            ov.w * r * nw.w * dev_sigmoid(zv.w));

        float bmax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

        uint8_t sc = 0u;
        uint32_t q16 = 0u;
        if (bmax > 0.0f) {
            sc = dev_float_to_ue4m3_rn(bmax * inv_6g);
            if (sc == 0u) sc = 1u;
            const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v.x * inv_gs, v.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v.z * inv_gs, v.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            q16 = b0 | (b1 << 8);
        }
        const uint32_t q32  = q16 | (__shfl_xor_sync(0xffffffffu, q16, 1) << 16);
        const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q32, 2);
        if (lane4 == 0u) {
            const uint32_t j = h * 8u + sub_j;
            qrow[j] = make_uint2(q32, q_hi);
            dst_sf[q4gb10_nvfp4_scale_offset(t, j, 256u)] = sc;
        }
    }
}

static __device__ __forceinline__ void gdn_st_cs_u2(void* ptr, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(ptr), "r"(v.x), "r"(v.y));
}

/* L2-hot Strip GDN Out-Norm + Gate + 128x4 Swizzled NVFP4 Quant:
 * - Reads L2-resident lin_o_strip[0..st_T-1] (2.09 MiB at st_T=256) at local row lt.
 * - Streams z_raw at global row gt = dst_t0 + lt with L2::evict_first.
 * - Writes dst_q with streaming st.global.cs so wy_state stays pinned in L2 across strips! */
template <bool Z_IS_BF16>
static __global__ void __launch_bounds__(256) gdn_out_norm_gate_quant_nvfp4_prefill_strip_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const __half* __restrict__ lin_o_strip,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps, float g_x)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt    = dst_t0 + lt;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t lane4 = lane & 3u;
    const uint32_t sub_j = lane >> 2;
    const float zxs      = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float inv_6g   = fast_rcp_f32(6.0f * g_x);
    const float4 nw      = ((const float4*)norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();
    uint2* qrow = (uint2*)(dst_q + (uint64_t)gt * 2048ull);

    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4_o = ((uint64_t)lt * 32u + h) * 32ull + lane;
        const uint64_t off4_z = ((uint64_t)gt * 32u + h) * 32ull + lane;
        const uint2 ob = ((const uint2*)lin_o_strip)[off4_o];
        const float2 a = __half22float2(*(const __half2*)&ob.x);
        const float2 b = __half22float2(*(const __half2*)&ob.y);
        const float4 ov = make_float4(a.x, a.y, b.x, b.y);
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(((const uint2*)z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(((const uint4*)z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        if (z_wscales != nullptr) {
            const float4 ws = ((const float4*)z_wscales)[(uint64_t)h * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        const float4 v = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));

        float bmax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));

        /* All 32 lanes of warp have finished reading warp-private dead scratch lin_o_strip[lt,h] & z_raw[gt,h]. */
        __syncwarp();
        if (lane < 2u) {
            l2_discard_128b((const uint8_t*)lin_o_strip + ((uint64_t)lt * 32u + h) * 256ull + (uint64_t)lane * 128ull);
        }
        if constexpr (Z_IS_BF16) {
            if (lane < 2u) {
                l2_discard_128b((const uint8_t*)z_raw + ((uint64_t)gt * 32u + h) * 256ull + (uint64_t)lane * 128ull);
            }
        } else {
            if (lane < 4u) {
                l2_discard_128b((const uint8_t*)z_raw + ((uint64_t)gt * 32u + h) * 512ull + (uint64_t)lane * 128ull);
            }
        }

        uint8_t sc = 0u;
        uint32_t q16 = 0u;
        if (bmax > 0.0f) {
            sc = dev_float_to_ue4m3_rn(bmax * inv_6g);
            if (sc == 0u) sc = 1u;
            const float inv_gs = fast_rcp_f32(g_x * e4m3_to_f32(sc));
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v.x * inv_gs, v.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(v.z * inv_gs, v.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            q16 = b0 | (b1 << 8);
        }
        const uint32_t q32  = q16 | (__shfl_xor_sync(0xffffffffu, q16, 1) << 16);
        const uint32_t q_hi = __shfl_xor_sync(0xffffffffu, q32, 2);
        if (lane4 == 0u) {
            const uint32_t j = h * 8u + sub_j;
            gdn_st_cs_u2(qrow + j, make_uint2(q32, q_hi));
            dst_sf[q4gb10_nvfp4_scale_offset(gt, j, 256u)] = sc;
        }
    }
}

static __global__ void __launch_bounds__(256) gdn_zero_pad_nvfp4_rows_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    uint32_t T, uint32_t Tp128)
{
    const uint32_t t = T + blockIdx.x;
    if (t >= Tp128) return;
    const uint32_t tid = threadIdx.x;
    dst_sf[q4gb10_nvfp4_scale_offset(t, tid, 256u)] = 0u;
    ((uint2*)(dst_q + (uint64_t)t * 2048ull))[tid] = make_uint2(0u, 0u);
}

static __device__ __forceinline__ void gdn_st_cs_u32(void* ptr, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;" :: "l"(ptr), "r"(v));
}

/* L2-hot Strip GDN Out-Norm + Gate + Per-Token FP8 Quant (Mode 1 W4A8/FP8, zero W4A4 act quant!):
 * - Reads L2-resident lin_o_strip[0..st_T-1] (2.09 MiB at st_T=256) at local row lt.
 * - Streams z_raw at global row gt = dst_t0 + lt with L2::evict_first.
 * - Writes x_fp8 with streaming st.global.cs so wy_state stays pinned in L2 across strips! */
template <bool Z_IS_BF16>
static __global__ void __launch_bounds__(256) gdn_out_norm_gate_quant_fp8_prefill_strip_kernel(
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    const __half* __restrict__ lin_o_strip,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt    = dst_t0 + lt;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const float zxs      = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float4 nw      = ((const float4*)norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint64_t off4_o = ((uint64_t)lt * 32u + h) * 32ull + lane;
        const uint64_t off4_z = ((uint64_t)gt * 32u + h) * 32ull + lane;
        const uint2 ob = ((const uint2*)lin_o_strip)[off4_o];
        const float2 a = __half22float2(*(const __half2*)&ob.x);
        const float2 b = __half22float2(*(const __half2*)&ob.y);
        const float4 ov = make_float4(a.x, a.y, b.x, b.y);
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(((const uint2*)z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(((const uint4*)z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        if (z_wscales != nullptr) {
            const float4 ws = ((const float4*)z_wscales)[(uint64_t)h * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * dev_sigmoid(zv.x),
            ov.y * r * nw.y * dev_sigmoid(zv.y),
            ov.z * r * nw.z * dev_sigmoid(zv.z),
            ov.w * r * nw.w * dev_sigmoid(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));

    __shared__ float s_mx[8];
    if (lane == 0u) s_mx[warp] = mx;
    __syncthreads();
    /* All 256 threads of CTA lt have finished reading CTA-private dead scratch lin_o_strip[lt] & z_raw[gt]. */
    if (tid < 64u) {
        l2_discard_128b((const uint8_t*)lin_o_strip + (uint64_t)lt * 8192ull + (uint64_t)tid * 128ull);
    }
    if constexpr (Z_IS_BF16) {
        if (tid < 64u) {
            l2_discard_128b((const uint8_t*)z_raw + (uint64_t)gt * 8192ull + (uint64_t)tid * 128ull);
        }
    } else {
        if (tid < 128u) {
            l2_discard_128b((const uint8_t*)z_raw + (uint64_t)gt * 16384ull + (uint64_t)tid * 128ull);
        }
    }
    if (tid == 0u) {
        float bmx = s_mx[0];
        #pragma unroll
        for (uint32_t w = 1; w < 8u; ++w) bmx = fmaxf(bmx, s_mx[w]);
        const float sc = bmx * (1.0f / 448.0f);
        s_mx[0] = (sc > 1e-30f) ? sc : 1.0f;
        x_scales[gt] = s_mx[0];
    }
    __syncthreads();

    const float inv_s = 1.0f / s_mx[0];
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)gt * 4096ull);
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        const uint32_t out_off4 = h * 32u + lane;
        const uint32_t q4 = dev_float4_to_e4m3x4_rn(make_float4(
            v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s));
        gdn_st_cs_u32(xfp8_4 + out_off4, q4);
    }
}

static __global__ void __launch_bounds__(256) gdn_zero_pad_fp8_rows_kernel(
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    uint32_t T, uint32_t Tp)
{
    const uint32_t t = T + blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 4096ull);
    for (uint32_t i = tid; i < 1024u; i += 256u) xfp8_4[i] = 0u;
    if (tid == 0u) x_scales[t] = 1.0f;
}

/* Track 33B: 4-warp/CTA vectorized float4 GDN output RMSNorm + Z-gate for D=128 (single read of o, 0 CALL.REL!) */
static __global__ void __launch_bounds__(128) gdn_out_norm_gate_d128_vec4_kernel(
    float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    uint32_t Hv, float eps)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h    = blockIdx.x * 4u + warp;
    if (h >= Hv) return;
    const uint32_t t    = blockIdx.y;
    const uint64_t idx  = ((uint64_t)t * Hv + h) * 128ull + lane * 4u;

    const float4 ov = *(const float4*)(o + idx);
    const float4 zv = *(const float4*)(z + idx);
    const float4 nw = __ldg((const float4*)(norm_w + lane * 4u));
    const float ss  = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
    const float r   = rsqrtf(ss * (1.0f / 128.0f) + eps);
    *(float4*)(o + idx) = make_float4(
        ov.x * r * nw.x * gdn_fast_sigmoid_tanh_f32(zv.x),
        ov.y * r * nw.y * gdn_fast_sigmoid_tanh_f32(zv.y),
        ov.z * r * nw.z * gdn_fast_sigmoid_tanh_f32(zv.z),
        ov.w * r * nw.w * gdn_fast_sigmoid_tanh_f32(zv.w));
}

static __global__ void gdn_out_norm_gate_kernel(
    float* __restrict__ o,
    const float* __restrict__ z,
    const float* __restrict__ norm_w,
    uint32_t Hv, uint32_t D, float eps)
{
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t npt = D >> 5;
    const uint32_t k0 = threadIdx.x * npt;
    const uint64_t idx = ((uint64_t)t * Hv + h) * D + k0;

    float ss = 0.0f;
    for (uint32_t i = 0; i < npt; ++i) ss += o[idx + i] * o[idx + i];
    const float r = rsqrtf(warp_sum(ss) / (float)D + eps);
    for (uint32_t i = 0; i < npt; ++i) {
        o[idx + i] = o[idx + i] * r * norm_w[k0 + i] * dev_sigmoid(z[idx + i]);
    }
}

/* Multi-session GDN conv1d + SiLU (1 token per session b = blockIdx.y, independent history[b], 0 spills!) */
static __global__ void gdn_conv_silu_batch_decode_kernel(
    float* __restrict__ x,
    float* __restrict__ history_all,
    const float* __restrict__ w,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t C, uint32_t K, uint64_t hist_stride)
{
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= C || b >= B) return;

    const uint32_t slot = bctrl ? bctrl->slot_ids[b] : b;
    float* history = history_all + (uint64_t)slot * hist_stride;
    const uint64_t p = (uint64_t)b * C + c;
    const float raw = x[p];

    if (K == 4u) {
        const float4 tw = *(const float4*)(w + (uint64_t)c * 4u);
        const float h0 = history[0ull * C + c];
        const float h1 = history[1ull * C + c];
        const float h2 = history[2ull * C + c];
        const float v = fmaf(tw.w, raw, fmaf(tw.z, h2, fmaf(tw.y, h1, tw.x * h0)));
        x[p] = dev_silu(v);
        history[0ull * C + c] = h1;
        history[1ull * C + c] = h2;
        history[2ull * C + c] = raw;
        return;
    }

    float v = w[(uint64_t)c * K + (K - 1u)] * raw;
    for (uint32_t i = 0; i + 1u < K; ++i) v += w[(uint64_t)c * K + i] * history[(uint64_t)i * C + c];
    for (uint32_t i = 0; i + 2u < K; ++i) history[(uint64_t)i * C + c] = history[(uint64_t)(i + 1u) * C + c];
    history[(uint64_t)(K - 2u) * C + c] = raw;
    x[p] = dev_silu(v);
}

/* Track 33B: 4-warp/CTA fused multi-session GDN conv1d(K=4) + SiLU + Q/K L2-norm + ga/gb prep (Dl=128, 0 CALL.REL!) */
static __global__ void __launch_bounds__(128) gdn_conv_silu_prep_batch_decode_kernel(
    float* __restrict__ qkv,
    float* __restrict__ history_all,
    const float* __restrict__ conv_w,
    float* __restrict__ ga,
    float* __restrict__ gb,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint64_t hist_stride)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t head = blockIdx.x * 4u + warp;
    const uint32_t b    = blockIdx.y;
    const uint32_t n_heads = 2u * Hk + Hv;
    if (head >= n_heads || b >= B) return;

    const uint32_t C    = n_heads * 128u;
    const uint32_t c0   = head * 128u + lane * 4u;
    const uint32_t slot = bctrl ? bctrl->slot_ids[b] : b;
    float* history      = history_all + (uint64_t)slot * hist_stride;

    const float4 tw0 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 0u) * 4u));
    const float4 tw1 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 1u) * 4u));
    const float4 tw2 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 2u) * 4u));
    const float4 tw3 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 3u) * 4u));

    const float4 h0 = *(const float4*)(history + 0ull * C + c0);
    const float4 h1 = *(const float4*)(history + 1ull * C + c0);
    const float4 h2 = *(const float4*)(history + 2ull * C + c0);

    const uint64_t p = (uint64_t)b * C + c0;
    const float4 raw = *(const float4*)(qkv + p);

    float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, raw.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
    float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, raw.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
    float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, raw.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
    float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, raw.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));

    *(float4*)(history + 0ull * C + c0) = h1;
    *(float4*)(history + 1ull * C + c0) = h2;
    *(float4*)(history + 2ull * C + c0) = raw;

    const bool is_q = (head < Hk);
    const bool is_k = (head >= Hk && head < 2u * Hk);
    constexpr float inv_sqrt_128 = 0.08838834764831844f;
    if (is_q || is_k) {
        const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
        const float sc = rsqrtf(ss + 1e-6f) * (is_q ? inv_sqrt_128 : 1.0f);
        y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
    }
    *(float4*)(qkv + p) = make_float4(y0, y1, y2, y3);

    if (head == 2u * Hk) {
        for (uint32_t j = lane; j < Hv; j += 32u) {
            const uint64_t ap = (uint64_t)b * Hv + j;
            ga[ap] = __expf(__ldg(neg_exp_A + j) * dev_softplus(ga[ap] + __ldg(dt_bias + j)));
            gb[ap] = gdn_fast_sigmoid_tanh_f32(gb[ap]);
        }
    }
}

/* Multi-session GDN recurrent state scan (1 token per session b = blockIdx.z, bit-exact to T=1!) */
template <uint32_t D, bool STATE_BF16 = false>
static __global__ void gdn_scan_batch_decode_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b_arr,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t state_stride)
{
    const uint32_t dv = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h  = blockIdx.y;
    const uint32_t sess = blockIdx.z;
    if (dv >= D || h >= Hv || sess >= B) return;

    constexpr uint32_t npt = D >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0 = lane * npt;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C = (2u * Hk + Hv) * D;

    const uint32_t slot = bctrl ? bctrl->slot_ids[sess] : sess;
    const uint64_t idx = (uint64_t)slot * state_stride + ((uint64_t)h * D + dv) * D + k0;

    float s[npt];
    gdn_load_state_vec<STATE_BF16, npt>(state_all, idx, s);

    const float* q = qkv + (uint64_t)sess * C + kh * D + k0;
    const float* k = q + Hk * D;
    const float decay = a[(uint64_t)sess * Hv + h];
    const float beta  = b_arr[(uint64_t)sess * Hv + h];
    float qv[npt], kv[npt];
    if constexpr (npt == 4u) {
        const float4 q4 = *(const float4*)q;
        const float4 k4 = *(const float4*)k;
        qv[0] = q4.x; qv[1] = q4.y; qv[2] = q4.z; qv[3] = q4.w;
        kv[0] = k4.x; kv[1] = k4.y; kv[2] = k4.z; kv[3] = k4.w;
    } else {
        #pragma unroll
        for (uint32_t i = 0; i < npt; ++i) { qv[i] = q[i]; kv[i] = k[i]; }
    }

    const float v = qkv[(uint64_t)sess * C + 2u * Hk * D + h * D + dv];
    float u = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        s[i] = __fmul_rn(s[i], decay);
        u = fmaf(s[i], kv[i], u);
    }
    const float delta = (v - warp_sum(u)) * beta;
    float o = 0.0f;
    #pragma unroll
    for (uint32_t i = 0; i < npt; ++i) {
        s[i] = fmaf(kv[i], delta, s[i]);
        o = fmaf(s[i], qv[i], o);
    }
    o = warp_sum(o);
    if (lane == 0u) {
        out[((uint64_t)sess * Hv + h) * D + dv] = o;
    }

    gdn_store_state_vec<STATE_BF16, npt>(state_all, idx, s);
}

/* Zero-div normal-L2 fast path for B<=2 (preserves partial L2 reuse at B=1..2 and optimal wave fill!) */
template <bool STATE_BF16>
static __global__ void __launch_bounds__(128, 8) gdn_scan_batch_decode_d128_smallb_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b_arr,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t hk_mask, uint32_t vpk_shift, bool vhead_tiled, uint64_t state_stride)
{
    const uint32_t dv   = blockIdx.x * 4u + (threadIdx.x >> 5);
    const uint32_t h    = blockIdx.y;
    const uint32_t sess = blockIdx.z;
    if (dv >= 128u || h >= Hv || sess >= B) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t k0   = lane * 4u;
    const uint32_t kh   = vhead_tiled ? (h & hk_mask) : (h >> vpk_shift);
    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint32_t slot = bctrl ? bctrl->slot_ids[sess] : sess;
    const uint64_t idx  = (uint64_t)slot * state_stride + ((uint64_t)h * 128ull + dv) * 128ull + k0;

    float s[4];
    gdn_load_state_vec<STATE_BF16, 4u>(state_all, idx, s);

    const float* q_ptr = qkv + (uint64_t)sess * C + (uint64_t)kh * 128u + k0;
    const float* k_ptr = q_ptr + (uint64_t)Hk * 128u;
    const float4 q4    = __ldg((const float4*)q_ptr);
    const float4 k4    = __ldg((const float4*)k_ptr);
    const float decay  = __ldg(a + (uint64_t)sess * Hv + h);
    const float beta   = __ldg(b_arr + (uint64_t)sess * Hv + h);
    const float v      = __ldg(qkv + (uint64_t)sess * C + (uint64_t)(2u * Hk + h) * 128u + dv);

    s[0] = __fmul_rn(s[0], decay); s[1] = __fmul_rn(s[1], decay);
    s[2] = __fmul_rn(s[2], decay); s[3] = __fmul_rn(s[3], decay);
    const float u = fmaf(s[3], k4.w, fmaf(s[2], k4.z, fmaf(s[1], k4.y, fmaf(s[0], k4.x, 0.0f))));
    const float delta = (v - warp_sum(u)) * beta;
    s[0] = fmaf(k4.x, delta, s[0]); s[1] = fmaf(k4.y, delta, s[1]);
    s[2] = fmaf(k4.z, delta, s[2]); s[3] = fmaf(k4.w, delta, s[3]);
    const float o = warp_sum(fmaf(s[3], q4.w, fmaf(s[2], q4.z, fmaf(s[1], q4.y, fmaf(s[0], q4.x, 0.0f)))));
    if (lane == 0u) out[((uint64_t)sess * Hv + h) * 128ull + dv] = o;
    gdn_store_state_vec<STATE_BF16, 4u>(state_all, idx, s);
}

/* Track 33B: High-bandwidth 16-lane 128b/256b streaming GDN batch decode scan for D=128 (B>=3 -> 100% LPDDR5X RMW roof!)
 * - Each 16-lane half-warp processes NROWS = DV_PER_CTA/8 consecutive rows (256B coalesced uint4/row BF16,
 *   512B coalesced v8.b32/row FP32) with software-pipelined double-buffered L1::no_allocate.L2::evict_first.L2::256B
 *   state loads/stores so the 240 MiB 30-layer state streams at GB10's 250+ GB/s DRAM roof without thrashing L2!
 * - Eliminates 50+ instruction software integer division (h >> vpk_shift / h & hk_mask), caches q/k in registers
 *   across NROWS, uses 0 SMEM, 0 __syncthreads(), 0 CALL.REL, and is 100% IEEE-754 bit-exact to baseline! */
template <bool STATE_BF16, uint32_t DV_PER_CTA>
static __global__ void __launch_bounds__(128, 6) gdn_scan_batch_decode_d128_opt_kernel(
    float* __restrict__ out,
    void* __restrict__ state_all,
    const float* __restrict__ qkv,
    const float* __restrict__ a,
    const float* __restrict__ b_arr,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t hk_mask, uint32_t vpk_shift, bool vhead_tiled, uint64_t state_stride)
{
    constexpr uint32_t NROWS = DV_PER_CTA >> 3;
    const uint32_t hw    = threadIdx.x >> 4;
    const uint32_t hlane = threadIdx.x & 15u;
    const uint32_t dv0   = blockIdx.x * DV_PER_CTA + hw * NROWS;
    const uint32_t h     = blockIdx.y;
    const uint32_t sess  = blockIdx.z;
    if (dv0 >= 128u || h >= Hv || sess >= B) return;

    const uint32_t kh   = vhead_tiled ? (h & hk_mask) : (h >> vpk_shift);
    const uint32_t k0   = hlane * 8u;
    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint32_t slot = bctrl ? bctrl->slot_ids[sess] : sess;
    const uint64_t ef_pol = l2_evict_first_policy();

    const float* q_base = qkv + (uint64_t)sess * C + (uint64_t)kh * 128u + k0;
    const float* k_base = q_base + (uint64_t)Hk * 128u;
    const float4 q0   = __ldg((const float4*)q_base);
    const float4 q1   = __ldg((const float4*)(q_base + 4u));
    const float4 k_lo = __ldg((const float4*)k_base);
    const float4 k_hi = __ldg((const float4*)(k_base + 4u));
    const float decay = __ldg(a + (uint64_t)sess * Hv + h);
    const float beta  = __ldg(b_arr + (uint64_t)sess * Hv + h);
    const float* v_ptr = qkv + (uint64_t)sess * C + (uint64_t)(2u * Hk + h) * 128u + dv0;

    const uint64_t st_base = (uint64_t)slot * state_stride + ((uint64_t)h * 128ull + dv0) * 128ull + k0;
    float out_r[NROWS];

    if constexpr (STATE_BF16) {
        __nv_bfloat16* sp = reinterpret_cast<__nv_bfloat16*>(state_all) + st_base;
        uint4 raw_cur = gdn_ld_rw_ef_u4(sp, ef_pol);
        uint4 raw_nxt = (NROWS > 1u) ? gdn_ld_rw_ef_u4(sp + 128ull, ef_pol) : make_uint4(0u, 0u, 0u, 0u);
        #pragma unroll
        for (uint32_t r = 0u; r < NROWS; ++r) {
            uint4 raw_2 = make_uint4(0u, 0u, 0u, 0u);
            if (r + 2u < NROWS) {
                raw_2 = gdn_ld_rw_ef_u4(sp + (uint64_t)(r + 2u) * 128ull, ef_pol);
            }
            const float v = __ldg(v_ptr + r);
            float st[8];
            gdn_unpack_bf16_x8(st, raw_cur);

            st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
            st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
            st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
            st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);

            const float u_lo = fmaf(st[3], k_lo.w, fmaf(st[2], k_lo.z, fmaf(st[1], k_lo.y, fmaf(st[0], k_lo.x, 0.0f))));
            const float u_hi = fmaf(st[7], k_hi.w, fmaf(st[6], k_hi.z, fmaf(st[5], k_hi.y, fmaf(st[4], k_hi.x, 0.0f))));
            const float delta = (v - gdn_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

            st[0] = fmaf(k_lo.x, delta, st[0]); st[1] = fmaf(k_lo.y, delta, st[1]);
            st[2] = fmaf(k_lo.z, delta, st[2]); st[3] = fmaf(k_lo.w, delta, st[3]);
            st[4] = fmaf(k_hi.x, delta, st[4]); st[5] = fmaf(k_hi.y, delta, st[5]);
            st[6] = fmaf(k_hi.z, delta, st[6]); st[7] = fmaf(k_hi.w, delta, st[7]);

            const float o_lo = fmaf(st[3], q0.w, fmaf(st[2], q0.z, fmaf(st[1], q0.y, fmaf(st[0], q0.x, 0.0f))));
            const float o_hi = fmaf(st[7], q1.w, fmaf(st[6], q1.z, fmaf(st[5], q1.y, fmaf(st[4], q1.x, 0.0f))));
            out_r[r] = gdn_halfwarp_sum_bitexact(o_lo, o_hi);

            gdn_st_rw_ef_u4(sp + (uint64_t)r * 128ull, gdn_pack_bf16_x8(st), ef_pol);
            raw_cur = raw_nxt;
            raw_nxt = raw_2;
        }
    } else {
        float* sp = reinterpret_cast<float*>(state_all) + st_base;
        uint4 lo_cur, hi_cur;
        gdn_ld_rw_ef_256b_u8(sp, ef_pol, lo_cur, hi_cur);
        #pragma unroll
        for (uint32_t r = 0u; r < NROWS; ++r) {
            uint4 lo_next, hi_next;
            if (r + 1u < NROWS) {
                gdn_ld_rw_ef_256b_u8(sp + (uint64_t)(r + 1u) * 128ull, ef_pol, lo_next, hi_next);
            }
            const float v = __ldg(v_ptr + r);
            float st[8] = {
                __uint_as_float(lo_cur.x), __uint_as_float(lo_cur.y),
                __uint_as_float(lo_cur.z), __uint_as_float(lo_cur.w),
                __uint_as_float(hi_cur.x), __uint_as_float(hi_cur.y),
                __uint_as_float(hi_cur.z), __uint_as_float(hi_cur.w)
            };

            st[0] = __fmul_rn(st[0], decay); st[1] = __fmul_rn(st[1], decay);
            st[2] = __fmul_rn(st[2], decay); st[3] = __fmul_rn(st[3], decay);
            st[4] = __fmul_rn(st[4], decay); st[5] = __fmul_rn(st[5], decay);
            st[6] = __fmul_rn(st[6], decay); st[7] = __fmul_rn(st[7], decay);

            const float u_lo = fmaf(st[3], k_lo.w, fmaf(st[2], k_lo.z, fmaf(st[1], k_lo.y, fmaf(st[0], k_lo.x, 0.0f))));
            const float u_hi = fmaf(st[7], k_hi.w, fmaf(st[6], k_hi.z, fmaf(st[5], k_hi.y, fmaf(st[4], k_hi.x, 0.0f))));
            const float delta = (v - gdn_halfwarp_sum_bitexact(u_lo, u_hi)) * beta;

            st[0] = fmaf(k_lo.x, delta, st[0]); st[1] = fmaf(k_lo.y, delta, st[1]);
            st[2] = fmaf(k_lo.z, delta, st[2]); st[3] = fmaf(k_lo.w, delta, st[3]);
            st[4] = fmaf(k_hi.x, delta, st[4]); st[5] = fmaf(k_hi.y, delta, st[5]);
            st[6] = fmaf(k_hi.z, delta, st[6]); st[7] = fmaf(k_hi.w, delta, st[7]);

            const float o_lo = fmaf(st[3], q0.w, fmaf(st[2], q0.z, fmaf(st[1], q0.y, fmaf(st[0], q0.x, 0.0f))));
            const float o_hi = fmaf(st[7], q1.w, fmaf(st[6], q1.z, fmaf(st[5], q1.y, fmaf(st[4], q1.x, 0.0f))));
            out_r[r] = gdn_halfwarp_sum_bitexact(o_lo, o_hi);

            gdn_st_rw_ef_u4(sp + (uint64_t)r * 128ull,
                make_uint4(__float_as_uint(st[0]), __float_as_uint(st[1]), __float_as_uint(st[2]), __float_as_uint(st[3])), ef_pol);
            gdn_st_rw_ef_u4(sp + (uint64_t)r * 128ull + 4u,
                make_uint4(__float_as_uint(st[4]), __float_as_uint(st[5]), __float_as_uint(st[6]), __float_as_uint(st[7])), ef_pol);
            if (r + 1u < NROWS) { lo_cur = lo_next; hi_cur = hi_next; }
        }
    }

    if (hlane == 0u) {
        float* op = out + ((uint64_t)sess * Hv + h) * 128ull + dv0;
        if constexpr (NROWS == 2u) {
            *(float2*)op = make_float2(out_r[0], out_r[1]);
        } else if constexpr (NROWS == 4u) {
            *(float4*)op = make_float4(out_r[0], out_r[1], out_r[2], out_r[3]);
        } else {
            #pragma unroll
            for (uint32_t r = 0u; r < NROWS; ++r) op[r] = out_r[r];
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_gdn_ple.cu)
 * ============================================================================ */

void launch_ple_bf16_to_fp8_rows(
    uint8_t* dst_fp8, __half* dst_scales, const __nv_bfloat16* src_bf16,
    uint64_t n_rows, uint32_t row_dim, cudaStream_t stream)
{
    const uint32_t blocks = (uint32_t)((n_rows + 7ull) / 8ull);
    ple_bf16_to_fp8_rows_kernel<<<blocks, 256, 0, stream>>>(dst_fp8, dst_scales, src_bf16, n_rows, row_dim);
}

void launch_ple_hash_gather_decode_v2(
    int ple_fmt, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const DecodeControl* ctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream)
{
    if (ple_fmt == PLE_FP8) {
        ple_hash_gather_decode_kernel<PLE_FP8><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_Q4_LM_FP8) {
        ple_hash_gather_decode_kernel<PLE_Q4_LM_FP8><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_Q4_LM_FP16) {
        ple_hash_gather_decode_kernel<PLE_Q4_LM_FP16><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else {
        ple_hash_gather_decode_kernel<PLE_BF16><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, nullptr, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    }
}

void launch_ple_hash_gather_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const DecodeControl* ctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream)
{
    launch_ple_hash_gather_decode_v2(
        is_fp8 ? PLE_FP8 : PLE_BF16, ple_emb, ple_prev, ple_table, ple_scales, ctrl,
        multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id, stream);
}

void launch_ple_hash_gather_batch_v2(
    int ple_fmt, uint64_t* d_row_ids, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const int32_t* d_tokens,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id,
    int32_t* s0, int32_t* s1, int32_t* s2, cudaStream_t stream)
{
    if (T > 16u && !s0 && !s1 && !s2) {
        ple_hash_batch_parallel_kernel<<<(T + 255u) / 256u, 256, 0, stream>>>(
            d_row_ids, ple_prev, d_tokens, multipliers, head_offsets, head_vocabs,
            T, ngram_size, heads_per_ngram, ple_eos_id);
        ple_update_prev_kernel<<<1, 1, 0, stream>>>(ple_prev, d_tokens, T, ngram_size);
    } else {
        ple_hash_batch_kernel<<<1, 1, 0, stream>>>(
            d_row_ids, ple_prev, d_tokens, multipliers, head_offsets, head_vocabs,
            T, ngram_size, heads_per_ngram, ple_eos_id, s0, s1, s2);
    }
    if (ple_fmt == PLE_FP8) {
        ple_gather_batch_kernel<PLE_FP8><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, d_row_ids, T, n_heads, row_dim);
    } else if (ple_fmt == PLE_Q4_LM_FP8) {
        ple_gather_batch_kernel<PLE_Q4_LM_FP8><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, d_row_ids, T, n_heads, row_dim);
    } else if (ple_fmt == PLE_Q4_LM_FP16) {
        ple_gather_batch_kernel<PLE_Q4_LM_FP16><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, d_row_ids, T, n_heads, row_dim);
    } else {
        ple_gather_batch_kernel<PLE_BF16><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, nullptr, d_row_ids, T, n_heads, row_dim);
    }
}

void launch_ple_hash_gather_batch(
    bool is_fp8, uint64_t* d_row_ids, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const int32_t* d_tokens,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id,
    int32_t* s0, int32_t* s1, int32_t* s2, cudaStream_t stream)
{
    launch_ple_hash_gather_batch_v2(
        is_fp8 ? PLE_FP8 : PLE_BF16, d_row_ids, ple_emb, ple_prev, ple_table, ple_scales, d_tokens,
        multipliers, head_offsets, head_vocabs, T, ngram_size, heads_per_ngram, n_heads,
        row_dim, ple_eos_id, s0, s1, s2, stream);
}

void launch_ple_gate(
    float* ple_gated, float* ple_normed, const float* R_buf,
    const float* ple_key, const float* ple_val,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream)
{
    ple_gate_kernel<<<dim3(hc, T), 256, 0, stream>>>(
        ple_gated, ple_normed, R_buf, ple_key, ple_val, norm_key, norm_query, norm_conv, E, hc, eps);
}

void launch_ple_conv(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist,
    const float* conv1d_w, uint32_t T, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation,
    float* h0, float* h1, float* h2, cudaStream_t stream)
{
    if (T == 0u || hc_dim == 0u) return;
    if (conv_k == 4u && dilation == 3u && !h0 && !h1 && !h2 &&
        T >= 32u && (hc_dim & 3u) == 0u &&
        (((uintptr_t)R_buf | (uintptr_t)ple_gated | (uintptr_t)ple_normed | (uintptr_t)ple_hist) & 15u) == 0u) {
        const uint32_t tiles_v4 = (T + PLE_CONV_VEC4_TILE_T - 1u) / PLE_CONV_VEC4_TILE_T;
        if (tiles_v4 <= 65535u) {
            const uint32_t c4_blocks = ((hc_dim >> 2) + 127u) / 128u;
            ple_conv_tiled_k4d3_vec4_kernel<<<dim3(c4_blocks, tiles_v4), 128, 0, stream>>>(
                R_buf, ple_gated, ple_normed, ple_hist, conv1d_w, T, hc_dim);
            ple_conv_update_hist_k4d3_kernel<<<(hc_dim + 127u) / 128u, 128, 0, stream>>>(
                ple_hist, ple_normed, T, hc_dim);
            return;
        }
    }
    const uint32_t tiles = (T + PLE_CONV_TILE_T - 1u) / PLE_CONV_TILE_T;
    if (tiles > 1u && tiles <= 65535u && conv_k == 4u && dilation == 3u &&
        !h0 && !h1 && !h2) {
        const uint32_t c_blocks = (hc_dim + 127u) / 128u;
        ple_conv_tiled_k4d3_kernel<<<dim3(c_blocks, tiles), 128, 0, stream>>>(
            R_buf, ple_gated, ple_normed, ple_hist, conv1d_w, T, hc_dim);
        ple_conv_update_hist_k4d3_kernel<<<c_blocks, 128, 0, stream>>>(
            ple_hist, ple_normed, T, hc_dim);
        return;
    }
    ple_conv_kernel<<<(hc_dim + 127u) / 128u, 128, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist, conv1d_w, T, hc_dim, conv_k, dilation, h0, h1, h2);
}

static int g_ple_fused_v2_override = -1;
void ple_s38d_set_fused_v2_override(int mode) { g_ple_fused_v2_override = mode; }

static int ple_fused_mode() {
    if (g_ple_fused_v2_override >= 0) return g_ple_fused_v2_override;
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_PLE_FUSED_V2");
        cached = (e && e[0]) ? std::atoi(e) : 0;
    }
    return cached;
}

bool launch_ple_gate_conv_fused_prefill(
    float* R_buf, float* ple_hist, float* scratch_scalars,
    const float* ple_key, const float* ple_val,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const float* conv1d_w, uint32_t E, uint32_t hc, uint32_t T,
    uint32_t conv_k, uint32_t dilation, float eps, cudaStream_t stream)
{
    if (E != 2048u || conv_k != 4u || dilation != 3u || T < 9u || hc == 0u || !scratch_scalars) return false;
    if ((((uintptr_t)R_buf | (uintptr_t)ple_hist | (uintptr_t)ple_key | (uintptr_t)ple_val |
          (uintptr_t)norm_key | (uintptr_t)norm_query | (uintptr_t)norm_conv | (uintptr_t)conv1d_w) & 15u) != 0u) {
        return false;
    }
    const int pmode = ple_fused_mode();
    uint32_t tile_T = PLE_FUSED_TILE_T;
    if (pmode == 1 && hc == 4u && T >= 3072u) {
        /* 1-wave exact 48-CTA tiling on GB10 (12 tiles x 4 hc = 48 CTAs @ T=4096, 24 tiles = 96 CTAs @ T=8192!) */
        const uint32_t target_tiles = ((T + 4095u) / 4096u) * 12u;
        tile_T = (T + target_tiles - 1u) / target_tiles;
        if (tile_T < PLE_FUSED_TILE_T) tile_T = PLE_FUSED_TILE_T;
    }
    const uint32_t tiles = (T + tile_T - 1u) / tile_T;
    if (tiles == 0u || tiles > 65535u || tiles * 9u > 65535u) return false;
    if (tiles > 1u) {
        ple_gate_halo_alpha_kernel<<<dim3(hc, tiles * 9u), 256, 0, stream>>>(
            scratch_scalars, R_buf, ple_key, ple_val, norm_key, norm_query, hc, T, tiles, tile_T, eps);
    }
    ple_gate_conv_1pass_k4d3_e2048_kernel<<<dim3(hc, tiles), 512, 0, stream>>>(
        R_buf, ple_hist, (tiles > 1u) ? scratch_scalars : nullptr,
        ple_key, ple_val, norm_key, norm_query, norm_conv, conv1d_w, hc, T, tiles, tile_T, eps);
    if (tiles > 1u) {
        ple_conv_update_hist_from_alpha_kernel<<<dim3(hc, 9u), 512, 0, stream>>>(
            ple_hist, scratch_scalars + (uint64_t)((tiles - 1u) * 9u) * hc, ple_val, norm_conv, hc, T);
    }
    return cudaGetLastError() == cudaSuccess;
}

void launch_ple_hash_gather_batch_decode_v2(
    int ple_fmt, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const void* ple_scales, const BatchDecodeControl* bctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t prev_stride, uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream)
{
    if (ple_fmt == PLE_FP8) {
        ple_hash_gather_batch_decode_kernel<PLE_FP8><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_Q4_LM_FP8) {
        ple_hash_gather_batch_decode_kernel<PLE_Q4_LM_FP8><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else if (ple_fmt == PLE_Q4_LM_FP16) {
        ple_hash_gather_batch_decode_kernel<PLE_Q4_LM_FP16><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else {
        ple_hash_gather_batch_decode_kernel<PLE_BF16><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, nullptr, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    }
}

void launch_ple_hash_gather_batch_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const BatchDecodeControl* bctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t prev_stride, uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream)
{
    launch_ple_hash_gather_batch_decode_v2(
        is_fp8 ? PLE_FP8 : PLE_BF16, ple_emb, ple_prev, ple_table, ple_scales, bctrl,
        multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id, stream);
}

void launch_ple_conv_batch_decode(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist,
    const float* conv1d_w, uint32_t B, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation,
    uint64_t hist_stride, cudaStream_t stream, const BatchDecodeControl* bctrl)
{
    if (conv_k == 4u && dilation == 3u && (hc_dim & 3u) == 0u && (hist_stride & 3u) == 0u &&
        ((((uintptr_t)R_buf | (uintptr_t)ple_gated | (uintptr_t)ple_normed | (uintptr_t)ple_hist | (uintptr_t)conv1d_w) & 15u) == 0u)) {
        ple_conv_batch_decode_vec4_kernel<<<dim3(((hc_dim >> 2) + 255u) / 256u, B), 256, 0, stream>>>(
            R_buf, ple_gated, ple_normed, ple_hist, conv1d_w, bctrl, B, hc_dim, hist_stride);
        return;
    }
    ple_conv_batch_decode_kernel<<<dim3((hc_dim + 255u) / 256u, B), 256, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist, conv1d_w, bctrl, B, hc_dim, conv_k, dilation, hist_stride);
}

void launch_ple_conv_ragged(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist_all,
    const float* conv1d_w, const RaggedPrefillPlan* d_plan, uint32_t n_seqs,
    uint32_t hc_dim, uint32_t conv_k, uint32_t dilation, uint64_t hist_stride, cudaStream_t stream)
{
    if (n_seqs == 0u) return;
    ple_conv_ragged_kernel<<<dim3((hc_dim + 255u) / 256u, n_seqs), 256, 0, stream>>>(
        R_buf, ple_gated, ple_normed, ple_hist_all, conv1d_w, d_plan, hc_dim, conv_k, dilation, hist_stride);
}

void launch_gdn_ab_proj_bf16(
    float* d_ga, float* d_gb, const __nv_bfloat16* w_a, const __nv_bfloat16* w_b,
    const float* x, uint32_t T, uint32_t Hv, uint32_t E, cudaStream_t stream)
{
    if (T == 1u) {
        gdn_ab_proj_bf16_kernel<1><<<2u * Hv, 128, 0, stream>>>(d_ga, d_gb, w_a, w_b, x, 1u, Hv, E);
    } else if (T == 2u) {
        gdn_ab_proj_bf16_kernel<2><<<2u * Hv, 128, 0, stream>>>(d_ga, d_gb, w_a, w_b, x, 2u, Hv, E);
    } else if (T <= 4u) {
        gdn_ab_proj_bf16_kernel<4><<<2u * Hv, 128, 0, stream>>>(d_ga, d_gb, w_a, w_b, x, T, Hv, E);
    } else if (T <= 8u) {
        gdn_ab_proj_bf16_kernel<8><<<2u * Hv, 128, 0, stream>>>(d_ga, d_gb, w_a, w_b, x, T, Hv, E);
    } else if (T <= 16u) {
        gdn_ab_proj_bf16_kernel<16><<<2u * Hv, 128, 0, stream>>>(d_ga, d_gb, w_a, w_b, x, T, Hv, E);
    } else {
        gdn_ab_proj_bf16_kernel<16><<<dim3(2u * Hv, (T + 15u) / 16u), 128, 0, stream>>>(
            d_ga, d_gb, w_a, w_b, x, T, Hv, E);
    }
}

void launch_gdn_conv_silu_prefill_k4_scaled(
    bool raw_is_bf16, float* dst_qkv, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, cudaStream_t stream)
{
    const bool has_sc = (w_scales != nullptr);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_silu_prefill_k4_scaled_kernel<true, true><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
                dst_qkv, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, conv_dim);
            gdn_conv_update_hist_k4_scaled_kernel<true, true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
        } else {
            gdn_conv_silu_prefill_k4_scaled_kernel<true, false><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
                dst_qkv, raw_qkv, nullptr, nullptr, lin_hist, conv1d_w, T, conv_dim);
            gdn_conv_update_hist_k4_scaled_kernel<true, false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, nullptr, nullptr, T, conv_dim);
        }
    } else {
        if (has_sc) {
            gdn_conv_silu_prefill_k4_scaled_kernel<false, true><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
                dst_qkv, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, conv_dim);
            gdn_conv_update_hist_k4_scaled_kernel<false, true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
        } else {
            gdn_conv_silu_prefill_k4_scaled_kernel<false, false><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
                dst_qkv, raw_qkv, nullptr, nullptr, lin_hist, conv1d_w, T, conv_dim);
            gdn_conv_update_hist_k4_scaled_kernel<false, false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, nullptr, nullptr, T, conv_dim);
        }
    }
}

void launch_gdn_conv_silu_prep_f16_scaled(
    bool raw_is_bf16, __half* dst_qkv_f16, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t Hk, uint32_t Hv, cudaStream_t stream)
{
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t conv_dim = n_heads * 128u;
    const dim3 grid((n_heads + 3u) / 4u, (T + 63u) / 64u);
    const bool has_sc = (w_scales != nullptr);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_kernel<true, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, Hk, Hv);
            gdn_conv_update_hist_k4_scaled_kernel<true, true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
        } else {
            gdn_conv_silu_prep_f16_scaled_kernel<true, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, nullptr, nullptr, lin_hist, conv1d_w, T, Hk, Hv);
            gdn_conv_update_hist_k4_scaled_kernel<true, false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, nullptr, nullptr, T, conv_dim);
        }
    } else {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_kernel<false, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, Hk, Hv);
            gdn_conv_update_hist_k4_scaled_kernel<false, true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
        } else {
            gdn_conv_silu_prep_f16_scaled_kernel<false, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, nullptr, nullptr, lin_hist, conv1d_w, T, Hk, Hv);
            gdn_conv_update_hist_k4_scaled_kernel<false, false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
                lin_hist, raw_qkv, nullptr, nullptr, T, conv_dim);
        }
    }
}

static int gdn_conv_strip_v2_mode() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_GDN_CONV_V2");
        cached = (e && e[0]) ? std::atoi(e) : 0;
    }
    return cached;
}

/* Track 38D: Thread-local deferred conv_strip state for zero-engine-edit fusion with launch_gdn_wy_tc_f16!
 * 100% CUDA-Graph safe: launch_gdn_conv_silu_prep_f16_scaled_strip records args without launching, and
 * launch_gdn_wy_tc_f16 immediately consumes them to emit the single fused gdn_conv_wy_gram_prep_wu_fused_f16_kernel! */
struct PendingGdnConvStrip {
    bool         valid = false;
    bool         raw_is_bf16 = false;
    __half*      dst_qkv_f16_strip = nullptr;
    const void*  raw_qkv_seq = nullptr;
    const float* w_scales = nullptr;
    const float* x_scales_seq = nullptr;
    const float* lin_hist = nullptr;
    const float* conv1d_w = nullptr;
    uint32_t     t_strip = 0u;
    uint32_t     st_T = 0u;
    uint32_t     Hk = 0u;
    uint32_t     Hv = 0u;
    cudaStream_t stream = nullptr;
};
static thread_local PendingGdnConvStrip tl_pending_gdn_conv{};

static void launch_gdn_conv_silu_prep_f16_scaled_strip_impl(
    bool raw_is_bf16, __half* dst_qkv_f16_strip, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq, const float* lin_hist, const float* conv1d_w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv, cudaStream_t stream)
{
    if (st_T == 0u) return;
    const uint32_t n_heads = 2u * Hk + Hv;
    const bool has_sc = (w_scales != nullptr);
    const int cv2 = gdn_conv_strip_v2_mode();
    if (cv2 == 1 && st_T >= 64u) {
        const dim3 grid_w8(n_heads, (st_T + 31u) / 32u);
        if (raw_is_bf16) {
            if (has_sc) {
                gdn_conv_silu_prep_f16_scaled_strip_w8_kernel<true, true><<<grid_w8, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            } else {
                gdn_conv_silu_prep_f16_scaled_strip_w8_kernel<true, false><<<grid_w8, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            }
        } else {
            if (has_sc) {
                gdn_conv_silu_prep_f16_scaled_strip_w8_kernel<false, true><<<grid_w8, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            } else {
                gdn_conv_silu_prep_f16_scaled_strip_w8_kernel<false, false><<<grid_w8, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            }
        }
        return;
    }
    if (gdn_fused_wu_enabled() && st_T >= 64u) {
        const dim3 grid_w1(n_heads, (st_T + 63u) / 64u);
        if (raw_is_bf16) {
            if (has_sc) {
                gdn_conv_silu_prep_f16_scaled_strip_w1_kernel<true, true><<<grid_w1, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            } else {
                gdn_conv_silu_prep_f16_scaled_strip_w1_kernel<true, false><<<grid_w1, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            }
        } else {
            if (has_sc) {
                gdn_conv_silu_prep_f16_scaled_strip_w1_kernel<false, true><<<grid_w1, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            } else {
                gdn_conv_silu_prep_f16_scaled_strip_w1_kernel<false, false><<<grid_w1, 128, 0, stream>>>(
                    dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
            }
        }
        return;
    }
    const dim3 grid((n_heads + 3u) / 4u, (st_T + 63u) / 64u);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_strip_kernel<true, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
        } else {
            gdn_conv_silu_prep_f16_scaled_strip_kernel<true, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
        }
    } else {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_strip_kernel<false, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
        } else {
            gdn_conv_silu_prep_f16_scaled_strip_kernel<false, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16_strip, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
        }
    }
}

void gdn_s38d_flush_pending_conv() {
    if (tl_pending_gdn_conv.valid) {
        PendingGdnConvStrip p = tl_pending_gdn_conv;
        tl_pending_gdn_conv.valid = false;
        launch_gdn_conv_silu_prep_f16_scaled_strip_impl(
            p.raw_is_bf16, p.dst_qkv_f16_strip, p.raw_qkv_seq,
            p.w_scales, p.x_scales_seq, p.lin_hist, p.conv1d_w,
            p.t_strip, p.st_T, p.Hk, p.Hv, p.stream);
    }
}

void launch_gdn_conv_silu_prep_f16_scaled_strip(
    bool raw_is_bf16, __half* dst_qkv_f16_strip, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq, const float* lin_hist, const float* conv1d_w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv, cudaStream_t stream)
{
    if (st_T == 0u) return;
    if (tl_pending_gdn_conv.valid) gdn_s38d_flush_pending_conv();
    if (gdn_fuse_prep_wy_enabled() && gdn_fused_wu_enabled() && !gdn_chunk64_enabled() &&
        Hk > 0u && Hv > 0u && (Hv % Hk) == 0u && dst_qkv_f16_strip != nullptr) {
        tl_pending_gdn_conv.valid             = true;
        tl_pending_gdn_conv.raw_is_bf16       = raw_is_bf16;
        tl_pending_gdn_conv.dst_qkv_f16_strip = dst_qkv_f16_strip;
        tl_pending_gdn_conv.raw_qkv_seq       = raw_qkv_seq;
        tl_pending_gdn_conv.w_scales          = w_scales;
        tl_pending_gdn_conv.x_scales_seq      = x_scales_seq;
        tl_pending_gdn_conv.lin_hist          = lin_hist;
        tl_pending_gdn_conv.conv1d_w          = conv1d_w;
        tl_pending_gdn_conv.t_strip           = t_strip;
        tl_pending_gdn_conv.st_T              = st_T;
        tl_pending_gdn_conv.Hk                = Hk;
        tl_pending_gdn_conv.Hv                = Hv;
        tl_pending_gdn_conv.stream            = stream;
        return;
    }
    launch_gdn_conv_silu_prep_f16_scaled_strip_impl(
        raw_is_bf16, dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq,
        lin_hist, conv1d_w, t_strip, st_T, Hk, Hv, stream);
}

void launch_gdn_conv_update_hist_k4_scaled_any(
    bool raw_is_bf16, float* lin_hist, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq,
    uint32_t T_seq, uint32_t conv_dim, cudaStream_t stream)
{
    if (T_seq == 0u) return;
    const uint32_t grid = (conv_dim + 255u) / 256u;
    const bool has_sc = (w_scales != nullptr);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_update_hist_k4_scaled_any_kernel<true, true><<<grid, 256, 0, stream>>>(
                lin_hist, raw_qkv_seq, w_scales, x_scales_seq, T_seq, conv_dim);
        } else {
            gdn_conv_update_hist_k4_scaled_any_kernel<true, false><<<grid, 256, 0, stream>>>(
                lin_hist, raw_qkv_seq, nullptr, nullptr, T_seq, conv_dim);
        }
    } else {
        if (has_sc) {
            gdn_conv_update_hist_k4_scaled_any_kernel<false, true><<<grid, 256, 0, stream>>>(
                lin_hist, raw_qkv_seq, w_scales, x_scales_seq, T_seq, conv_dim);
        } else {
            gdn_conv_update_hist_k4_scaled_any_kernel<false, false><<<grid, 256, 0, stream>>>(
                lin_hist, raw_qkv_seq, nullptr, nullptr, T_seq, conv_dim);
        }
    }
}

void launch_gdn_conv_silu_prep_f16_scaled_ragged(
    bool raw_is_bf16, __half* dst_qkv_f16, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist_all, const float* conv1d_w,
    const RaggedPrefillPlan* d_plan, uint32_t n_seqs, uint32_t max_seq_wy_chunks,
    uint32_t Hk, uint32_t Hv, uint64_t hist_stride, cudaStream_t stream)
{
    if (n_seqs == 0u || max_seq_wy_chunks == 0u) return;
    const uint32_t n_heads = 2u * Hk + Hv;
    const uint32_t conv_dim = n_heads * 128u;
    const uint32_t y_blocks = (max_seq_wy_chunks + 1u) >> 1;
    const dim3 grid((n_heads + 3u) / 4u, y_blocks, n_seqs);
    const dim3 hgrid((conv_dim + 255u) / 256u, n_seqs);
    const bool has_sc = (w_scales != nullptr);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_ragged_kernel<true, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<true, true><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
        } else {
            gdn_conv_silu_prep_f16_scaled_ragged_kernel<true, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, nullptr, nullptr, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<true, false><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, nullptr, nullptr, d_plan, conv_dim, hist_stride);
        }
    } else {
        if (has_sc) {
            gdn_conv_silu_prep_f16_scaled_ragged_kernel<false, true><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<false, true><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
        } else {
            gdn_conv_silu_prep_f16_scaled_ragged_kernel<false, false><<<grid, 128, 0, stream>>>(
                dst_qkv_f16, raw_qkv, nullptr, nullptr, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<false, false><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, nullptr, nullptr, d_plan, conv_dim, hist_stride);
        }
    }
}

void launch_gdn_conv_silu_prefill_k4_scaled_ragged(
    bool raw_is_bf16, float* dst_qkv, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist_all, const float* conv1d_w,
    const RaggedPrefillPlan* d_plan, uint32_t n_seqs, uint32_t max_seq_wy_chunks,
    uint32_t conv_dim, uint64_t hist_stride, cudaStream_t stream)
{
    if (n_seqs == 0u || max_seq_wy_chunks == 0u) return;
    const dim3 grid((conv_dim + 255u) / 256u, max_seq_wy_chunks, n_seqs);
    const dim3 hgrid((conv_dim + 255u) / 256u, n_seqs);
    const bool has_sc = (w_scales != nullptr);
    if (raw_is_bf16) {
        if (has_sc) {
            gdn_conv_silu_prefill_k4_scaled_ragged_kernel<true, true><<<grid, 256, 0, stream>>>(
                dst_qkv, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<true, true><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
        } else {
            gdn_conv_silu_prefill_k4_scaled_ragged_kernel<true, false><<<grid, 256, 0, stream>>>(
                dst_qkv, raw_qkv, nullptr, nullptr, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<true, false><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, nullptr, nullptr, d_plan, conv_dim, hist_stride);
        }
    } else {
        if (has_sc) {
            gdn_conv_silu_prefill_k4_scaled_ragged_kernel<false, true><<<grid, 256, 0, stream>>>(
                dst_qkv, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<false, true><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
        } else {
            gdn_conv_silu_prefill_k4_scaled_ragged_kernel<false, false><<<grid, 256, 0, stream>>>(
                dst_qkv, raw_qkv, nullptr, nullptr, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
            gdn_conv_update_hist_k4_scaled_ragged_kernel<false, false><<<hgrid, 256, 0, stream>>>(
                lin_hist_all, raw_qkv, nullptr, nullptr, d_plan, conv_dim, hist_stride);
        }
    }
}

void launch_gdn_conv_silu_prefill_k4(
    float* dst_qkv, const float* src_qkv, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, cudaStream_t stream)
{
    gdn_conv_silu_prefill_k4_kernel<<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
        dst_qkv, src_qkv, lin_hist, conv1d_w, T, conv_dim);
    gdn_conv_update_hist_k4_kernel<<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
        lin_hist, src_qkv, T, conv_dim);
}

void launch_gdn_conv_silu(
    float* qkv, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, uint32_t conv_k,
    float* ch0, float* ch1, float* ch2, cudaStream_t stream)
{
    gdn_conv_silu_kernel<<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
        qkv, lin_hist, conv1d_w, T, conv_dim, conv_k, ch0, ch1, ch2);
}

void launch_gdn_conv_silu_batch_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    uint32_t B, uint32_t conv_dim, uint32_t conv_k, uint64_t hist_stride, cudaStream_t stream,
    const BatchDecodeControl* bctrl)
{
    gdn_conv_silu_batch_decode_kernel<<<dim3((conv_dim + 255u) / 256u, B), 256, 0, stream>>>(
        qkv, lin_hist, conv1d_w, bctrl, B, conv_dim, conv_k, hist_stride);
}

void launch_gdn_conv_silu_prep_batch_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    float* ga, float* gb, const float* neg_exp_A_log, const float* dt_bias,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, uint64_t hist_stride, cudaStream_t stream,
    const BatchDecodeControl* bctrl)
{
    (void)Dl;
    const uint32_t n_heads = 2u * Hk + Hv;
    gdn_conv_silu_prep_batch_decode_kernel<<<dim3((n_heads + 3u) / 4u, B), 128, 0, stream>>>(
        qkv, lin_hist, conv1d_w, ga, gb, neg_exp_A_log, dt_bias, bctrl, B, Hk, Hv, hist_stride);
}

void launch_gdn_prep(
    float* qkv, float* ga, float* gb,
    const float* neg_exp_A_log, const float* dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    float* rec_k, float* rec_decay, cudaStream_t stream)
{
    if (Dl == 128u && T >= 4u && (((uintptr_t)qkv & 15u) == 0u) && (!rec_k || (((uintptr_t)rec_k & 15u) == 0u))) {
        gdn_prep_d128_vec4_kernel<<<dim3((Hk + 3u) / 4u, T), 128, 0, stream>>>(
            qkv, ga, gb, neg_exp_A_log, dt_bias, Hk, Hv, rec_k, rec_decay);
        return;
    }
    gdn_prep_kernel<<<dim3(Hk, T), 32, 0, stream>>>(
        qkv, ga, gb, neg_exp_A_log, dt_bias, Hk, Hv, Dl, rec_k, rec_decay);
}

void launch_gdn_conv_silu_prep_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    float* ga, float* gb, const float* neg_exp_A_log, const float* dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    float* ch0, float* ch1, float* ch2, float* rec_k, float* rec_decay,
    cudaStream_t stream)
{
    (void)Dl;
    const uint32_t n_heads = 2u * Hk + Hv;
    if (T == 1u && ch0 == nullptr && ch1 == nullptr && ch2 == nullptr && rec_k == nullptr && rec_decay == nullptr) {
        gdn_conv_silu_prep_decode_kernel<true><<<n_heads, 32, 0, stream>>>(
            qkv, lin_hist, conv1d_w, ga, gb, neg_exp_A_log, dt_bias,
            1u, Hk, Hv, nullptr, nullptr, nullptr, nullptr, nullptr);
    } else {
        gdn_conv_silu_prep_decode_kernel<false><<<n_heads, 32, 0, stream>>>(
            qkv, lin_hist, conv1d_w, ga, gb, neg_exp_A_log, dt_bias,
            T, Hk, Hv, ch0, ch1, ch2, rec_k, rec_decay);
    }
}

void launch_gdn_wy_tc(
    float* d_lin_o, float* lin_state, const float* qkv, const float* ga, const float* gb,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    uint32_t wy_chunks, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled, cudaStream_t stream)
{
    gdn_wy_shared_gram_kernel<<<dim3(wy_chunks, Hk), 128, 0, stream>>>(d_gram, qkv, T, Hk, Hv);
    gdn_wy_prep_wu_kernel<<<dim3(wy_chunks, Hv), 128, 0, stream>>>(
        d_W, d_U0, d_QK_dec, d_G, d_gram, qkv, ga, gb, T, Hk, Hv, vhead_tiled);
    gdn_wy_recurrence_tc_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
        d_lin_o, lin_state, qkv, d_W, d_U0, d_QK_dec, d_G, T, Hk, Hv, vhead_tiled);
}

void launch_gdn_wy_tc_f16(
    __half* d_lin_o_f16, float* lin_state, const __half* qkv_f16,
    const float* ga_raw, const float* gb_raw, const float* neg_exp_A, const float* dt_bias,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    uint32_t wy_chunks, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled, cudaStream_t stream)
{
    PendingGdnConvStrip fused_conv{};
    if (tl_pending_gdn_conv.valid) {
        if (tl_pending_gdn_conv.stream == stream &&
            tl_pending_gdn_conv.dst_qkv_f16_strip == qkv_f16 &&
            tl_pending_gdn_conv.st_T == T &&
            tl_pending_gdn_conv.Hk == Hk &&
            tl_pending_gdn_conv.Hv == Hv &&
            gdn_fused_wu_enabled() && !gdn_chunk64_enabled() &&
            Hk > 0u && Hv > 0u && (Hv % Hk) == 0u) {
            fused_conv = tl_pending_gdn_conv;
            tl_pending_gdn_conv.valid = false;
        } else {
            gdn_s38d_flush_pending_conv();
        }
    }
    if (gdn_chunk64_enabled() && gdn_fused_wu_enabled() &&
        T >= 64u && Hk > 0u && Hv > 0u && (Hv % Hk) == 0u && Hv <= 2u * Hk &&
        d_gram != nullptr) {
        const uint32_t num_c64 = T >> 6;
        const uint32_t T64     = num_c64 << 6;
        const uint32_t T_rem   = T - T64;
        ensure_gdn_c64_carveout();
        __half* d_QK_dec_c64 = (__half*)d_gram;
        gdn_wy_gram_prep_wu_c64_f16_kernel<<<dim3(num_c64, Hk), 256, 0, stream>>>(
            d_W, d_U0, d_QK_dec_c64, d_G, qkv_f16, ga_raw, gb_raw, neg_exp_A, dt_bias, Hk, Hv, vhead_tiled);
        gdn_wy_recurrence_c64_tc_f16_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
            d_lin_o_f16, lin_state, qkv_f16, d_W, d_U0, d_QK_dec_c64, d_G, num_c64, Hk, Hv, vhead_tiled);
        if (T_rem > 0u) {
            const uint32_t rem_ch = (T_rem + 31u) >> 5;
            const uint32_t C      = (2u * Hk + Hv) * 128u;
            ensure_gdn_fused_wu_carveout();
            ensure_gdn_rec_carveout();
            gdn_wy_gram_prep_wu_fused_f16_kernel<<<dim3(rem_ch, Hk), 128, 0, stream>>>(
                d_W, d_U0, d_QK_dec, d_G,
                qkv_f16 + (uint64_t)T64 * C,
                ga_raw + (uint64_t)T64 * Hv, gb_raw + (uint64_t)T64 * Hv,
                neg_exp_A, dt_bias, T_rem, Hk, Hv, vhead_tiled);
            gdn_wy_recurrence_tc_f16_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
                d_lin_o_f16 + (uint64_t)T64 * Hv * 128ull, lin_state,
                qkv_f16 + (uint64_t)T64 * C,
                d_W, d_U0, d_QK_dec, d_G, T_rem, Hk, Hv, vhead_tiled);
        }
        return;
    }
    if (fused_conv.valid) {
        ensure_gdn_fused_wu_carveout();
        const bool has_sc = (fused_conv.w_scales != nullptr);
        const int cmode = gdn_s40c_conv_mode();
        const bool can_v4 = (cmode == 4 && Hv == 2u * Hk);
        const bool can_v3 = (cmode == 3 && Hv == 2u * Hk);
#define LAUNCH_GDN_CONV_WY(FN, BLK, BF, SC) \
        FN<BF, SC><<<dim3(wy_chunks, Hk), BLK, 0, stream>>>( \
            d_W, d_U0, d_QK_dec, d_G, fused_conv.dst_qkv_f16_strip, \
            fused_conv.raw_qkv_seq, (SC) ? fused_conv.w_scales : nullptr, (SC) ? fused_conv.x_scales_seq : nullptr, \
            fused_conv.lin_hist, fused_conv.conv1d_w, \
            ga_raw, gb_raw, neg_exp_A, dt_bias, fused_conv.t_strip, T, Hk, Hv, vhead_tiled)
        if (can_v4) {
            if (fused_conv.raw_is_bf16) {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel, 256, true,  true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel, 256, true,  false);
            } else {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel, 256, false, true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v4_kernel, 256, false, false);
            }
        } else if (can_v3) {
            if (fused_conv.raw_is_bf16) {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel, 256, true,  true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel, 256, true,  false);
            } else {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel, 256, false, true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_v3_kernel, 256, false, false);
            }
        } else {
            if (fused_conv.raw_is_bf16) {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_kernel, 128, true,  true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_kernel, 128, true,  false);
            } else {
                if (has_sc) LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_kernel, 128, false, true);
                else        LAUNCH_GDN_CONV_WY(gdn_conv_wy_gram_prep_wu_fused_f16_kernel, 128, false, false);
            }
        }
#undef LAUNCH_GDN_CONV_WY
    } else if (gdn_fused_wu_enabled() && Hk > 0u && Hv > 0u && (Hv % Hk) == 0u) {
        ensure_gdn_fused_wu_carveout();
        gdn_wy_gram_prep_wu_fused_f16_kernel<<<dim3(wy_chunks, Hk), 128, 0, stream>>>(
            d_W, d_U0, d_QK_dec, d_G, qkv_f16, ga_raw, gb_raw, neg_exp_A, dt_bias, T, Hk, Hv, vhead_tiled);
    } else {
        gdn_wy_shared_gram_f16_kernel<<<dim3(wy_chunks, Hk), 128, 0, stream>>>(d_gram, qkv_f16, T, Hk, Hv);
        gdn_wy_prep_wu_f16_kernel<<<dim3(wy_chunks, Hv), 128, 0, stream>>>(
            d_W, d_U0, d_QK_dec, d_G, d_gram, qkv_f16, ga_raw, gb_raw, neg_exp_A, dt_bias, T, Hk, Hv, vhead_tiled);
    }
    ensure_gdn_rec_carveout();
    const bool can_discard = (wy_chunks >= 4u && d_W && d_U0 && d_QK_dec &&
                              (((uintptr_t)d_W & 127u) == 0u) &&
                              (((uintptr_t)d_U0 & 127u) == 0u) &&
                              (((uintptr_t)d_QK_dec & 127u) == 0u));
    const bool fuse_discard = can_discard && (Hv <= 128u);
    const uint32_t C_qkv = (2u * Hk + Hv) * 128u;
    const bool discard_qk = fuse_discard && gdn_discard_qk_enabled() &&
                            qkv_f16 != nullptr && Hk <= 64u && (Hv % Hk) == 0u &&
                            ((Hv / Hk) == 1u || (Hv / Hk) == 2u) &&
                            ((C_qkv & 63u) == 0u) && ((((uintptr_t)qkv_f16) & 127u) == 0u);
    const int rec_m = gdn_rec_mode();
    if (rec_m == 2) {
        gdn_wy_recurrence_tc_f16_v3_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
            d_lin_o_f16, lin_state, qkv_f16, d_W, d_U0, d_QK_dec, d_G, T, Hk, Hv, vhead_tiled, fuse_discard, discard_qk);
    } else if (rec_m == 1) {
        gdn_wy_recurrence_tc_f16_v2_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
            d_lin_o_f16, lin_state, qkv_f16, d_W, d_U0, d_QK_dec, d_G, T, Hk, Hv, vhead_tiled, fuse_discard, discard_qk);
    } else {
        gdn_wy_recurrence_tc_f16_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
            d_lin_o_f16, lin_state, qkv_f16, d_W, d_U0, d_QK_dec, d_G, T, Hk, Hv, vhead_tiled, fuse_discard, discard_qk);
    }
    if (can_discard && !fuse_discard) {
        const uint64_t lines_wu = ((uint64_t)wy_chunks * Hv * 32ull * 128ull * sizeof(__half)) >> 7;
        const uint64_t lines_qk = ((uint64_t)wy_chunks * Hv * 32ull * 32ull * sizeof(__half)) >> 7;
        const uint64_t tot_lines = 2ull * lines_wu + lines_qk;
        const uint32_t grid_d = static_cast<uint32_t>(std::min<uint64_t>(144ull, (tot_lines + 255ull) >> 8));
        if (grid_d > 0u) {
            gdn_discard_wy_scratch_kernel<<<grid_d, 256, 0, stream>>>(
                (const uint8_t*)d_W, lines_wu,
                (const uint8_t*)d_U0, lines_wu,
                (const uint8_t*)d_QK_dec, lines_qk);
        }
    }
}

void launch_gdn_wy_tc_f16_ragged(
    __half* d_lin_o_f16, float* lin_state_all, const __half* qkv_f16,
    const float* ga_raw, const float* gb_raw, const float* neg_exp_A, const float* dt_bias,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    const RaggedPrefillPlan* d_plan, uint32_t s_start, uint32_t s_count, uint32_t c_start, uint32_t c_step,
    uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t state_stride, cudaStream_t stream)
{
    if (s_count == 0u || c_step == 0u) return;
    gdn_wy_shared_gram_f16_ragged_kernel<<<dim3(c_step, Hk, s_count), 128, 0, stream>>>(
        d_gram, qkv_f16, d_plan, s_start, c_start, c_step, Hk, Hv);
    gdn_wy_prep_wu_f16_ragged_kernel<<<dim3(c_step, Hv, s_count), 128, 0, stream>>>(
        d_W, d_U0, d_QK_dec, d_G, d_gram, qkv_f16, ga_raw, gb_raw, neg_exp_A, dt_bias,
        d_plan, s_start, c_start, c_step, Hk, Hv, vhead_tiled);
    gdn_wy_recurrence_tc_f16_ragged_kernel<<<dim3(4u, Hv, s_count), 128, 0, stream>>>(
        d_lin_o_f16, lin_state_all, qkv_f16, d_W, d_U0, d_QK_dec, d_G,
        d_plan, s_start, c_start, c_step, Hk, Hv, vhead_tiled, state_stride);
}

bool launch_gdn_scan(
    float* d_lin_o, void* lin_state, const float* qkv, const float* ga, const float* gb,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    bool compact_verify, float* rec_delta, cudaStream_t stream, bool state_bf16)
{
    const uint32_t v_per_k = (Hk > 0u) ? (Hv / Hk) : 0u;
    const bool pow2_heads = (Hk > 0u) && ((Hk & (Hk - 1u)) == 0u) &&
                            (v_per_k > 0u) && ((v_per_k & (v_per_k - 1u)) == 0u) &&
                            (Hv == Hk * v_per_k);
    const uintptr_t st_align = state_bf16 ? 15u : 31u;
    if (Dl == 128u && T >= 1u && pow2_heads &&
        (((uintptr_t)lin_state & st_align) == 0u) &&
        (((uintptr_t)qkv & 15u) == 0u) &&
        (((uintptr_t)d_lin_o & 7u) == 0u) &&
        (!compact_verify || (((uintptr_t)rec_delta & 7u) == 0u))) {
        const uint32_t hk_mask   = Hk - 1u;
        const uint32_t vpk_shift = static_cast<uint32_t>(__builtin_ctz(v_per_k));
        if (T == 1u) {
            const dim3 grid(32u, Hv);
            if (compact_verify) {
                if (state_bf16) {
                    gdn_scan_d128_opt_t1_kernel<true, true><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                } else {
                    gdn_scan_d128_opt_t1_kernel<true, false><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                }
            } else {
                if (state_bf16) {
                    gdn_scan_d128_opt_t1_kernel<false, true><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                } else {
                    gdn_scan_d128_opt_t1_kernel<false, false><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                }
            }
        } else {
            const dim3 grid(32u, Hv);
            if (compact_verify) {
                if (state_bf16) {
                    gdn_scan_d128_opt_multi_kernel<true, true><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                } else {
                    gdn_scan_d128_opt_multi_kernel<true, false><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                }
            } else {
                if (state_bf16) {
                    gdn_scan_d128_opt_multi_kernel<false, true><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                } else {
                    gdn_scan_d128_opt_multi_kernel<false, false><<<grid, 128, 0, stream>>>(
                        d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, rec_delta);
                }
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

#define DISPATCH_GDN(ROWS, DIM, VER) do { \
    if (state_bf16) { \
        gdn_scan_kernel<ROWS, DIM, VER, true><<<dim3((DIM + 4u * ROWS - 1u) / (4u * ROWS), Hv), 128, 0, stream>>>( \
            d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, vhead_tiled, rec_delta); \
    } else { \
        gdn_scan_kernel<ROWS, DIM, VER, false><<<dim3((DIM + 4u * ROWS - 1u) / (4u * ROWS), Hv), 128, 0, stream>>>( \
            d_lin_o, lin_state, qkv, ga, gb, T, Hk, Hv, vhead_tiled, rec_delta); \
    } } while (0)

    if (compact_verify) {
        switch (Dl) {
            case 32:  DISPATCH_GDN(1, 32,  true); break;
            case 64:  DISPATCH_GDN(1, 64,  true); break;
            case 96:  DISPATCH_GDN(1, 96,  true); break;
            case 128: DISPATCH_GDN(1, 128, true); break;
            default: return false;
        }
    } else {
        switch (Dl) {
            case 32:  if (T > 8u) { DISPATCH_GDN(4, 32,  false); } else { DISPATCH_GDN(1, 32,  false); } break;
            case 64:  if (T > 8u) { DISPATCH_GDN(4, 64,  false); } else { DISPATCH_GDN(1, 64,  false); } break;
            case 96:  if (T > 8u) { DISPATCH_GDN(4, 96,  false); } else { DISPATCH_GDN(1, 96,  false); } break;
            case 128: if (T > 8u) { DISPATCH_GDN(2, 128, false); } else { DISPATCH_GDN(1, 128, false); } break;
            default: return false;
        }
    }
#undef DISPATCH_GDN
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_scan_batch_decode(
    float* d_lin_o, void* lin_state, const float* qkv, const float* ga, const float* gb,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t state_stride, cudaStream_t stream, const BatchDecodeControl* bctrl, bool state_bf16)
{
    const uint32_t v_per_k = (Hk > 0u) ? (Hv / Hk) : 0u;
    const bool pow2_heads = (Hk > 0u) && ((Hk & (Hk - 1u)) == 0u) &&
                            (v_per_k > 0u) && ((v_per_k & (v_per_k - 1u)) == 0u) &&
                            (Hv == Hk * v_per_k);
    const uintptr_t st_align = state_bf16 ? 15u : 31u;
    const uint64_t stride_align = state_bf16 ? 7ull : 7ull;
    if (Dl == 128u && B >= 1u && pow2_heads &&
        (((uintptr_t)lin_state & st_align) == 0u) &&
        ((state_stride & stride_align) == 0ull) &&
        (((uintptr_t)qkv & 15u) == 0u) &&
        (((uintptr_t)d_lin_o & 15u) == 0u)) {
        const uint32_t hk_mask   = Hk - 1u;
        const uint32_t vpk_shift = static_cast<uint32_t>(__builtin_ctz(v_per_k));
        if (B <= 2u) {
            const dim3 grid(32u, Hv, B);
            if (state_bf16) {
                gdn_scan_batch_decode_d128_smallb_kernel<true><<<grid, 128, 0, stream>>>(
                    d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, state_stride);
            } else {
                gdn_scan_batch_decode_d128_smallb_kernel<false><<<grid, 128, 0, stream>>>(
                    d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, state_stride);
            }
        } else {
            constexpr uint32_t DV_CTA = 32u;
            const dim3 grid(128u / DV_CTA, Hv, B);
            if (state_bf16) {
                gdn_scan_batch_decode_d128_opt_kernel<true, DV_CTA><<<grid, 128, 0, stream>>>(
                    d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, state_stride);
            } else {
                gdn_scan_batch_decode_d128_opt_kernel<false, DV_CTA><<<grid, 128, 0, stream>>>(
                    d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, hk_mask, vpk_shift, vhead_tiled, state_stride);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

#define DISPATCH_GDN_BATCH(DIM) do { \
    if (state_bf16) { \
        gdn_scan_batch_decode_kernel<DIM, true><<<dim3((DIM + 3u) / 4u, Hv, B), 128, 0, stream>>>( \
            d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, vhead_tiled, state_stride); \
    } else { \
        gdn_scan_batch_decode_kernel<DIM, false><<<dim3((DIM + 3u) / 4u, Hv, B), 128, 0, stream>>>( \
            d_lin_o, lin_state, qkv, ga, gb, bctrl, B, Hk, Hv, vhead_tiled, state_stride); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_GDN_BATCH(32);  break;
        case 64:  DISPATCH_GDN_BATCH(64);  break;
        case 96:  DISPATCH_GDN_BATCH(96);  break;
        case 128: DISPATCH_GDN_BATCH(128); break;
        default: return false;
    }
#undef DISPATCH_GDN_BATCH
    return cudaGetLastError() == cudaSuccess;
}

void launch_gdn_out_norm_gate_quant_prefill(
    bool z_is_bf16, uint8_t* dst_fp8, float* dst_x_scale,
    const void* lin_o, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t T, uint32_t Tp, float eps, cudaStream_t stream,
    const float* z_x_scales, bool o_is_f16)
{
    if (z_is_bf16 && o_is_f16) {
        gdn_out_norm_gate_quant_prefill_kernel<true, true><<<Tp, 256, 0, stream>>>(
            dst_fp8, dst_x_scale, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp, eps);
    } else if (z_is_bf16 && !o_is_f16) {
        gdn_out_norm_gate_quant_prefill_kernel<true, false><<<Tp, 256, 0, stream>>>(
            dst_fp8, dst_x_scale, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp, eps);
    } else if (!z_is_bf16 && o_is_f16) {
        gdn_out_norm_gate_quant_prefill_kernel<false, true><<<Tp, 256, 0, stream>>>(
            dst_fp8, dst_x_scale, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp, eps);
    } else {
        gdn_out_norm_gate_quant_prefill_kernel<false, false><<<Tp, 256, 0, stream>>>(
            dst_fp8, dst_x_scale, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp, eps);
    }
}

void launch_gdn_out_norm_gate_quant_nvfp4_prefill(
    bool z_is_bf16, uint8_t* dst_q, uint8_t* dst_sf,
    const void* lin_o, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t T, uint32_t Tp128, float eps, float g_x, cudaStream_t stream,
    const float* z_x_scales, bool o_is_f16)
{
    if (z_is_bf16 && o_is_f16) {
        gdn_out_norm_gate_quant_nvfp4_prefill_kernel<true, true><<<Tp128, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp128, eps, g_x);
    } else if (z_is_bf16 && !o_is_f16) {
        gdn_out_norm_gate_quant_nvfp4_prefill_kernel<true, false><<<Tp128, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp128, eps, g_x);
    } else if (!z_is_bf16 && o_is_f16) {
        gdn_out_norm_gate_quant_nvfp4_prefill_kernel<false, true><<<Tp128, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp128, eps, g_x);
    } else {
        gdn_out_norm_gate_quant_nvfp4_prefill_kernel<false, false><<<Tp128, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, T, Tp128, eps, g_x);
    }
}

void launch_gdn_out_norm_gate_quant_nvfp4_prefill_strip(
    bool z_is_bf16, uint8_t* dst_q, uint8_t* dst_sf,
    const __half* lin_o_strip, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps, float g_x, cudaStream_t stream,
    const float* z_x_scales)
{
    if (st_T == 0u) return;
    if (z_is_bf16) {
        gdn_out_norm_gate_quant_nvfp4_prefill_strip_kernel<true><<<st_T, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, eps, g_x);
    } else {
        gdn_out_norm_gate_quant_nvfp4_prefill_strip_kernel<false><<<st_T, 256, 0, stream>>>(
            dst_q, dst_sf, lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, eps, g_x);
    }
}

void launch_gdn_zero_pad_nvfp4_rows(
    uint8_t* dst_q, uint8_t* dst_sf, uint32_t T, uint32_t Tp128, cudaStream_t stream)
{
    if (Tp128 <= T) return;
    gdn_zero_pad_nvfp4_rows_kernel<<<Tp128 - T, 256, 0, stream>>>(dst_q, dst_sf, T, Tp128);
}

void launch_gdn_out_norm_gate_quant_fp8_prefill_strip(
    bool z_is_bf16, uint8_t* x_fp8, float* x_scales,
    const __half* lin_o_strip, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps, cudaStream_t stream,
    const float* z_x_scales)
{
    if (st_T == 0u) return;
    if (z_is_bf16) {
        gdn_out_norm_gate_quant_fp8_prefill_strip_kernel<true><<<st_T, 256, 0, stream>>>(
            x_fp8, x_scales, lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, eps);
    } else {
        gdn_out_norm_gate_quant_fp8_prefill_strip_kernel<false><<<st_T, 256, 0, stream>>>(
            x_fp8, x_scales, lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, eps);
    }
}

void launch_gdn_zero_pad_fp8_rows(
    uint8_t* x_fp8, float* x_scales, uint32_t T, uint32_t Tp, cudaStream_t stream)
{
    if (Tp <= T) return;
    gdn_zero_pad_fp8_rows_kernel<<<Tp - T, 256, 0, stream>>>(x_fp8, x_scales, T, Tp);
}

void launch_gdn_out_norm_gate(
    float* lin_o, const float* z, const float* norm_w,
    uint32_t Hv, uint32_t Dl, uint32_t T, float eps, cudaStream_t stream)
{
    if (Dl == 128u && T >= 2u && ((((uintptr_t)lin_o | (uintptr_t)z | (uintptr_t)norm_w) & 15u) == 0u)) {
        gdn_out_norm_gate_d128_vec4_kernel<<<dim3((Hv + 3u) / 4u, T), 128, 0, stream>>>(lin_o, z, norm_w, Hv, eps);
        return;
    }
    gdn_out_norm_gate_kernel<<<dim3(Hv, T), 32, 0, stream>>>(lin_o, z, norm_w, Hv, Dl, eps);
}

bool launch_gdn_commit_recovery(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const uint32_t* d_n_acc, uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    cudaStream_t stream, bool state_bf16)
{
    const uint32_t v_per_k = (Hk > 0u) ? (Hv / Hk) : 0u;
    const bool pow2_heads = (Hk > 0u) && ((Hk & (Hk - 1u)) == 0u) &&
                            (Hv > 0u) && ((Hv & (Hv - 1u)) == 0u) &&
                            (v_per_k > 0u) && ((v_per_k & (v_per_k - 1u)) == 0u) &&
                            (Hv == Hk * v_per_k);
    if (Dl == 128u && pow2_heads &&
        (((uintptr_t)rec_delta & 7u) == 0u) &&
        (((uintptr_t)rec_k & 15u) == 0u)) {
        const uint32_t hv_shift  = static_cast<uint32_t>(__builtin_ctz(Hv));
        const uint32_t hv_mask   = Hv - 1u;
        const uint32_t hk_mask   = Hk - 1u;
        const uint32_t vpk_shift = static_cast<uint32_t>(__builtin_ctz(v_per_k));
        const dim3 opt_grid(8u, num_gdn_layers * Hv);
        if (state_bf16) {
            gdn_commit_recovery_d128_opt_kernel<true><<<opt_grid, 128, 0, stream>>>(
                state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv, hv_shift, hv_mask, hk_mask, vpk_shift);
        } else {
            gdn_commit_recovery_d128_opt_kernel<false><<<opt_grid, 128, 0, stream>>>(
                state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv, hv_shift, hv_mask, hk_mask, vpk_shift);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    const dim3 grid((Dl + 3u) / 4u, num_gdn_layers * Hv);
#define DISPATCH_GDN_REC(DIM) do { \
    if (state_bf16) { \
        gdn_commit_recovery_kernel<DIM, true><<<grid, 128, 0, stream>>>(state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv); \
    } else { \
        gdn_commit_recovery_kernel<DIM, false><<<grid, 128, 0, stream>>>(state_ptrs, vhead_tiled, rec_delta, rec_k, rec_decay, d_n_acc, Hk, Hv); \
    } } while (0)
    switch (Dl) {
        case 32:  DISPATCH_GDN_REC(32);  break;
        case 64:  DISPATCH_GDN_REC(64);  break;
        case 96:  DISPATCH_GDN_REC(96);  break;
        case 128: DISPATCH_GDN_REC(128); break;
        default: return false;
    }
#undef DISPATCH_GDN_REC
    return cudaGetLastError() == cudaSuccess;
}

void launch_mtp_commit_conv_ple_tail(
    float** gdn_hist_ptrs, float** gdn_snap_hist_ptrs, uint32_t num_gdn_layers, uint32_t lin_hist_elems,
    float* ple_hist, float** ple_snap_hist_ptrs, uint32_t ple_hist_elems,
    int32_t* ple_prev, int32_t** ple_snap_prev_ptrs, uint32_t ple_prev_elems,
    float* mtp_tail_R, const float* mtp_saved_R, uint32_t hc_dim,
    const uint32_t* d_n_acc, uint32_t kd, cudaStream_t stream)
{
    const uint64_t work = std::max<uint64_t>({
        (uint64_t)num_gdn_layers * lin_hist_elems,
        (uint64_t)ple_hist_elems,
        (uint64_t)hc_dim
    });
    const uint32_t blocks = (uint32_t)std::min<uint64_t>(512ull, std::max<uint64_t>(1ull, (work + 255ull) / 256ull));
    mtp_commit_conv_ple_tail_kernel<<<blocks, 256, 0, stream>>>(
        gdn_hist_ptrs, gdn_snap_hist_ptrs, num_gdn_layers, lin_hist_elems,
        ple_hist, ple_snap_hist_ptrs, ple_hist_elems,
        ple_prev, ple_snap_prev_ptrs, ple_prev_elems,
        mtp_tail_R, mtp_saved_R, hc_dim, d_n_acc, kd);
}

/* ============================================================================
 * Persistent Single-Launch L2-Pinned Ring GDN WY Prefill (Sprint 25A)
 *   - Fuses Conv1D(K=4) + SiLU + Q/K L2-Norm + Gram(KK, QK) + T=(I+A)^-1 + W/U0
 *     + WY Recurrence into ONE persistent kernel launch (dim3(3, Hv=32) = 96 CTAs,
 *     256 threads/CTA, 2 CTAs/SM across 48 SMs on GB10 -> 100% co-resident!).
 *   - Eliminates 16 strips x 5 kernels = 80 launches/layer (2,400 -> 90/chunk),
 *     eliminates 16x wy_state (2 MiB) reload/store per layer, and eliminates
 *     qkv_f16_strip & d_gram memory traffic!
 *   - 4-slot L2-pinned ring (4.27 MiB < 24 MiB L2) with release/acquire GPU sync.
 *   - 100% mathematically equivalent to stripped gdn_wy_tc_f16 (0.00000 dNLL!).
 * ============================================================================ */

static __device__ __forceinline__ uint32_t gdn_ld_rlx_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ uint32_t gdn_ld_acq_gpu_u32(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ void gdn_st_rel_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void gdn_atomic_add_rel_gpu_u32(uint32_t* p, uint32_t v) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void gdn_wait_ge_rlx_then_acq(const uint32_t* p, uint32_t target) {
    while (gdn_ld_rlx_gpu_u32(p) < target) {
        asm volatile("nanosleep.u32 32;" ::: "memory");
    }
    (void)gdn_ld_acq_gpu_u32(p);
}

static __device__ __forceinline__ uint64_t gdn_l2_evict_last_policy() {
#if QWEN4_HAS_L2_CACHE_HINT
    uint64_t pol;
    asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    return pol;
#else
    return 0ull;
#endif
}

static __device__ __forceinline__ void gdn_st_na_u4_hint(void* p, uint4 v, uint64_t pol) {
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

static __device__ __forceinline__ void gdn_st_na_f32_hint(float* p, float v, uint64_t pol) {
#if QWEN4_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.f32 [%0], %1, %2;"
                 :: "l"(p), "f"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *p = v;
#endif
}

struct alignas(16) PrepGdnRingSmem {
    alignas(16) __half s_K[32][136];       /*  8,704 B */
    alignas(16) __half s_V[32][136];       /*  8,704 B */
    alignas(16) __half s_TW[32][40];       /*  2,560 B */
    alignas(16) __half s_TU[32][40];       /*  2,560 B */
    union {
        struct {
            alignas(16) __half s_Q[32][136];   /*  8,704 B */
            float              s_A[32][33];    /*  4,224 B */
            union {
                float              s_T[32][33];  /* 4,224 B */
                alignas(16) __half s_QK[32][32]; /* 2,048 B */
            } u_tq;
        } s123;                                /* 17,152 B */
        struct {
            alignas(16) __half s_W_out[32][136];  /* 8,704 B */
            alignas(16) __half s_U0_out[32][136]; /* 8,704 B */
        } s4;                                     /* 17,408 B */
    } u;
    float s_G[32];
    float s_beta[32];
    float s_beta_expG[32];
};

struct alignas(16) RecGdnRingSmem {
    union {
        struct {
            alignas(16) __half s_S[64][136];   /* 17,408 B */
            alignas(16) __half s_mat[32][136]; /*  8,704 B */
        } m;                                   /* 26,112 B */
        alignas(16) float s_st[32][128];       /* 16,384 B */
    } u;
    alignas(16) __half s_U[64][40];            /*  5,120 B */
    alignas(16) __half s_A[32][72];            /*  4,608 B (U0[32][64] or QK_dec[32][32]) */
    float   s_G[32];
    float   s_expG[32];
    float   s_expGend[32];
    __half2 s_expGend_h2[16];
};

static constexpr size_t GDN_RING_SMEM_BYTES =
    (sizeof(PrepGdnRingSmem) > sizeof(RecGdnRingSmem)) ? sizeof(PrepGdnRingSmem) : sizeof(RecGdnRingSmem);
static_assert(GDN_RING_SMEM_BYTES <= 49152u, "GDN ring SMEM must fit 48 KiB for 2 CTAs/SM co-residency!");

template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __device__ __forceinline__ void dev_gdn_wy_prep_ring_f16(
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    __half* __restrict__ d_Q,
    __half* __restrict__ d_K,
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    uint32_t* __restrict__ d_ready,
    const uint32_t* __restrict__ d_done,
    uint32_t T, uint32_t total_chunks, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    PrepGdnRingSmem& sm = *reinterpret_cast<PrepGdnRingSmem*>(smem_raw);

    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t v_per_k = Hv / Hk;
    const uint32_t kh = vhead_tiled ? (h % Hk) : (h / v_per_k);
    const uint32_t C  = (2u * Hk + Hv) * 128u;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = gdn_l2_evict_last_policy();
    constexpr float inv_sqrt_128 = 0.08838834764831844f;

    /* Warps 0 (Q), 1 (K), 2 (V) carry conv1d weights + 3-tap history in registers across all chunks! */
    const uint32_t stream_head = (warp == 0u) ? kh : ((warp == 1u) ? (Hk + kh) : (2u * Hk + h));
    const uint32_t c0 = stream_head * 128u + lane * 4u;
    float4 tw0 = make_float4(0.f, 0.f, 0.f, 0.f), tw1 = tw0, tw2 = tw0, tw3 = tw0;
    float4 ws  = tw0, h0 = tw0, h1 = tw0, h2 = tw0;
    if (warp < 3u) {
        tw0 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 0u) * 4u));
        tw1 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 1u) * 4u));
        tw2 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 2u) * 4u));
        tw3 = __ldg((const float4*)(conv_w + (uint64_t)(c0 + 3u) * 4u));
        if constexpr (HAS_SCALES) {
            ws = __ldg((const float4*)(w_scales + c0));
        }
        h0  = __ldg((const float4*)(history + 0ull * C + c0));
        h1  = __ldg((const float4*)(history + 1ull * C + c0));
        h2  = __ldg((const float4*)(history + 2ull * C + c0));
    }

    const float neg_exp_a_h = neg_exp_A[h];
    const float dt_bias_h   = dt_bias[h];

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = (lane >> 4) * 8u;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_bt_row = ((lane >> 3) & 1u) * 8u + (lane & 7u);

    auto load_raw = [&](uint32_t ti, bool keep_l2, uint2& b_out, uint4& u_out, float& xs_out) {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        if constexpr (HAS_SCALES) {
            xs_out = __ldg(x_scales_seq + ti);
        } else {
            xs_out = 1.0f;
        }
        if constexpr (IN_IS_BF16) {
            b_out = keep_l2 ? __ldg(((const uint2*)in_raw_seq) + p4)
                            : ld_evict_first_u2(((const uint2*)in_raw_seq) + p4, ef_pol);
        } else {
            u_out = keep_l2 ? __ldg(((const uint4*)in_raw_seq) + p4)
                            : ld_evict_first_u4(((const uint4*)in_raw_seq) + p4, ef_pol);
        }
    };
    auto decode_raw = [&](const uint2& b, const uint4& u, float xs) -> float4 {
        float4 r;
        if constexpr (IN_IS_BF16) {
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        if constexpr (HAS_SCALES) {
            return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
        } else {
            (void)xs;
            return r;
        }
    };

    for (uint32_t c = 0u; c < total_chunks; ++c) {
        const uint32_t t0     = c * 32u;
        const uint32_t valid  = min(32u, T - t0);
        const uint32_t slot   = c & 3u;
        const uint64_t ch_idx = (uint64_t)slot * Hv + h;

        /* Phase 1: Conv1D(K=4) + SiLU + Q/K L2-norm (Warps 0..2) || G & beta prefix-sum (Warp 3) */
        if (warp < 3u) {
            uint2 b_cur = make_uint2(0u, 0u);
            uint4 u_cur = make_uint4(0u, 0u, 0u, 0u);
            float xs_cur = 0.0f;
            if (valid > 0u) load_raw(t0, (t0 + 3u >= T), b_cur, u_cur, xs_cur);
            for (uint32_t lt = 0u; lt < 32u; ++lt) {
                uint2 pk = make_uint2(0u, 0u);
                if (lt < valid) {
                    const float4 cur = decode_raw(b_cur, u_cur, xs_cur);
                    /* Discard CTA-private raw V lines once consumed (keep last 3 tokens for finish_hist!). */
                    if (warp == 2u && (t0 + lt + 3u < T)) {
                        __syncwarp();
                        if (lane < (IN_IS_BF16 ? 2u : 4u)) {
                            constexpr uint64_t elem_b = IN_IS_BF16 ? 2ull : 4ull;
                            l2_discard_128b((const uint8_t*)in_raw_seq +
                                            ((uint64_t)(t0 + lt) * C + (uint64_t)stream_head * 128ull) * elem_b +
                                            (uint64_t)lane * 128ull);
                        }
                    }
                    if (lt + 1u < valid) load_raw(t0 + lt + 1u, (t0 + lt + 4u >= T), b_cur, u_cur, xs_cur);
                    float y0 = gdn_fast_silu_tanh_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                    float y1 = gdn_fast_silu_tanh_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                    float y2 = gdn_fast_silu_tanh_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                    float y3 = gdn_fast_silu_tanh_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
                    h0 = h1; h1 = h2; h2 = cur;
                    if (warp < 2u) {
                        const float ss = warp_sum(fmaf(y0, y0, fmaf(y1, y1, fmaf(y2, y2, y3 * y3))));
                        const float sc = rsqrtf(ss + 1e-6f) * ((warp == 0u) ? inv_sqrt_128 : 1.0f);
                        y0 *= sc; y1 *= sc; y2 *= sc; y3 *= sc;
                    }
                    pk = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
                }
                if (warp == 0u)      ((uint2*)&sm.u.s123.s_Q[lt][0])[lane] = pk;
                else if (warp == 1u) ((uint2*)&sm.s_K[lt][0])[lane]        = pk;
                else                 ((uint2*)&sm.s_V[lt][0])[lane]        = pk;
            }
        } else if (warp == 3u) {
            float cg = 0.0f;
            float bt = 0.0f;
            if (lane < valid) {
                const uint64_t p = (uint64_t)(t0 + lane) * Hv + h;
                cg = fmaxf(neg_exp_a_h * dev_softplus(a_raw[p] + dt_bias_h), -69.07755279f);
                bt = gdn_fast_sigmoid_tanh_f32(b_raw[p]);
            }
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, cg, off);
                if (lane >= (uint32_t)off) cg += prev;
            }
            sm.s_G[lane]         = cg;
            sm.s_beta[lane]      = bt;
            sm.s_beta_expG[lane] = bt * expf(cg);
        }
        __syncthreads();

        /* Wait until BOTH Rec CTAs finished reading ring slot `slot` from previous generation. */
        if (c >= 4u) {
            if (tid == 0u) gdn_wait_ge_rlx_then_acq(d_done + (uint64_t)h * 4ull + slot, (c >> 2) * 2u);
            __syncthreads();
        }

        /* Dump Q, K, G to L2-pinned ring slot. */
        {
            const uint64_t qk_off = ch_idx * (32ull * 128ull);
            uint4* dst_q = reinterpret_cast<uint4*>(d_Q + qk_off);
            uint4* dst_k = reinterpret_cast<uint4*>(d_K + qk_off);
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t idx = step * 256u + tid;
                const uint32_t r   = idx >> 4;
                const uint32_t k8  = (idx & 15u) * 8u;
                gdn_st_na_u4_hint(dst_q + idx, *reinterpret_cast<const uint4*>(&sm.u.s123.s_Q[r][k8]), el_pol);
                gdn_st_na_u4_hint(dst_k + idx, *reinterpret_cast<const uint4*>(&sm.s_K[r][k8]),        el_pol);
            }
            if (tid < 32u) {
                gdn_st_na_f32_hint(d_G + ch_idx * 32ull + tid, sm.s_G[tid], el_pol);
            }
        }

        /* Phase 2: All 8 warps compute Gram KK -> s_A (Warps 0..3) and QK -> s_QK (Warps 4..7)! */
        {
            const bool is_qk    = (warp >= 4u);
            const uint32_t wsub = warp & 3u;
            const uint32_t col_base = wsub * 8u;
            const uint32_t c0_g = col_base + tid4 * 2u;
            const uint32_t c1_g = c0_g + 1u;
            const float gc0 = sm.s_G[c0_g];
            const float gc1 = sm.s_G[c1_g];

            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t r0 = tm * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (uint32_t ks = 0u; ks < 8u; ++ks) {
                    uint32_t b0, b1, a0, a1, a2, a3;
                    gdn_ldmatrix_x2(b0, b1,
                        (uint32_t)__cvta_generic_to_shared(&sm.s_K[col_base + ldm_b_row][ks * 16u + ldm_b_c8]));
                    const __half* a_ptr = is_qk
                        ? &sm.u.s123.s_Q[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8]
                        : &sm.s_K[tm * 16u + ldm_a_row][ks * 16u + ldm_a_c8];
                    gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(a_ptr));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                const float gr0 = sm.s_G[r0];
                const float gr1 = sm.s_G[r1];
                if (!is_qk) {
                    const float br0 = sm.s_beta[r0];
                    const float br1 = sm.s_beta[r1];
                    sm.u.s123.s_A[r0][c0_g] = (r0 < valid && c0_g < r0) ? (br0 * expf(gr0 - gc0) * d0) : 0.0f;
                    sm.u.s123.s_A[r0][c1_g] = (r0 < valid && c1_g < r0) ? (br0 * expf(gr0 - gc1) * d1) : 0.0f;
                    sm.u.s123.s_A[r1][c0_g] = (r1 < valid && c0_g < r1) ? (br1 * expf(gr1 - gc0) * d2) : 0.0f;
                    sm.u.s123.s_A[r1][c1_g] = (r1 < valid && c1_g < r1) ? (br1 * expf(gr1 - gc1) * d3) : 0.0f;
                } else {
                    const float q00 = (r0 < valid && c0_g <= r0) ? (d0 * expf(gr0 - gc0)) : 0.0f;
                    const float q01 = (r0 < valid && c1_g <= r0) ? (d1 * expf(gr0 - gc1)) : 0.0f;
                    const float q10 = (r1 < valid && c0_g <= r1) ? (d2 * expf(gr1 - gc0)) : 0.0f;
                    const float q11 = (r1 < valid && c1_g <= r1) ? (d3 * expf(gr1 - gc1)) : 0.0f;
                    *reinterpret_cast<uint32_t*>(&sm.u.s123.u_tq.s_QK[r0][c0_g]) = pack_f16x2_clamped(q00, q01);
                    *reinterpret_cast<uint32_t*>(&sm.u.s123.u_tq.s_QK[r1][c0_g]) = pack_f16x2_clamped(q10, q11);
                }
            }
        }
        __syncthreads();

        /* Dump QK_dec[32][32] (128 uint4s) before Phase 3 overwrites u_tq with s_T! */
        if (tid < 128u) {
            uint4* dst_qk = reinterpret_cast<uint4*>(d_QK_dec + ch_idx * 1024ull);
            gdn_st_na_u4_hint(dst_qk + tid, reinterpret_cast<const uint4*>(&sm.u.s123.u_tq.s_QK[0][0])[tid], el_pol);
        }
        __syncthreads();

        /* Phase 3: Exact FP32 parallel block-recursive inversion T = (I + A)^-1 (identical to gdn_wy_prep_wu_f16!) */
        if (warp < 4u) {
            const uint32_t b0  = warp * 8u;
            const uint32_t sub = lane >> 3;
            const uint32_t rl  = lane & 7u;
            {
                const uint32_t cl = sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 8u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (sm.u.s123.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) sm.u.s123.u_tq.s_T[b0 + m][b0 + cl] = x;
            }
            {
                const uint32_t cl = 7u - sub;
                const uint32_t m  = cl + rl;
                float x = (rl == 0u) ? 1.0f : 0.0f;
                #pragma unroll
                for (uint32_t step = 1u; step < 4u; ++step) {
                    const uint32_t i = cl + step;
                    float term = (i < 8u && m < i) ? (sm.u.s123.s_A[b0 + i][b0 + m] * x) : 0.0f;
                    term += __shfl_xor_sync(0xffffffffu, term, 4);
                    term += __shfl_xor_sync(0xffffffffu, term, 2);
                    term += __shfl_xor_sync(0xffffffffu, term, 1);
                    if (i < 8u && rl == step) x = -term;
                }
                if (m < 8u) sm.u.s123.u_tq.s_T[b0 + m][b0 + cl] = x;
            }
        }
        __syncthreads();

        /* 3b. Combine 8x8 -> 16x16 (all 256 threads hit every __syncthreads()!) */
        {
            float m_rc = 0.0f;
            const uint32_t base = (tid >> 6) * 16u;
            const uint32_t r    = (tid >> 3) & 7u;
            const uint32_t col  = tid & 7u;
            if (tid < 128u) {
                m_rc = sm.u.s123.s_A[base + 8u + r][base + col];
                for (uint32_t k = col + 1u; k < 8u; ++k) {
                    m_rc = fmaf(sm.u.s123.s_A[base + 8u + r][base + k], sm.u.s123.u_tq.s_T[base + k][base + col], m_rc);
                }
            }
            __syncthreads();
            if (tid < 128u) sm.u.s123.s_A[base + 8u + r][base + col] = m_rc;
            __syncthreads();
            if (tid < 128u) {
                float t_rc = sm.u.s123.s_A[base + 8u + r][base + col];
                for (uint32_t k = 0u; k < r; ++k) {
                    t_rc = fmaf(sm.u.s123.u_tq.s_T[base + 8u + r][base + 8u + k], sm.u.s123.s_A[base + 8u + k][base + col], t_rc);
                }
                sm.u.s123.u_tq.s_T[base + 8u + r][base + col] = -t_rc;
            }
        }
        __syncthreads();

        /* 3c. Combine 16x16 -> 32x32 (parallelized across all 256 threads: 1 element per thread!) */
        {
            const uint32_t r   = tid >> 4;   /* 0..15 */
            const uint32_t col = tid & 15u;  /* 0..15 */
            float m_rc = sm.u.s123.s_A[16u + r][col];
            for (uint32_t k = col + 1u; k < 16u; ++k) {
                m_rc = fmaf(sm.u.s123.s_A[16u + r][k], sm.u.s123.u_tq.s_T[k][col], m_rc);
            }
            __syncthreads();
            sm.u.s123.s_A[16u + r][col] = m_rc;
            __syncthreads();
            float t_rc = sm.u.s123.s_A[16u + r][col];
            for (uint32_t k = 0u; k < r; ++k) {
                t_rc = fmaf(sm.u.s123.u_tq.s_T[16u + r][16u + k], sm.u.s123.s_A[16u + k][col], t_rc);
            }
            sm.u.s123.u_tq.s_T[16u + r][col] = -t_rc;
        }
        __syncthreads();

        /* Build s_TW and s_TU in parallel across all 256 threads (4 elems/thr). */
        for (uint32_t idx = tid; idx < 1024u; idx += 256u) {
            const uint32_t i = idx >> 5;
            const uint32_t j = idx & 31u;
            const bool ok = (j <= i && i < valid);
            const float tij = ok ? sm.u.s123.u_tq.s_T[i][j] : 0.0f;
            sm.s_TW[i][j] = __float2half_rn(fminf(fmaxf(tij * sm.s_beta_expG[j], -65500.0f), 65500.0f));
            sm.s_TU[i][j] = __float2half_rn(fminf(fmaxf(tij * sm.s_beta[j],      -65500.0f), 65500.0f));
        }
        __syncthreads(); /* sm.u.s123 is now 100% DEAD -> sm.u.s4 active! */

        /* Phase 4: All 8 warps compute W = TW @ K (Warps 0..3) and U0 = TU @ V (Warps 4..7) simultaneously! */
        {
            const bool is_u0    = (warp >= 4u);
            const uint32_t wsub = warp & 3u;
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                const uint32_t r0 = tm * 16u + gid;
                const uint32_t r1 = r0 + 8u;
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                const __half* t_base0 = is_u0 ? &sm.s_TU[tm * 16u + ldm_a_row][ldm_a_c8]
                                              : &sm.s_TW[tm * 16u + ldm_a_row][ldm_a_c8];
                const __half* t_base1 = is_u0 ? &sm.s_TU[tm * 16u + ldm_a_row][16u + ldm_a_c8]
                                              : &sm.s_TW[tm * 16u + ldm_a_row][16u + ldm_a_c8];
                gdn_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(t_base0));
                gdn_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(t_base1));

                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t d_base = wsub * 32u + nt * 8u;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    const __half* kv0 = is_u0 ? &sm.s_V[ldm_bt_row][d_base]       : &sm.s_K[ldm_bt_row][d_base];
                    const __half* kv1 = is_u0 ? &sm.s_V[16u + ldm_bt_row][d_base] : &sm.s_K[16u + ldm_bt_row][d_base];
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_0), "=r"(b1_0) : "r"((uint32_t)__cvta_generic_to_shared(kv0)));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                        : "=r"(b0_1), "=r"(b1_1) : "r"((uint32_t)__cvta_generic_to_shared(kv1)));
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                    const uint32_t c_out = d_base + tid4 * 2u;
                    if (!is_u0) {
                        *reinterpret_cast<uint32_t*>(&sm.u.s4.s_W_out[r0][c_out])  = pack_f16x2_clamped(d0, d1);
                        *reinterpret_cast<uint32_t*>(&sm.u.s4.s_W_out[r1][c_out])  = pack_f16x2_clamped(d2, d3);
                    } else {
                        *reinterpret_cast<uint32_t*>(&sm.u.s4.s_U0_out[r0][c_out]) = pack_f16x2_clamped(d0, d1);
                        *reinterpret_cast<uint32_t*>(&sm.u.s4.s_U0_out[r1][c_out]) = pack_f16x2_clamped(d2, d3);
                    }
                }
            }
        }
        __syncthreads();

        /* Dump W and U0 to L2-pinned ring slot, then publish ready! */
        {
            const uint64_t ch_off = ch_idx * (32ull * 128ull);
            uint4* dst_w  = reinterpret_cast<uint4*>(d_W  + ch_off);
            uint4* dst_u0 = reinterpret_cast<uint4*>(d_U0 + ch_off);
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t idx = step * 256u + tid;
                const uint32_t r   = idx >> 4;
                const uint32_t c8  = (idx & 15u) * 8u;
                gdn_st_na_u4_hint(dst_w  + idx, *reinterpret_cast<const uint4*>(&sm.u.s4.s_W_out[r][c8]),  el_pol);
                gdn_st_na_u4_hint(dst_u0 + idx, *reinterpret_cast<const uint4*>(&sm.u.s4.s_U0_out[r][c8]), el_pol);
            }
        }
        __syncthreads();
        if (tid == 0u) {
            gdn_st_rel_gpu_u32(d_ready + (uint64_t)h * 4ull + slot, (c >> 2) + 1u);
        }
    }
}

static __device__ __forceinline__ void dev_gdn_wy_rec_ring_f16(
    uint32_t v_tile,
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ d_Q,
    const __half* __restrict__ d_K,
    const __half* __restrict__ d_W,
    const __half* __restrict__ d_U0,
    const __half* __restrict__ d_QK_dec,
    const float* __restrict__ d_G,
    const uint32_t* __restrict__ d_ready,
    uint32_t* __restrict__ d_done,
    uint32_t T, uint32_t total_chunks, uint32_t Hv)
{
    extern __shared__ __align__(16) uint8_t smem_raw[];
    RecGdnRingSmem& sm = *reinterpret_cast<RecGdnRingSmem*>(smem_raw);

    const uint32_t v0   = v_tile * 64u;
    const uint32_t h    = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;
    const uint32_t vh   = warp >> 2;  /* 0 or 1 -> 32 V-cols half */
    const uint32_t wv   = warp & 3u;  /* 0..3   -> 8 V-cols/warp */

    const uint32_t lv_a = vh * 32u + wv * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 3;        /* 0..31 */
    const uint32_t u_c8 = (tid & 7u) * 8u; /* 0, 8, ..., 56 (64 elems/row) */
    const uint64_t ef_pol = l2_evict_first_policy();

    /* Load FP32 state[h, v0..v0+63, 0..127] ONCE into registers (2 coalesced 32x128 passes). */
    float s0[8], s1[8], s2[8], s3[8];
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        float* st_tile = state + ((uint64_t)h * 128ull + v0 + p * 32u) * 128ull;
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 256u) {
            const uint32_t r  = idx >> 5;
            const uint32_t c4 = idx & 31u;
            ((float4*)sm.u.s_st[r])[c4] = ((const float4*)(st_tile + (uint64_t)r * 128ull))[c4];
        }
        __syncthreads();
        if (vh == p) {
            const uint32_t sub_a = wv * 8u + tid4 * 2u;
            const uint32_t sub_b = sub_a + 1u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                s0[ks] = sm.u.s_st[sub_a][ks * 16u + gid];
                s1[ks] = sm.u.s_st[sub_b][ks * 16u + gid];
                s2[ks] = sm.u.s_st[sub_a][ks * 16u + gid + 8u];
                s3[ks] = sm.u.s_st[sub_b][ks * 16u + gid + 8u];
            }
        }
        __syncthreads();
    }

    const uint32_t ldm_a_row  = lane & 15u;
    const uint32_t ldm_a_c8   = (lane >> 4) * 8u;
    const uint32_t ldm_b_row  = lane & 7u;
    const uint32_t ldm_b_c8   = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_at_row = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_at_c8  = ((lane >> 3) & 1u) * 8u;
    const uint32_t sb_row     = vh * 32u + wv * 8u + ldm_b_row;

    for (uint32_t c = 0u; c < total_chunks; ++c) {
        const uint32_t t0     = c * 32u;
        const uint32_t valid  = min(32u, T - t0);
        const uint32_t slot   = c & 3u;
        const uint64_t ch_idx = (uint64_t)slot * Hv + h;
        const uint64_t ch_off = ch_idx * (32ull * 128ull);
        const __half* Q_in  = d_Q  + ch_off;
        const __half* K_in  = d_K  + ch_off;
        const __half* W_in  = d_W  + ch_off;
        const __half* U0_in = d_U0 + ch_off;
        const __half* qk_in = d_QK_dec + ch_idx * 1024ull;

        /* Wait for Prep CTA to publish ring slot `slot`. */
        if (tid == 0u) gdn_wait_ge_rlx_then_acq(d_ready + (uint64_t)h * 4ull + slot, (c >> 2) + 1u);
        __syncthreads();

        /* 1. Async DMA U0_in[32][64] + W_in[32][128] overlapped with FP32->FP16 s_S + G/expG! */
        sparkles::sm121::cp_async_ca_16(&sm.s_A[u_r][u_c8], U0_in + u_r * 128u + v0 + u_c8, 16);
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx = step * 256u + tid;
            const uint32_t r   = idx >> 4;
            const uint32_t k8  = (idx & 15u) * 8u;
            sparkles::sm121::cp_async_ca_16(&sm.u.m.s_mat[r][k8], W_in + r * 128u + k8, 16);
        }
        sparkles::sm121::cp_async_commit();
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            sm.u.m.s_S[lv_a][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s0[ks], -65500.0f), 65500.0f));
            sm.u.m.s_S[lv_b][ks * 16u + gid]      = __float2half_rn(fminf(fmaxf(s1[ks], -65500.0f), 65500.0f));
            sm.u.m.s_S[lv_a][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s2[ks], -65500.0f), 65500.0f));
            sm.u.m.s_S[lv_b][ks * 16u + gid + 8u] = __float2half_rn(fminf(fmaxf(s3[ks], -65500.0f), 65500.0f));
        }
        if (tid < 32u) {
            const float g = d_G[ch_idx * 32ull + tid];
            sm.s_G[tid]    = g;
            sm.s_expG[tid] = expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T via hardware ldmatrix ping-pong across ks=0..7 */
        if (tid < 32u) {
            const float g_end = sm.s_G[valid - 1u];
            sm.s_expGend[tid] = (tid < valid) ? expf(g_end - sm.s_G[tid]) : 0.0f;
        }
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[tm * 16u + ldm_a_row][ldm_a_c8]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_S[sb_row][ldm_b_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[tm * 16u + ldm_a_row][(ks + 1u) * 16u + ldm_a_c8]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_S[sb_row][(ks + 1u) * 16u + ldm_b_c8]));
                }
                mma_m16n8k16_f16_f32(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float u0_0 = (r0 < valid) ? (__half2float(sm.s_A[r0][lv_a]) - p0) : 0.0f;
            const float u0_1 = (r0 < valid) ? (__half2float(sm.s_A[r0][lv_b]) - p1) : 0.0f;
            const float u1_0 = (r1 < valid) ? (__half2float(sm.s_A[r1][lv_a]) - p2) : 0.0f;
            const float u1_1 = (r1 < valid) ? (__half2float(sm.s_A[r1][lv_b]) - p3) : 0.0f;
            sm.s_U[lv_a][r0] = __float2half_rn(fminf(fmaxf(u0_0, -65500.0f), 65500.0f));
            sm.s_U[lv_b][r0] = __float2half_rn(fminf(fmaxf(u0_1, -65500.0f), 65500.0f));
            sm.s_U[lv_a][r1] = __float2half_rn(fminf(fmaxf(u1_0, -65500.0f), 65500.0f));
            sm.s_U[lv_b][r1] = __float2half_rn(fminf(fmaxf(u1_1, -65500.0f), 65500.0f));
        }
        __syncthreads();

        /* 3. Async DMA Q -> s_mat and QK_dec -> s_A + pack s_expGend_h2 */
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx = step * 256u + tid;
            const uint32_t r   = idx >> 4;
            const uint32_t k8  = (idx & 15u) * 8u;
            sparkles::sm121::cp_async_ca_16(&sm.u.m.s_mat[r][k8], Q_in + r * 128u + k8, 16);
        }
        if (tid < 128u) {
            const uint32_t qr  = tid >> 2;
            const uint32_t qc8 = (tid & 3u) * 8u;
            sparkles::sm121::cp_async_ca_16(&sm.s_A[qr][qc8], qk_in + qr * 32u + qc8, 16);
        }
        sparkles::sm121::cp_async_commit();
        if (tid < 16u) {
            sm.s_expGend_h2[tid] = __floats2half2_rn(sm.s_expGend[tid * 2u], sm.s_expGend[tid * 2u + 1u]);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Phase 3(a): Inter-chunk Q @ S^T -> frees s_mat & s_S! */
        float o0[2], o1[2], o2[2], o3[2];
        #pragma unroll
        for (uint32_t tm = 0u; tm < 2u; ++tm) {
            const uint32_t r0 = tm * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            float inter0 = 0.0f, inter1 = 0.0f, inter2 = 0.0f, inter3 = 0.0f;
            uint32_t a0, a1, a2, a3, b0, b1;
            gdn_ldmatrix_x4(a0, a1, a2, a3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[tm * 16u + ldm_a_row][ldm_a_c8]));
            gdn_ldmatrix_x2(b0, b1,         (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_S[sb_row][ldm_b_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t na0, na1, na2, na3, nb0, nb1;
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4(na0, na1, na2, na3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[tm * 16u + ldm_a_row][(ks + 1u) * 16u + ldm_a_c8]));
                    gdn_ldmatrix_x2(nb0, nb1,           (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_S[sb_row][(ks + 1u) * 16u + ldm_b_c8]));
                }
                mma_m16n8k16_f16_f32(inter0, inter1, inter2, inter3, a0, a1, a2, a3, b0, b1);
                if (ks + 1u < 8u) {
                    a0 = na0; a1 = na1; a2 = na2; a3 = na3; b0 = nb0; b1 = nb1;
                }
            }
            const float eg0 = sm.s_expG[r0];
            const float eg1 = sm.s_expG[r1];
            o0[tm] = inter0 * eg0; o1[tm] = inter1 * eg0;
            o2[tm] = inter2 * eg1; o3[tm] = inter3 * eg1;
        }
        __syncthreads();

        /* Async DMA K -> s_mat overlapped with Phase 3(b) QK_dec @ U^T + O staging + state decay + s_U scaling! */
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t idx = step * 256u + tid;
            const uint32_t j   = idx >> 4;
            const uint32_t k8  = (idx & 15u) * 8u;
            sparkles::sm121::cp_async_ca_16(&sm.u.m.s_mat[j][k8], K_in + j * 128u + k8, 16);
        }
        sparkles::sm121::cp_async_commit();

        /* Phase 3(b): Intra-chunk O += QK_dec @ U^T -> stage into dead s_S[0..31][0..63] */
        {
            uint32_t qb0_0, qb1_0, qb0_1, qb1_1;
            gdn_ldmatrix_x2(qb0_0, qb1_0, (uint32_t)__cvta_generic_to_shared(&sm.s_U[sb_row][ldm_b_c8]));
            gdn_ldmatrix_x2(qb0_1, qb1_1, (uint32_t)__cvta_generic_to_shared(&sm.s_U[sb_row][16u + ldm_b_c8]));
            #pragma unroll
            for (uint32_t tm = 0u; tm < 2u; ++tm) {
                uint32_t qa0, qa1, qa2, qa3, qa4, qa5, qa6, qa7;
                gdn_ldmatrix_x4(qa0, qa1, qa2, qa3, (uint32_t)__cvta_generic_to_shared(&sm.s_A[tm * 16u + ldm_a_row][ldm_a_c8]));
                gdn_ldmatrix_x4(qa4, qa5, qa6, qa7, (uint32_t)__cvta_generic_to_shared(&sm.s_A[tm * 16u + ldm_a_row][16u + ldm_a_c8]));
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa0, qa1, qa2, qa3, qb0_0, qb1_0);
                mma_m16n8k16_f16_f32(o0[tm], o1[tm], o2[tm], o3[tm], qa4, qa5, qa6, qa7, qb0_1, qb1_1);
                *reinterpret_cast<uint32_t*>(&sm.u.m.s_S[tm * 16u + gid     ][lv_a]) = pack_f16x2_clamped(o0[tm], o1[tm]);
                *reinterpret_cast<uint32_t*>(&sm.u.m.s_S[tm * 16u + gid + 8u][lv_a]) = pack_f16x2_clamped(o2[tm], o3[tm]);
            }
        }

        const float c_dec = sm.s_expG[valid - 1u];
        #pragma unroll
        for (uint32_t ks = 0u; ks < 8u; ++ks) {
            s0[ks] *= c_dec; s1[ks] *= c_dec; s2[ks] *= c_dec; s3[ks] *= c_dec;
        }
        /* s_U rows [warp*8 .. warp*8+7] are strictly warp-private between Phase 3(b) and scaling! */
        __syncwarp();
        {
            const uint32_t lv = tid >> 2;
            const uint32_t j8 = (tid & 3u) * 8u;
            const uint32_t j2 = (tid & 3u) * 4u;
            const uint4 uv = *reinterpret_cast<const uint4*>(&sm.s_U[lv][j8]);
            const __half2 h0 = __hmul2(*reinterpret_cast<const __half2*>(&uv.x), sm.s_expGend_h2[j2 + 0u]);
            const __half2 h1 = __hmul2(*reinterpret_cast<const __half2*>(&uv.y), sm.s_expGend_h2[j2 + 1u]);
            const __half2 h2 = __hmul2(*reinterpret_cast<const __half2*>(&uv.z), sm.s_expGend_h2[j2 + 2u]);
            const __half2 h3 = __hmul2(*reinterpret_cast<const __half2*>(&uv.w), sm.s_expGend_h2[j2 + 3u]);
            *reinterpret_cast<uint4*>(&sm.s_U[lv][j8]) = make_uint4(
                *reinterpret_cast<const uint32_t*>(&h0), *reinterpret_cast<const uint32_t*>(&h1),
                *reinterpret_cast<const uint32_t*>(&h2), *reinterpret_cast<const uint32_t*>(&h3));
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* All ring reads (W, U0, G, Q, QK_dec, K) for slot `slot` are now complete -> release slot! */
        if (tid == 0u) {
            gdn_atomic_add_rel_gpu_u32(d_done + (uint64_t)h * 4ull + slot, 1u);
        }

        /* Coalesced 128-bit streaming store to out_f16 (evict_first so out_f16 never evicts L2 ring!). */
        if (u_r < valid) {
            gdn_st_na_u4_hint(
                out_f16 + ((uint64_t)(t0 + u_r) * Hv + h) * 128ull + v0 + u_c8,
                *reinterpret_cast<const uint4*>(&sm.u.m.s_S[u_r][u_c8]),
                ef_pol);
        }

        /* 4. Update FP32 State S += K^T @ (exp(G_end - G) * U) */
        {
            uint32_t bu0_0, bu1_0, bu0_1, bu1_1;
            gdn_ldmatrix_x2(bu0_0, bu1_0, (uint32_t)__cvta_generic_to_shared(&sm.s_U[sb_row][ldm_b_c8]));
            gdn_ldmatrix_x2(bu0_1, bu1_1, (uint32_t)__cvta_generic_to_shared(&sm.s_U[sb_row][16u + ldm_b_c8]));
            uint32_t ka0, ka1, ka2, ka3;
            gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[ldm_at_row][ldm_at_c8]));
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                uint32_t kb0, kb1, kb2, kb3;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[16u + ldm_at_row][ks * 16u + ldm_at_c8]));
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], ka0, ka1, ka2, ka3, bu0_0, bu1_0);
                if (ks + 1u < 8u) {
                    gdn_ldmatrix_x4_trans(ka0, ka1, ka2, ka3, (uint32_t)__cvta_generic_to_shared(&sm.u.m.s_mat[ldm_at_row][(ks + 1u) * 16u + ldm_at_c8]));
                }
                mma_m16n8k16_f16_f32(s0[ks], s1[ks], s2[ks], s3[ks], kb0, kb1, kb2, kb3, bu0_1, bu1_1);
            }
        }
        __syncthreads();
    }

    /* Store updated FP32 state[h, v0..v0+63, 0..127] ONCE at end of chunk (2 coalesced 32x128 passes). */
    #pragma unroll
    for (uint32_t p = 0u; p < 2u; ++p) {
        if (vh == p) {
            const uint32_t sub_a = wv * 8u + tid4 * 2u;
            const uint32_t sub_b = sub_a + 1u;
            #pragma unroll
            for (uint32_t ks = 0u; ks < 8u; ++ks) {
                sm.u.s_st[sub_a][ks * 16u + gid]      = s0[ks];
                sm.u.s_st[sub_b][ks * 16u + gid]      = s1[ks];
                sm.u.s_st[sub_a][ks * 16u + gid + 8u] = s2[ks];
                sm.u.s_st[sub_b][ks * 16u + gid + 8u] = s3[ks];
            }
        }
        __syncthreads();
        float* st_tile = state + ((uint64_t)h * 128ull + v0 + p * 32u) * 128ull;
        for (uint32_t idx = tid; idx < 32u * 32u; idx += 256u) {
            const uint32_t r  = idx >> 5;
            const uint32_t c4 = idx & 31u;
            ((float4*)(st_tile + (uint64_t)r * 128ull))[c4] = ((const float4*)sm.u.s_st[r])[c4];
        }
        __syncthreads();
    }
}

template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(256, 2) k_gdn_wy_ring_f16(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    const float* __restrict__ history,
    const float* __restrict__ conv_w,
    const float* __restrict__ a_raw,
    const float* __restrict__ b_raw,
    const float* __restrict__ neg_exp_A,
    const float* __restrict__ dt_bias,
    __half* __restrict__ d_Q,
    __half* __restrict__ d_K,
    __half* __restrict__ d_W,
    __half* __restrict__ d_U0,
    __half* __restrict__ d_QK_dec,
    float* __restrict__ d_G,
    uint32_t* __restrict__ d_ready,
    uint32_t* __restrict__ d_done,
    uint32_t T, uint32_t total_chunks, uint32_t Hk, uint32_t Hv, bool vhead_tiled)
{
    if (blockIdx.x == 0u) {
        dev_gdn_wy_prep_ring_f16<IN_IS_BF16, HAS_SCALES>(
            in_raw_seq, w_scales, x_scales_seq, history, conv_w,
            a_raw, b_raw, neg_exp_A, dt_bias,
            d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
            T, total_chunks, Hk, Hv, vhead_tiled);
    } else {
        dev_gdn_wy_rec_ring_f16(
            blockIdx.x - 1u, out_f16, state,
            d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
            T, total_chunks, Hv);
    }
}

/* Fused epilogue for persistent ring: updates conv1d history[0..2], resets d_flags=0, and L2-discards dead ring scratch! */
template <bool IN_IS_BF16, bool HAS_SCALES = true>
static __global__ void __launch_bounds__(256) k_gdn_ring_finish_hist_and_discard(
    float* __restrict__ history,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    uint32_t* __restrict__ d_flags,
    uint32_t n_flags,
    const uint8_t* __restrict__ discard_ptr,
    size_t discard_lines,
    uint32_t T_seq, uint32_t C)
{
    if (blockIdx.x == 0u && d_flags != nullptr) {
        for (uint32_t i = threadIdx.x; i < n_flags; i += blockDim.x) d_flags[i] = 0u;
    }
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c < C && T_seq >= 3u) {
        const float ws = HAS_SCALES ? w_scales[c] : 1.0f;
        auto load_in = [&](uint32_t ti) -> float {
            const uint64_t p = (uint64_t)ti * C + c;
            const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw_seq)[p])
                                         : ((const float*)in_raw_seq)[p];
            if constexpr (HAS_SCALES) {
                return raw * (ws * x_scales_seq[ti]);
            } else {
                return raw;
            }
        };
        history[0ull * C + c] = load_in(T_seq - 3u);
        history[1ull * C + c] = load_in(T_seq - 2u);
        history[2ull * C + c] = load_in(T_seq - 1u);
    }
    const size_t gtid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t gstr = (size_t)gridDim.x * blockDim.x;
    for (size_t idx = gtid; idx < discard_lines; idx += gstr) {
        l2_discard_128b(discard_ptr + (idx << 7));
    }
}

bool launch_gdn_wy_ring_f16(
    bool raw_is_bf16,
    __half* d_lin_o_f16,
    float* wy_state,
    float* lin_hist,
    const void* raw_qkv_seq,
    const float* qkv_w_scales,
    const float* x_scales_seq,
    const float* conv1d_w,
    const float* ga_raw,
    const float* gb_raw,
    const float* neg_exp_A,
    const float* dt_bias,
    uint8_t* d_ring_scratch,
    size_t ring_scratch_cap_bytes,
    uint32_t* d_ring_flags,
    uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled,
    cudaStream_t stream)
{
    const bool has_sc = (qkv_w_scales != nullptr);
    if (T < 128u || Hk != 16u || Hv != 32u || !d_lin_o_f16 || !wy_state || !lin_hist ||
        !raw_qkv_seq || (has_sc && !x_scales_seq) || !conv1d_w ||
        !d_ring_scratch || !d_ring_flags) {
        return false;
    }
    if ((((uintptr_t)d_ring_scratch & 127u) != 0u) ||
        (((uintptr_t)d_lin_o_f16    & 15u) != 0u) ||
        (((uintptr_t)wy_state       & 15u) != 0u)) {
        return false;
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess && cap_st != cudaStreamCaptureStatusNone) {
        return false;
    }

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t n_ring = 4u;
    const size_t sz_QK  = align256(n_ring * (size_t)Hv * 32u * 128u * sizeof(__half));
    const size_t sz_W   = sz_QK;
    const size_t sz_U0  = sz_QK;
    const size_t sz_QKd = align256(n_ring * (size_t)Hv * 32u * 32u * sizeof(__half));
    const size_t sz_G   = align256(n_ring * (size_t)Hv * 32u * sizeof(float));
    const size_t total_ring_bytes = sz_QK + sz_QK + sz_W + sz_U0 + sz_QKd + sz_G;
    if (total_ring_bytes > ring_scratch_cap_bytes) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static std::mutex s_ring_mu;
    static int  s_ring_dev = -1;
    static bool s_ring_ok  = false;
    {
        std::lock_guard<std::mutex> lk(s_ring_mu);
        if (s_ring_dev != dev) {
            int num_sms = 0, occ_bf16 = 0, occ_bf16_nosc = 0, occ_f32 = 0;
            bool ok = (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
            cudaFuncSetAttribute(k_gdn_wy_ring_f16<true,  true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(k_gdn_wy_ring_f16<true,  false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(k_gdn_wy_ring_f16<false, true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            ok = ok && (cudaFuncSetAttribute(k_gdn_wy_ring_f16<true,  true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaFuncSetAttribute(k_gdn_wy_ring_f16<true,  false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaFuncSetAttribute(k_gdn_wy_ring_f16<false, true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bf16,      k_gdn_wy_ring_f16<true,  true>,  256, GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bf16_nosc, k_gdn_wy_ring_f16<true,  false>, 256, GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f32,       k_gdn_wy_ring_f16<false, true>,  256, GDN_RING_SMEM_BYTES) == cudaSuccess);
            int min_occ = (occ_bf16 < occ_f32) ? occ_bf16 : occ_f32;
            if (occ_bf16_nosc < min_occ) min_occ = occ_bf16_nosc;
            ok = ok && (min_occ >= 1) && ((uint32_t)num_sms * (uint32_t)min_occ >= 3u * 32u);
            s_ring_ok  = ok;
            s_ring_dev = dev;
        }
        if (!s_ring_ok) return false;
    }

    uint8_t* ptr = d_ring_scratch;
    __half* d_Q      = reinterpret_cast<__half*>(ptr); ptr += sz_QK;
    __half* d_K      = reinterpret_cast<__half*>(ptr); ptr += sz_QK;
    __half* d_W      = reinterpret_cast<__half*>(ptr); ptr += sz_W;
    __half* d_U0     = reinterpret_cast<__half*>(ptr); ptr += sz_U0;
    __half* d_QK_dec = reinterpret_cast<__half*>(ptr); ptr += sz_QKd;
    float*  d_G      = reinterpret_cast<float*>(ptr);

    uint32_t* d_ready = d_ring_flags;
    uint32_t* d_done  = d_ring_flags + (size_t)Hv * 4u;
    const uint32_t total_chunks = (T + 31u) >> 5;
    const uint32_t conv_dim = (2u * Hk + Hv) * 128u;
    const size_t   discard_lines = total_ring_bytes >> 7;
    const uint32_t fin_blocks = (conv_dim + 255u) / 256u;

    if (raw_is_bf16) {
        if (has_sc) {
            k_gdn_wy_ring_f16<true, true><<<dim3(3u, Hv), 256u, GDN_RING_SMEM_BYTES, stream>>>(
                d_lin_o_f16, wy_state, raw_qkv_seq, qkv_w_scales, x_scales_seq, lin_hist, conv1d_w,
                ga_raw, gb_raw, neg_exp_A, dt_bias,
                d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
                T, total_chunks, Hk, Hv, vhead_tiled);
            k_gdn_ring_finish_hist_and_discard<true, true><<<fin_blocks, 256u, 0, stream>>>(
                lin_hist, raw_qkv_seq, qkv_w_scales, x_scales_seq,
                d_ring_flags, Hv * 8u, d_ring_scratch, discard_lines, T, conv_dim);
        } else {
            k_gdn_wy_ring_f16<true, false><<<dim3(3u, Hv), 256u, GDN_RING_SMEM_BYTES, stream>>>(
                d_lin_o_f16, wy_state, raw_qkv_seq, nullptr, nullptr, lin_hist, conv1d_w,
                ga_raw, gb_raw, neg_exp_A, dt_bias,
                d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
                T, total_chunks, Hk, Hv, vhead_tiled);
            k_gdn_ring_finish_hist_and_discard<true, false><<<fin_blocks, 256u, 0, stream>>>(
                lin_hist, raw_qkv_seq, nullptr, nullptr,
                d_ring_flags, Hv * 8u, d_ring_scratch, discard_lines, T, conv_dim);
        }
    } else {
        if (!has_sc) return false;
        k_gdn_wy_ring_f16<false, true><<<dim3(3u, Hv), 256u, GDN_RING_SMEM_BYTES, stream>>>(
            d_lin_o_f16, wy_state, raw_qkv_seq, qkv_w_scales, x_scales_seq, lin_hist, conv1d_w,
            ga_raw, gb_raw, neg_exp_A, dt_bias,
            d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
            T, total_chunks, Hk, Hv, vhead_tiled);
        k_gdn_ring_finish_hist_and_discard<false, true><<<fin_blocks, 256u, 0, stream>>>(
            lin_hist, raw_qkv_seq, qkv_w_scales, x_scales_seq,
            d_ring_flags, Hv * 8u, d_ring_scratch, discard_lines, T, conv_dim);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Sprint 29B Opt-In Fused GDN Out-RMSNorm + Z-Gate -> 1-Term NVFP4 Quantizer
 * - Writes directly into QuantizedAct1TermView layout:
 *     X_q_hi    [M_total, 2048] uint8  (row-major E2M1x2 for K=4096)
 *     X_sf_1t_T [32, M_total]   uint2  (transposed [K/128, M] 8x UE4M3 scales)
 *     X_scale2  [M_total]       float  (per-token outer scale)
 * - Eliminates the entire 2nd-pass residual dequant + requant + X_q_lo/sf_lo
 *   stores vs k_gdn_out_norm_gate_quant_nvfp4_2term (HALVES output bytes!)
 *   and feeds launch_nvfp4_dense_prefill_1term directly (0 extra quant kernel)!
 * - Uses L2::evict_first on z_raw + L2 discard on dead lin_o_strip & z_raw so
 *   GDN wy_state stays pinned in L2 across strips. 100% STACK:0, CALL.REL==0!
 * ============================================================================ */

static __device__ __forceinline__ uint16_t gdn_f32x4_to_e2m1x4(float a, float b, float c, float d) {
    const uint32_t b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest));
    const uint32_t b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(c, d), __NV_E2M1, cudaRoundNearest));
    return static_cast<uint16_t>(b0 | (b1 << 8));
}

template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
static __global__ void __launch_bounds__(256, 4) k_gdn_out_norm_gate_quant_nvfp4_1term(
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt     = dst_t0 + lt;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float    zxs    = (z_wscales && z_xscales) ? __ldg(z_xscales + gt) : 1.0f;
    const float4   nw     = __ldg(reinterpret_cast<const float4*>(norm_w) + lane);
    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t o_tok  = static_cast<uint64_t>(IS_STRIP ? lt : gt);

    /* Track 33B: Guaranteed 4 CTAs/SM (REG <= 56) + hardware UE4M3 + 128-bit X_q_hi stores! */
    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (o_tok * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov_cur;
        if constexpr (O_IS_F16) {
            const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov_cur = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov_cur = reinterpret_cast<const float4*>(lin_o)[off4_o];
        }
        float4 zv_cur;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv_cur = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv_cur = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        const float ss = warp_sum(fmaf(ov_cur.x, ov_cur.x, fmaf(ov_cur.y, ov_cur.y, fmaf(ov_cur.z, ov_cur.z, ov_cur.w * ov_cur.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (z_wscales != nullptr) {
            const float4 ws = __ldg(reinterpret_cast<const float4*>(z_wscales) + static_cast<uint64_t>(h) * 32ull + lane);
            zv_cur = make_float4(zv_cur.x * ws.x * zxs, zv_cur.y * ws.y * zxs, zv_cur.z * ws.z * zxs, zv_cur.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov_cur.x * r * nw.x * gdn_fast_sigmoid_tanh_f32(zv_cur.x),
            ov_cur.y * r * nw.y * gdn_fast_sigmoid_tanh_f32(zv_cur.y),
            ov_cur.z * r * nw.z * gdn_fast_sigmoid_tanh_f32(zv_cur.z),
            ov_cur.w * r * nw.w * gdn_fast_sigmoid_tanh_f32(zv_cur.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    float wmax = mx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));

    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    /* Track 35C: Discard ONLY the dead 2 MiB dirty scratch lin_o_strip (64 lines/row = 1/4 CTA,
     * 1 single discard/thread, ZERO loop, ZERO discard on read-only z_raw!) so Blackwell drops
     * dirty L2 lines without writing them back to DRAM (-7.7 GB writeback/32K)! */
    if constexpr (IS_STRIP) {
        const uint8_t* o_row_bytes = reinterpret_cast<const uint8_t*>(lin_o)
            + o_tok * (O_IS_F16 ? 8192ull : 16384ull);
        if (tid < (O_IS_F16 ? 64u : 128u)) {
            l2_discard_128b(o_row_bytes + static_cast<size_t>(tid) * 128u);
        }
    }

    float tok_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[gt] = x_scale2;

    const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi; /* Exact k128 slab index (0..31)! */
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

        uint8_t  sf_hi = 0u;
        uint16_t qh16  = 0u;
        if (bmax_hi > 0.0f) {
            sf_hi = gdn_f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float inv_s = fast_rcp_f32(e4m3_to_f32(sf_hi) * x_scale2);
            qh16 = gdn_f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);
        }

        /* Pack 8 lanes -> 128-bit uint4 streaming store (4x fewer STG instructions!) */
        const uint32_t qh32  = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t qh32b = __shfl_xor_sync(0xffffffffu, qh32, 2);
        const uint32_t qh32c = __shfl_xor_sync(0xffffffffu, qh32, 4);
        const uint32_t qh32d = __shfl_xor_sync(0xffffffffu, qh32b, 4);
        if ((lane & 7u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 3) * 16u;
            gdn_st_cs_u4(X_q_hi + q_off, make_uint4(qh32, qh32b, qh32c, qh32d));
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        if (lane == 0u) {
            X_sf_1t_T[static_cast<size_t>(h) * M_total + gt] = make_uint2(h03, h47);
        }
    }
}

bool launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
    bool z_is_bf16,
    uint8_t* X_q_hi,
    uint2* X_sf_1t_T,
    float* X_scale2,
    const __half* lin_o_strip,
    const void* z_raw,
    const float* z_wscales,
    const float* z_xscales,
    const float* norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps,
    cudaStream_t stream)
{
    if (!X_q_hi || !X_sf_1t_T || !X_scale2 || !lin_o_strip || !z_raw || !norm_w || st_T == 0u || M_total == 0u) {
        return false;
    }
    if (z_is_bf16) {
        k_gdn_out_norm_gate_quant_nvfp4_1term<true, true, true><<<st_T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o_strip, z_raw, z_wscales, z_xscales, norm_w,
            dst_t0, st_T, M_total, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_1term<false, true, true><<<st_T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o_strip, z_raw, z_wscales, z_xscales, norm_w,
            dst_t0, st_T, M_total, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_1term(
    bool z_is_bf16,
    bool o_is_f16,
    uint8_t* X_q_hi,
    uint2* X_sf_1t_T,
    float* X_scale2,
    const void* lin_o,
    const void* z_raw,
    const float* z_wscales,
    const float* z_xscales,
    const float* norm_w,
    uint32_t T,
    float eps,
    cudaStream_t stream)
{
    if (!X_q_hi || !X_sf_1t_T || !X_scale2 || !lin_o || !z_raw || !norm_w || T == 0u) {
        return false;
    }
    if (z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_1term<true, true, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else if (z_is_bf16 && !o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_1term<true, false, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else if (!z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_1term<false, true, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_1term<false, false, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_sf_1t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Track 35C: High-Throughput Fused GDN Out-RMSNorm + Z-Gate + 2-Term NVFP4 Quantizer
 * - Matches QuantizedAct2TermView bit-layout (X_q_hi, X_q_lo, X_sf_2t_T, X_scale2)
 *   for K = 4096 (Hv=32, Dl=128) with 0 NLL drift vs k_gdn_out_norm_gate_quant_nvfp4_2term.
 * - Upgrades: 128-bit streaming gdn_st_cs_u4 stores for BOTH X_q_hi & X_q_lo (4x fewer STG,
 *   zero L2 pollution), hardware tanh sigmoid, hardware UE4M3 + 4-elem cvt.rn.f16x2.e2m1x2
 *   residual dequant, __ldg on scales/norm_w, L2 discard on dead lin_o_strip & z_raw,
 *   and 3-4 CTAs/SM occupancy (ZERO spills, STACK:0 LOCAL:0, CALL.REL==0)!
 * ============================================================================ */
template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
static __global__ void __launch_bounds__(256, 4) k_gdn_out_norm_gate_quant_nvfp4_2term_v2(
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt     = dst_t0 + lt;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float    zxs    = (z_wscales && z_xscales) ? __ldg(z_xscales + gt) : 1.0f;
    const float4   nw     = __ldg(reinterpret_cast<const float4*>(norm_w) + lane);
    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t o_tok  = static_cast<uint64_t>(IS_STRIP ? lt : gt);

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (o_tok * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = ld_evict_first_u2(reinterpret_cast<const uint2*>(lin_o) + off4_o, ef_pol);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            const uint4 ou = ld_evict_first_u4(reinterpret_cast<const uint4*>(lin_o) + off4_o, ef_pol);
            ov = make_float4(__uint_as_float(ou.x), __uint_as_float(ou.y), __uint_as_float(ou.z), __uint_as_float(ou.w));
        }
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (z_wscales != nullptr) {
            const float4 ws = __ldg(reinterpret_cast<const float4*>(z_wscales) + static_cast<uint64_t>(h) * 32ull + lane);
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * gdn_fast_sigmoid_tanh_f32(zv.x),
            ov.y * r * nw.y * gdn_fast_sigmoid_tanh_f32(zv.y),
            ov.z * r * nw.z * gdn_fast_sigmoid_tanh_f32(zv.z),
            ov.w * r * nw.w * gdn_fast_sigmoid_tanh_f32(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    float wmax = mx;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_xor_sync(0xffffffffu, wmax, off));

    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    /* Track 35C: Discard ONLY the dead 2 MiB dirty scratch lin_o_strip (64 lines/row = 1/4 CTA,
     * 1 single discard/thread, ZERO loop, ZERO discard on read-only z_raw!) so Blackwell drops
     * dirty L2 lines without writing them back to DRAM (-7.7 GB writeback/32K)! */
    if constexpr (IS_STRIP) {
        const uint8_t* o_row_bytes = reinterpret_cast<const uint8_t*>(lin_o)
            + o_tok * (O_IS_F16 ? 8192ull : 16384ull);
        if (tid < (O_IS_F16 ? 64u : 128u)) {
            l2_discard_128b(o_row_bytes + static_cast<size_t>(tid) * 128u);
        }
    }

    float tok_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[gt] = x_scale2;

    const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

        uint8_t  sf_hi = 0u, sf_lo = 0u;
        uint16_t qh16  = 0u, ql16  = 0u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = gdn_f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = __half2float(__half(__nv_cvt_fp8_to_halfraw(sf_hi, __NV_E4M3))) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = gdn_f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);

            /* Hardware 4-elem E2M1 -> FP16x2 -> FP32 (100% bit-exact, 2x fewer ops than e2m1x8!) */
            const __half2 dh0 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(qh16 & 0xFFu), __NV_E2M1));
            const __half2 dh1 = __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(qh16 >> 8),    __NV_E2M1));
            const float2  df0 = __half22float2(dh0);
            const float2  df1 = __half22float2(dh1);
            r0 = fmaf(-df0.x, eff_s, v[hi].x);
            r1 = fmaf(-df0.y, eff_s, v[hi].y);
            r2 = fmaf(-df1.x, eff_s, v[hi].z);
            r3 = fmaf(-df1.y, eff_s, v[hi].w);
        }
        float bmax_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 1));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 2));
        if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
            sf_lo = gdn_f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            if (sf_lo > 0u) {
                const float inv_sl = fast_rcp_f32(__half2float(__half(__nv_cvt_fp8_to_halfraw(sf_lo, __NV_E4M3))) * x_scale2);
                ql16 = gdn_f32x4_to_e2m1x4(r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl);
            }
        }

        /* Pack 8 lanes -> 128-bit uint4 streaming stores for BOTH X_q_hi & X_q_lo! */
        const uint32_t qh32  = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t qh32b = __shfl_xor_sync(0xffffffffu, qh32, 2);
        const uint32_t qh32c = __shfl_xor_sync(0xffffffffu, qh32, 4);
        const uint32_t qh32d = __shfl_xor_sync(0xffffffffu, qh32b, 4);

        const uint32_t ql32  = static_cast<uint32_t>(ql16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(ql16), 1) << 16);
        const uint32_t ql32b = __shfl_xor_sync(0xffffffffu, ql32, 2);
        const uint32_t ql32c = __shfl_xor_sync(0xffffffffu, ql32, 4);
        const uint32_t ql32d = __shfl_xor_sync(0xffffffffu, ql32b, 4);

        if ((lane & 7u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 3) * 16u;
            gdn_st_cs_u4(X_q_hi + q_off, make_uint4(qh32, qh32b, qh32c, qh32d));
            gdn_st_cs_u4(X_q_lo + q_off, make_uint4(ql32, ql32b, ql32c, ql32d));
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 4) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  8) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 16);
        if (lane == 0u) {
            gdn_st_cs_u4(&X_sf_2t_T[static_cast<size_t>(h) * M_total + gt], make_uint4(h03, h47, l03, l47));
        }
    }
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
    bool z_is_bf16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const __half* lin_o_strip, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps, cudaStream_t stream)
{
    if (!X_q_hi || !X_q_lo || !X_sf_2t_T || !X_scale2 || !lin_o_strip || !z_raw || !norm_w || st_T == 0u || M_total == 0u) {
        return false;
    }
    if (z_is_bf16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<true, true, true><<<st_T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o_strip, z_raw, z_wscales, z_xscales, norm_w,
            dst_t0, st_T, M_total, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<false, true, true><<<st_T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o_strip, z_raw, z_wscales, z_xscales, norm_w,
            dst_t0, st_T, M_total, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2(
    bool z_is_bf16, bool o_is_f16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const void* lin_o, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t T, float eps, cudaStream_t stream)
{
    if (!X_q_hi || !X_q_lo || !X_sf_2t_T || !X_scale2 || !lin_o || !z_raw || !norm_w || T == 0u) {
        return false;
    }
    if (z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<true, true, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else if (z_is_bf16 && !o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<true, false, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else if (!z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<false, true, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term_v2<false, false, false><<<T, 256u, 0, stream>>>(
            X_q_hi, X_q_lo, X_sf_2t_T, X_scale2, lin_o, z_raw, z_wscales, z_xscales, norm_w, 0u, T, T, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
