/*
 * GDN (Gated DeltaNet Linear Attention) & PLE (Per-Layer N-gram Embedding) Kernels.
 */
#include "qwen4_common.cuh"
#include <mutex>

namespace qwen4 {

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

/* Single-token on-GPU PLE N-gram hash + 16-row BF16/FP8 gather (CUDA Graph safe, ZERO local spills!) */
template <bool IS_FP8 = false>
static __global__ void ple_hash_gather_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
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
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            ple_emb[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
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

template <bool IS_FP8 = false>
static __global__ void ple_gather_batch_kernel(
    float* __restrict__ ple_emb,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
    const uint64_t* __restrict__ row_ids,
    uint32_t T, uint32_t n_heads, uint32_t row_dim)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t E = n_heads * row_dim;
    for (uint32_t i = threadIdx.x; i < E; i += blockDim.x) {
        const uint32_t h = i / row_dim;
        const uint32_t c = i % row_dim;
        const uint64_t r = row_ids[(uint64_t)t * n_heads + h];
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            ple_emb[(uint64_t)t * E + i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else {
            ple_emb[(uint64_t)t * E + i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

static __global__ void ple_gate_kernel(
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

    float sk = 0.0f, sq = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float kv = key[base + i];
        const float qv = R[base + i];
        sk += kv * kv;
        sq += qv * qv;
    }
    const float ik = rsqrtf(block_sum(sk, red) / (float)E + eps);
    const float iq = rsqrtf(block_sum(sq, red) / (float)E + eps);

    float dot = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        dot += (key[base + i] * ik * gk[s * E + i]) * (R[base + i] * iq * gq[s * E + i]);
    }
    const float a = block_sum(dot, red) * rsqrtf((float)E);
    const float mag = sqrtf(fmaxf(fabsf(a), 1e-6f));
    const float gate = dev_sigmoid(a > 0.0f ? mag : (a < 0.0f ? -mag : 0.0f));

    float ss = 0.0f;
    for (uint32_t i = tid; i < E; i += blockDim.x) {
        const float v = gate * val[(uint64_t)t * E + i];
        gated[base + i] = v;
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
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

/* Multi-session PLE hash + gather (1 CTA per session b, independent ple_prev[b], ZERO spills!) */
template <bool IS_FP8 = false>
static __global__ void ple_hash_gather_batch_decode_kernel(
    float* __restrict__ ple_emb,
    int32_t* __restrict__ ple_prev_all,
    const void* __restrict__ ple_table,
    const __half* __restrict__ ple_scales,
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
        if constexpr (IS_FP8) {
            const float sc = __half2float(ple_scales[r]);
            dst[i] = e4m3_to_f32(((const uint8_t*)ple_table)[r * row_dim + c]) * sc;
        } else {
            dst[i] = __bfloat162float(((const __nv_bfloat16*)ple_table)[r * row_dim + c]);
        }
    }
}

/* Multi-session dilated PLE conv (1 token per session b = blockIdx.y, independent history[b], 0 spills!) */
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
template <bool IN_IS_BF16>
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
    const float ws = w_scales[c];

    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[ti]);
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
template <bool IN_IS_BF16>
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
    const float4 ws  = __ldg((const float4*)(w_scales + c0));

    auto load_in4 = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        const float xs = __ldg(x_scales + ti);
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = ((const uint2*)in_raw)[p4];
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = ((const float4*)in_raw)[p4];
        }
        return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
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
template <bool IN_IS_BF16>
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
    const float4 ws  = __ldg((const float4*)(w_scales + c0));
    const uint64_t ef_pol = l2_evict_first_policy();

    auto load_in4 = [&](uint32_t ti) -> float4 {
        const uint64_t p4 = ((uint64_t)ti * C + c0) >> 2;
        const float xs = __ldg(x_scales_seq + ti);
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = __ldg(((const uint2*)in_raw_seq) + p4);
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = __ldg(((const uint4*)in_raw_seq) + p4);
            r = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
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
        xs_out = __ldg(x_scales_seq + ti);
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
        return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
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
        const uint64_t op4 = ((uint64_t)lt * C + c0) >> 2;
        ((uint2*)out_f16_strip)[op4] = make_uint2(pack_f16x2_clamped(y0, y1), pack_f16x2_clamped(y2, y3));
    }
}

/* Safe for ANY T_seq >= 1 (handles T_seq == 1 or 2 by shifting prior history!) */
template <bool IN_IS_BF16>
static __global__ void gdn_conv_update_hist_k4_scaled_any_kernel(
    float* __restrict__ history,
    const void* __restrict__ in_raw_seq,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales_seq,
    uint32_t T_seq, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C || T_seq == 0u) return;
    const float ws = w_scales[c];
    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw_seq)[p])
                                     : ((const float*)in_raw_seq)[p];
        return raw * (ws * x_scales_seq[ti]);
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

template <bool IN_IS_BF16>
static __global__ void gdn_conv_update_hist_k4_scaled_kernel(
    float* __restrict__ history,
    const void* __restrict__ in_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t T, uint32_t C)
{
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= C) return;
    const float ws = w_scales[c];
    auto load_in = [&](uint32_t ti) -> float {
        const uint64_t p = (uint64_t)ti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[ti]);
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
template <bool IN_IS_BF16>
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
    const float4 ws  = __ldg((const float4*)(w_scales + c0));

    auto load_in4 = [&](uint32_t local_ti) -> float4 {
        const uint32_t gti = t_base + local_ti;
        const uint64_t p4 = ((uint64_t)gti * C + c0) >> 2;
        const float xs = __ldg(x_scales + gti);
        float4 r;
        if constexpr (IN_IS_BF16) {
            const uint2 b = ((const uint2*)in_raw)[p4];
            r = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            r = ((const float4*)in_raw)[p4];
        }
        return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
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

template <bool IN_IS_BF16>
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
    const float ws = w_scales[c];

    auto load_in = [&](uint32_t local_ti) -> float {
        const uint32_t gti = t_base + local_ti;
        const uint64_t p = (uint64_t)gti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[gti]);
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
template <bool IN_IS_BF16>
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
    const float ws = w_scales[c];

    auto load_in = [&](uint32_t local_ti) -> float {
        const uint32_t gti = seq.tok_offset + local_ti;
        const uint64_t p = (uint64_t)gti * C + c;
        const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw)[p])
                                     : ((const float*)in_raw)[p];
        return raw * (ws * x_scales[gti]);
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

    const float4 tw0 = *(const float4*)(conv_w + (uint64_t)(c0 + 0u) * 4u);
    const float4 tw1 = *(const float4*)(conv_w + (uint64_t)(c0 + 1u) * 4u);
    const float4 tw2 = *(const float4*)(conv_w + (uint64_t)(c0 + 2u) * 4u);
    const float4 tw3 = *(const float4*)(conv_w + (uint64_t)(c0 + 3u) * 4u);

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

/* Stage 2 (FP16 QKV + ldmatrix.x4/.x2/.trans + coalesced uint4 out_f16 + precomputed expG):
 * Grid = (4, Hv), Block = 128 (4 warps). ZERO spills! */
static __global__ void __launch_bounds__(128, 3) gdn_wy_recurrence_tc_f16_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ state,
    const __half* __restrict__ qkv_f16,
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

    __shared__ union {
        struct {
            alignas(16) __half s_S[32][136];   /* 8.7 KiB */
            alignas(16) __half s_mat[32][136]; /* 8.7 KiB (W, Q, and un-transposed K!) */
        } m;
        alignas(16) float s_st[32][128];       /* 16.38 KiB <= 17.41 KiB: coalesced float4 state DMA! */
    } u_sm;
    __shared__ alignas(16) __half s_U[32][40]; /* 2.5 KiB */
    __shared__ alignas(16) __half s_A[32][40]; /* 2.5 KiB (U0_in, QK_dec, and coalesced out_f16!) */
    __shared__ float s_G[32];
    __shared__ float s_expG[32];
    __shared__ float s_expGend[32];
    __shared__ __half2 s_expGend_h2[16];

    const uint32_t lv_a = warp * 8u + tid4 * 2u;
    const uint32_t lv_b = lv_a + 1u;
    const uint32_t u_r  = tid >> 2;
    const uint32_t u_c8 = (tid & 3u) * 8u;

    /* Coalesced 128-bit float4 load of state[h, v0..v0+31, 0..127] via SMEM (replaces 32 strided LDG.32!) */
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

    for (uint32_t c = 0u; c < num_chunks; ++c) {
        const uint32_t t0 = c * 32u;
        const uint32_t valid = min(32u, T - t0);
        const uint64_t ch_off = ((uint64_t)c * Hv + h) * (32ull * 128ull);
        const __half* W_in  = d_W  + ch_off;
        const __half* U0_in = d_U0 + ch_off;
        const __half* qk_in = d_QK_dec + ((uint64_t)c * Hv + h) * 1024ull;

        /* 1. Async DMA U0_in + W_in overlapped with FP32->FP16 s_S + G/expG! */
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
            const float g = d_G[((uint64_t)c * Hv + h) * 32ull + tid];
            s_G[tid] = g;
            s_expG[tid] = expf(g);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* 2. Compute U = U0 - W @ S^T via hardware ldmatrix ping-pong across ks=0..7 */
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

        /* 3. Async DMA Q -> s_mat and QK_dec -> s_A + pack s_expGend_h2! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t r  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((r < valid) ? r : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.m.s_mat[r][k8 * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)kh * 128u + k8 * 8u, (r < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_ca_16(&s_A[u_r][u_c8], qk_in + u_r * 32u + u_c8, 16);
        sparkles::sm121::cp_async_commit();
        if (tid < 16u) {
            s_expGend_h2[tid] = __floats2half2_rn(s_expGend[tid * 2u], s_expGend[tid * 2u + 1u]);
        }
        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        /* Phase 3(a): Inter-chunk Q @ S^T via ldmatrix ping-pong -> frees s_mat & s_S! */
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

        /* Async DMA K -> s_mat overlapped with Phase 3(b) QK_dec @ U^T + O staging (into dead s_S) + state decay + s_U scaling! */
        for (uint32_t idx = tid; idx < 32u * 16u; idx += 128u) {
            const uint32_t j  = idx >> 4;
            const uint32_t k8 = idx & 15u;
            const uint32_t t  = t0 + ((j < valid) ? j : 0u);
            sparkles::sm121::cp_async_ca_16(&u_sm.m.s_mat[j][k8 * 8u],
                qkv_f16 + (uint64_t)t * C + (uint64_t)(Hk + kh) * 128u + k8 * 8u, (j < valid) ? 16 : 0);
        }
        sparkles::sm121::cp_async_commit();

        /* Phase 3(b): Intra-chunk O += QK_dec @ U^T (overlapped with K DMA; s_U loaded once!) */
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
        /* s_U rows [warp*8 .. warp*8+7] are strictly warp-private between Phase 3(b) and scaling! */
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

        /* Coalesced 64-byte uint4 burst store to out_f16 from dead s_S (4 consecutive threads = 64B/row!) */
        if (u_r < valid) {
            *(uint4*)(out_f16 + ((uint64_t)(t0 + u_r) * Hv + h) * 128ull + v0 + u_c8) = *(const uint4*)&u_sm.m.s_S[u_r][u_c8];
        }

        /* 4. Update FP32 State S = exp(G_end) * S + K^T @ (exp(G_end - G) * U):
         * Hoist both s_U ldmatrix.x2 once (16 -> 2!) + ping-pong K ldmatrix.x4.trans across ks=0..7! */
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

    /* Coalesced 128-bit float4 store of state[h, v0..v0+31, 0..127] via SMEM! */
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

/* Fused multi-session GDN conv1d(K=4) + SiLU + Q/K L2-norm + ga/gb decay/beta prep for batch decode (Dl=128).
 * Grid = (2*Hk + Hv, B), Block = 32 (1 warp per 128-dim head, coalesced float4). Eliminates 30 launches/step! */
static __global__ void __launch_bounds__(32) gdn_conv_silu_prep_batch_decode_kernel(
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
    const uint32_t head = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t lane = threadIdx.x;
    if (b >= B) return;

    const uint32_t C    = (2u * Hk + Hv) * 128u;
    const uint32_t c0   = head * 128u + lane * 4u;
    const uint32_t slot = bctrl ? bctrl->slot_ids[b] : b;
    float* history      = history_all + (uint64_t)slot * hist_stride;

    const float4 tw0 = *(const float4*)(conv_w + (uint64_t)(c0 + 0u) * 4u);
    const float4 tw1 = *(const float4*)(conv_w + (uint64_t)(c0 + 1u) * 4u);
    const float4 tw2 = *(const float4*)(conv_w + (uint64_t)(c0 + 2u) * 4u);
    const float4 tw3 = *(const float4*)(conv_w + (uint64_t)(c0 + 3u) * 4u);

    const float4 h0 = *(const float4*)(history + 0ull * C + c0);
    const float4 h1 = *(const float4*)(history + 1ull * C + c0);
    const float4 h2 = *(const float4*)(history + 2ull * C + c0);

    const uint64_t p = (uint64_t)b * C + c0;
    const float4 raw = *(const float4*)(qkv + p);

    float y0 = dev_silu(fmaf(tw0.w, raw.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
    float y1 = dev_silu(fmaf(tw1.w, raw.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
    float y2 = dev_silu(fmaf(tw2.w, raw.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
    float y3 = dev_silu(fmaf(tw3.w, raw.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));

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
            ga[ap] = expf(neg_exp_A[j] * dev_softplus(ga[ap] + dt_bias[j]));
            gb[ap] = dev_sigmoid(gb[ap]);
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

void launch_ple_hash_gather_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const DecodeControl* ctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream)
{
    if (is_fp8) {
        ple_hash_gather_decode_kernel<true><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else {
        ple_hash_gather_decode_kernel<false><<<1, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, nullptr, ctrl,
            multipliers, head_offsets, head_vocabs, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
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
    if (is_fp8) {
        ple_gather_batch_kernel<true><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, ple_scales, d_row_ids, T, n_heads, row_dim);
    } else {
        ple_gather_batch_kernel<false><<<T, 256, 0, stream>>>(
            ple_emb, ple_table, nullptr, d_row_ids, T, n_heads, row_dim);
    }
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

void launch_ple_hash_gather_batch_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const BatchDecodeControl* bctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t prev_stride, uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream)
{
    if (is_fp8) {
        ple_hash_gather_batch_decode_kernel<true><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, ple_scales, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    } else {
        ple_hash_gather_batch_decode_kernel<false><<<B, 256, 0, stream>>>(
            ple_emb, ple_prev, ple_table, nullptr, bctrl,
            multipliers, head_offsets, head_vocabs, B, prev_stride, ngram_size, heads_per_ngram, row_dim, ple_eos_id);
    }
}

void launch_ple_conv_batch_decode(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist,
    const float* conv1d_w, uint32_t B, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation,
    uint64_t hist_stride, cudaStream_t stream, const BatchDecodeControl* bctrl)
{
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
    if (raw_is_bf16) {
        gdn_conv_silu_prefill_k4_scaled_kernel<true><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
            dst_qkv, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, conv_dim);
        gdn_conv_update_hist_k4_scaled_kernel<true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
            lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
    } else {
        gdn_conv_silu_prefill_k4_scaled_kernel<false><<<dim3((conv_dim + 255u) / 256u, (T + 31u) / 32u), 256, 0, stream>>>(
            dst_qkv, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, conv_dim);
        gdn_conv_update_hist_k4_scaled_kernel<false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
            lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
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
    if (raw_is_bf16) {
        gdn_conv_silu_prep_f16_scaled_kernel<true><<<grid, 128, 0, stream>>>(
            dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, Hk, Hv);
        gdn_conv_update_hist_k4_scaled_kernel<true><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
            lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
    } else {
        gdn_conv_silu_prep_f16_scaled_kernel<false><<<grid, 128, 0, stream>>>(
            dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist, conv1d_w, T, Hk, Hv);
        gdn_conv_update_hist_k4_scaled_kernel<false><<<(conv_dim + 255u) / 256u, 256, 0, stream>>>(
            lin_hist, raw_qkv, w_scales, x_scales, T, conv_dim);
    }
}

void launch_gdn_conv_silu_prep_f16_scaled_strip(
    bool raw_is_bf16, __half* dst_qkv_f16_strip, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq, const float* lin_hist, const float* conv1d_w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv, cudaStream_t stream)
{
    if (st_T == 0u) return;
    const uint32_t n_heads = 2u * Hk + Hv;
    const dim3 grid((n_heads + 3u) / 4u, (st_T + 63u) / 64u);
    if (raw_is_bf16) {
        gdn_conv_silu_prep_f16_scaled_strip_kernel<true><<<grid, 128, 0, stream>>>(
            dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
    } else {
        gdn_conv_silu_prep_f16_scaled_strip_kernel<false><<<grid, 128, 0, stream>>>(
            dst_qkv_f16_strip, raw_qkv_seq, w_scales, x_scales_seq, lin_hist, conv1d_w, t_strip, st_T, Hk, Hv);
    }
}

void launch_gdn_conv_update_hist_k4_scaled_any(
    bool raw_is_bf16, float* lin_hist, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq,
    uint32_t T_seq, uint32_t conv_dim, cudaStream_t stream)
{
    if (T_seq == 0u) return;
    const uint32_t grid = (conv_dim + 255u) / 256u;
    if (raw_is_bf16) {
        gdn_conv_update_hist_k4_scaled_any_kernel<true><<<grid, 256, 0, stream>>>(
            lin_hist, raw_qkv_seq, w_scales, x_scales_seq, T_seq, conv_dim);
    } else {
        gdn_conv_update_hist_k4_scaled_any_kernel<false><<<grid, 256, 0, stream>>>(
            lin_hist, raw_qkv_seq, w_scales, x_scales_seq, T_seq, conv_dim);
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
    if (raw_is_bf16) {
        gdn_conv_silu_prep_f16_scaled_ragged_kernel<true><<<grid, 128, 0, stream>>>(
            dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
        gdn_conv_update_hist_k4_scaled_ragged_kernel<true><<<hgrid, 256, 0, stream>>>(
            lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
    } else {
        gdn_conv_silu_prep_f16_scaled_ragged_kernel<false><<<grid, 128, 0, stream>>>(
            dst_qkv_f16, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, Hk, Hv, hist_stride);
        gdn_conv_update_hist_k4_scaled_ragged_kernel<false><<<hgrid, 256, 0, stream>>>(
            lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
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
    if (raw_is_bf16) {
        gdn_conv_silu_prefill_k4_scaled_ragged_kernel<true><<<grid, 256, 0, stream>>>(
            dst_qkv, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
        gdn_conv_update_hist_k4_scaled_ragged_kernel<true><<<hgrid, 256, 0, stream>>>(
            lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
    } else {
        gdn_conv_silu_prefill_k4_scaled_ragged_kernel<false><<<grid, 256, 0, stream>>>(
            dst_qkv, raw_qkv, w_scales, x_scales, lin_hist_all, conv1d_w, d_plan, conv_dim, hist_stride);
        gdn_conv_update_hist_k4_scaled_ragged_kernel<false><<<hgrid, 256, 0, stream>>>(
            lin_hist_all, raw_qkv, w_scales, x_scales, d_plan, conv_dim, hist_stride);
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
    gdn_conv_silu_prep_batch_decode_kernel<<<dim3(n_heads, B), 32, 0, stream>>>(
        qkv, lin_hist, conv1d_w, ga, gb, neg_exp_A_log, dt_bias, bctrl, B, Hk, Hv, hist_stride);
}

void launch_gdn_prep(
    float* qkv, float* ga, float* gb,
    const float* neg_exp_A_log, const float* dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    float* rec_k, float* rec_decay, cudaStream_t stream)
{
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
    gdn_wy_shared_gram_f16_kernel<<<dim3(wy_chunks, Hk), 128, 0, stream>>>(d_gram, qkv_f16, T, Hk, Hv);
    gdn_wy_prep_wu_f16_kernel<<<dim3(wy_chunks, Hv), 128, 0, stream>>>(
        d_W, d_U0, d_QK_dec, d_G, d_gram, qkv_f16, ga_raw, gb_raw, neg_exp_A, dt_bias, T, Hk, Hv, vhead_tiled);
    gdn_wy_recurrence_tc_f16_kernel<<<dim3(4u, Hv), 128, 0, stream>>>(
        d_lin_o_f16, lin_state, qkv_f16, d_W, d_U0, d_QK_dec, d_G, T, Hk, Hv, vhead_tiled);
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
    gdn_out_norm_gate_kernel<<<dim3(Hv, T), 32, 0, stream>>>(lin_o, z, norm_w, Hv, Dl, eps);
}

bool launch_gdn_commit_recovery(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const uint32_t* d_n_acc, uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    cudaStream_t stream, bool state_bf16)
{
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

template <bool IN_IS_BF16>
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
        ws  = __ldg((const float4*)(w_scales + c0));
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
        xs_out = __ldg(x_scales_seq + ti);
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
        return make_float4(r.x * (ws.x * xs), r.y * (ws.y * xs), r.z * (ws.z * xs), r.w * (ws.w * xs));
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
                    float y0 = fast_silu_f32(fmaf(tw0.w, cur.x, fmaf(tw0.z, h2.x, fmaf(tw0.y, h1.x, tw0.x * h0.x))));
                    float y1 = fast_silu_f32(fmaf(tw1.w, cur.y, fmaf(tw1.z, h2.y, fmaf(tw1.y, h1.y, tw1.x * h0.y))));
                    float y2 = fast_silu_f32(fmaf(tw2.w, cur.z, fmaf(tw2.z, h2.z, fmaf(tw2.y, h1.z, tw2.x * h0.z))));
                    float y3 = fast_silu_f32(fmaf(tw3.w, cur.w, fmaf(tw3.z, h2.w, fmaf(tw3.y, h1.w, tw3.x * h0.w))));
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
                bt = fast_sigmoid_f32(b_raw[p]);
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

        /* 3c. Combine 16x16 -> 32x32 */
        {
            float m0 = 0.0f, m1 = 0.0f;
            const uint32_t r   = tid >> 4;
            const uint32_t col = tid & 15u;
            if (tid < 128u) {
                m0 = sm.u.s123.s_A[16u + r][col];
                m1 = sm.u.s123.s_A[24u + r][col];
                for (uint32_t k = col + 1u; k < 16u; ++k) {
                    const float tkc = sm.u.s123.u_tq.s_T[k][col];
                    m0 = fmaf(sm.u.s123.s_A[16u + r][k], tkc, m0);
                    m1 = fmaf(sm.u.s123.s_A[24u + r][k], tkc, m1);
                }
            }
            __syncthreads();
            if (tid < 128u) {
                sm.u.s123.s_A[16u + r][col] = m0;
                sm.u.s123.s_A[24u + r][col] = m1;
            }
            __syncthreads();
            if (tid < 128u) {
                float t0_v = sm.u.s123.s_A[16u + r][col];
                for (uint32_t k = 0u; k < r; ++k) {
                    t0_v = fmaf(sm.u.s123.u_tq.s_T[16u + r][16u + k], sm.u.s123.s_A[16u + k][col], t0_v);
                }
                float t1_v = sm.u.s123.s_A[24u + r][col];
                for (uint32_t k = 0u; k < r + 8u; ++k) {
                    t1_v = fmaf(sm.u.s123.u_tq.s_T[24u + r][16u + k], sm.u.s123.s_A[16u + k][col], t1_v);
                }
                sm.u.s123.u_tq.s_T[16u + r][col] = -t0_v;
                sm.u.s123.u_tq.s_T[24u + r][col] = -t1_v;
            }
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

template <bool IN_IS_BF16>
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
        dev_gdn_wy_prep_ring_f16<IN_IS_BF16>(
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
template <bool IN_IS_BF16>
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
        const float ws = w_scales[c];
        auto load_in = [&](uint32_t ti) -> float {
            const uint64_t p = (uint64_t)ti * C + c;
            const float raw = IN_IS_BF16 ? __bfloat162float(((const __nv_bfloat16*)in_raw_seq)[p])
                                         : ((const float*)in_raw_seq)[p];
            return raw * (ws * x_scales_seq[ti]);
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
    if (T < 128u || Hk != 16u || Hv != 32u || !d_lin_o_f16 || !wy_state || !lin_hist ||
        !raw_qkv_seq || !qkv_w_scales || !x_scales_seq || !conv1d_w ||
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
            int num_sms = 0, occ_bf16 = 0, occ_f32 = 0;
            bool ok = (cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess);
            cudaFuncSetAttribute(k_gdn_wy_ring_f16<true>,  cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            cudaFuncSetAttribute(k_gdn_wy_ring_f16<false>, cudaFuncAttributePreferredSharedMemoryCarveout, cudaSharedmemCarveoutMaxShared);
            ok = ok && (cudaFuncSetAttribute(k_gdn_wy_ring_f16<true>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaFuncSetAttribute(k_gdn_wy_ring_f16<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_bf16, k_gdn_wy_ring_f16<true>,  256, GDN_RING_SMEM_BYTES) == cudaSuccess);
            ok = ok && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ_f32,  k_gdn_wy_ring_f16<false>, 256, GDN_RING_SMEM_BYTES) == cudaSuccess);
            const int min_occ = (occ_bf16 < occ_f32) ? occ_bf16 : occ_f32;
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
        k_gdn_wy_ring_f16<true><<<dim3(3u, Hv), 256u, GDN_RING_SMEM_BYTES, stream>>>(
            d_lin_o_f16, wy_state, raw_qkv_seq, qkv_w_scales, x_scales_seq, lin_hist, conv1d_w,
            ga_raw, gb_raw, neg_exp_A, dt_bias,
            d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
            T, total_chunks, Hk, Hv, vhead_tiled);
        k_gdn_ring_finish_hist_and_discard<true><<<fin_blocks, 256u, 0, stream>>>(
            lin_hist, raw_qkv_seq, qkv_w_scales, x_scales_seq,
            d_ring_flags, Hv * 8u, d_ring_scratch, discard_lines, T, conv_dim);
    } else {
        k_gdn_wy_ring_f16<false><<<dim3(3u, Hv), 256u, GDN_RING_SMEM_BYTES, stream>>>(
            d_lin_o_f16, wy_state, raw_qkv_seq, qkv_w_scales, x_scales_seq, lin_hist, conv1d_w,
            ga_raw, gb_raw, neg_exp_A, dt_bias,
            d_Q, d_K, d_W, d_U0, d_QK_dec, d_G, d_ready, d_done,
            T, total_chunks, Hk, Hv, vhead_tiled);
        k_gdn_ring_finish_hist_and_discard<false><<<fin_blocks, 256u, 0, stream>>>(
            lin_hist, raw_qkv_seq, qkv_w_scales, x_scales_seq,
            d_ring_flags, Hv * 8u, d_ring_scratch, discard_lines, T, conv_dim);
    }
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
