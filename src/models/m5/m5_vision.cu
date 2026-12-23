/*
 * Wave 3 / Sprint 5 Track 5C: Accelerated SM121 CUDA Pixtral Vision Encoder +
 * Mistral3 Spatial Merger for Mistral 5 Nano & Mistral 5 Flash.
 *
 * Implements:
 *   - Offset-sorted multi-threaded pinned-staging vision weight loader (< 0.5s)
 *   - Real `--vision-fp8` on-load GPU MXFP8 quantization (E4M3 + UE8M0 block-32,
 *     saving ~1.46 GiB VRAM while keeping norms, patch_conv, and biases in BF16)
 *   - Persistent high-water-mark GPU scratch arena (0 per-image cudaMalloc/cudaFree)
 *   - cuBLASLt Tensor Core ViT projections (CUDA_R_16BF, CUBLAS_COMPUTE_32F) with
 *     fast vectorized MXFP8/FP8 -> BF16 on-the-fly staging and beta=1 residual fusion
 *   - SM121 HMMA.16816 Tensor Core tiled online-softmax bidirectional FlashAttention
 *     (HD=32/64/128, cp.async uint4 KV tiles, 0 races, STACK:0 LOCAL:0, CALL.REL == 0)
 *   - GPU LRU VisionEmbedCache keyed by content_hash
 */

#include "core/sm121_primitives.cuh"
#include "m5_common.cuh"
#include "m5_vision.h"
#include "m5_kernels.h"
#include "m5_safetensors.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <float.h>
#include <list>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

using namespace sparkles::m5;

namespace {

struct VisLtAlgoKey {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t ld_out;
    bool operator==(const VisLtAlgoKey& o) const {
        return m == o.m && n == o.n && k == o.k && ld_out == o.ld_out;
    }
};

struct VisLtAlgoKeyHash {
    size_t operator()(const VisLtAlgoKey& k) const {
        size_t h = (size_t)k.m * 2654435761u;
        h ^= (size_t)k.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.ld_out * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

static inline size_t vis_align_up(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

static inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
}

/* ============================================================================
 * SM121 Device Helpers (zero CALL.REL, zero STACK/LOCAL)
 * ============================================================================ */

__device__ __forceinline__ uint32_t vis_mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t vis_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

__device__ __forceinline__ void vis_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ void vis_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(smem_addr));
}

__device__ __forceinline__ float vis_fast_tanh_f32(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

/* ============================================================================
 * 1. MXFP8 On-Load Quantization & On-the-Fly Dequantization Kernels
 * ============================================================================ */

/* Quantize BF16 [rows, cols] -> MXFP8 E4M3 [rows, cols] + UE8M0 block-32 [rows, cols/32].
 * Exact power-of-2 ceiling scale ceil(log2(amax / 448.0f)) + 127 (zero CALL.REL). */
__global__ void __launch_bounds__(256) k_vis_quantize_bf16_to_mxfp8(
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

/* Vectorized MXFP8 (E4M3 + UE8M0 block-32) -> BF16 staging: 1 thread = 16 elements. */
__global__ void __launch_bounds__(256) k_vis_mxfp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ scale_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r     = row_off + lr;
    const uint32_t n_blk = cols >> 5;
    const uint64_t vid   = (uint64_t)lr * vec16_per_row + c16;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = sparkles::sm121::ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);
    const uint32_t sc   = vis_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk + (c16 >> 1)]);

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    sparkles::sm121::e4m3x4_to_bf16x2x2_sm121(q16.x, b0, b1);
    sparkles::sm121::e4m3x4_to_bf16x2x2_sm121(q16.y, b2, b3);
    sparkles::sm121::e4m3x4_to_bf16x2x2_sm121(q16.z, b4, b5);
    sparkles::sm121::e4m3x4_to_bf16x2x2_sm121(q16.w, b6, b7);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(
        vis_mul_bf16x2_sm121(b0, sc), vis_mul_bf16x2_sm121(b1, sc),
        vis_mul_bf16x2_sm121(b2, sc), vis_mul_bf16x2_sm121(b3, sc));
    dst_u4[1] = make_uint4(
        vis_mul_bf16x2_sm121(b4, sc), vis_mul_bf16x2_sm121(b5, sc),
        vis_mul_bf16x2_sm121(b6, sc), vis_mul_bf16x2_sm121(b7, sc));
}

/* Vectorized native FP8 (TENSOR / CHANNEL / BLOCK128) -> BF16 staging: 1 thread = 16 elements. */
template <M5WeightFormat FMT>
__global__ void __launch_bounds__(256) k_vis_fp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    float sc = 1.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c16 >> 3)];
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = sparkles::sm121::ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);

    const float4 f0 = sparkles::sm121::e4m3x4_to_f32x4(q16.x);
    const float4 f1 = sparkles::sm121::e4m3x4_to_f32x4(q16.y);
    const float4 f2 = sparkles::sm121::e4m3x4_to_f32x4(q16.z);
    const float4 f3 = sparkles::sm121::e4m3x4_to_f32x4(q16.w);

    const uint2 o0 = sparkles::sm121::pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1 = sparkles::sm121::pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2 = sparkles::sm121::pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3 = sparkles::sm121::pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

/* ============================================================================
 * 2. Patch Cast, QKV Split, 2D Axial RoPE, SwiGLU, Spatial Merge, GELU
 * ============================================================================ */

/* Convert host-uploaded float32 patches [N, patch_dim] -> BF16 [N, patch_dim_pad] (zero-padded). */
__global__ void __launch_bounds__(256) f32_to_bf16_pad_kernel(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t patch_dim, uint32_t patch_dim_pad)
{
    const uint32_t n = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N || c >= patch_dim_pad) return;
    dst[(size_t)n * patch_dim_pad + c] =
        (c < patch_dim) ? __float2bfloat16(src[(size_t)n * patch_dim + c]) : __float2bfloat16(0.0f);
}

__global__ void __launch_bounds__(256) split_qkv_vision_vec8_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t N, uint32_t V)
{
    const uint32_t v8  = V >> 3;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t   = blockIdx.y;
    if (t >= N || idx >= 3u * v8) return;

    const uint4* qkv_u4 = reinterpret_cast<const uint4*>(qkv);
    const uint4  val    = qkv_u4[(size_t)t * (3u * v8) + idx];
    if (idx < v8) {
        reinterpret_cast<uint4*>(q)[(size_t)t * v8 + idx] = val;
    } else if (idx < 2u * v8) {
        reinterpret_cast<uint4*>(k)[(size_t)t * v8 + (idx - v8)] = val;
    } else {
        reinterpret_cast<uint4*>(v)[(size_t)t * v8 + (idx - 2u * v8)] = val;
    }
}

__global__ void __launch_bounds__(256) split_qkv_vision_scalar_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t N, uint32_t V)
{
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t   = blockIdx.y;
    if (t >= N || idx >= 3u * V) return;
    const __nv_bfloat16 val = qkv[(size_t)t * (3u * V) + idx];
    if (idx < V)            q[(size_t)t * V + idx] = val;
    else if (idx < 2u * V)  k[(size_t)t * V + (idx - V)] = val;
    else                    v[(size_t)t * V + (idx - 2u * V)] = val;
}

/* Pixtral 2D Axial RoPE:
 * For head_dim D, freqs_h uses inv_freq[0, 2, 4, ...], freqs_w uses inv_freq[1, 3, 5, ...].
 * First D/4 pairs rotate by py * freqs_h, next D/4 pairs rotate by px * freqs_w.
 * Mistral-native wq/wk weights use interleaved complex pairs (2*j, 2*j+1);
 * HF-converted q_proj/k_proj weights use half-split pairs (j, j+D/2). */
__global__ void pixtral_2d_rope_kernel(
    __nv_bfloat16* __restrict__ q, /* [N, H, D] */
    __nv_bfloat16* __restrict__ k, /* [N, H, D] */
    uint32_t gh, uint32_t gw,
    uint32_t n_heads, uint32_t D, float theta, bool interleaved)
{
    const uint32_t p    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t N    = gh * gw;
    const uint32_t half = D >> 1;
    const uint32_t j    = threadIdx.x;
    if (p >= N || h >= n_heads || j >= half) return;

    const uint32_t py  = p / gw;
    const uint32_t px  = p % gw;
    const uint32_t qtr = half >> 1;

    const float log_theta = __logf(theta);
    const float inv_D     = sparkles::sm121::fast_rcp_f32((float)D);
    float angle = 0.0f;
    if (j < qtr) {
        const float exp_arg = (float)(4u * j) * inv_D;
        angle = (float)py * __expf(-exp_arg * log_theta);
    } else {
        const uint32_t jw   = j - qtr;
        const float exp_arg = (float)(4u * jw + 2u) * inv_D;
        angle = (float)px * __expf(-exp_arg * log_theta);
    }
    float s = 0.0f, c = 1.0f;
    __sincosf(angle, &s, &c);

    const size_t   base = ((size_t)p * n_heads + h) * D;
    const uint32_t i0   = interleaved ? (2u * j)      : j;
    const uint32_t i1   = interleaved ? (2u * j + 1u) : (j + half);

    const float q0 = __bfloat162float(q[base + i0]);
    const float q1 = __bfloat162float(q[base + i1]);
    q[base + i0] = __float2bfloat16(q0 * c - q1 * s);
    q[base + i1] = __float2bfloat16(q1 * c + q0 * s);

    const float k0 = __bfloat162float(k[base + i0]);
    const float k1 = __bfloat162float(k[base + i1]);
    k[base + i0] = __float2bfloat16(k0 * c - k1 * s);
    k[base + i1] = __float2bfloat16(k1 * c + k0 * s);
}

/* ============================================================================
 * 3. SM121 HMMA.16816 Tensor Core Tiled Bidirectional FlashAttention-2
 *
 * Layout: Q, K, V, Out are all [N, n_heads, HD] BF16 (zero transpose overhead!).
 * BR = 64 (4 warps x 16 Q rows/warp, 128 threads/CTA).
 * BC = 32 (HD=32, 128) or 64 (HD=64).
 * SMEM stride = HD + 8 BF16 -> 16B aligned for cp.async.cg.16 & 0-way bank conflicts.
 * Software-pipelined cp.async overlaps sV[t] with QK^T and sK[t+1] with PV.
 * Zero register spills (STACK:0 LOCAL:0), 0 racecheck hazards, 0 CALL.REL.
 * ============================================================================ */

template <uint32_t HD, uint32_t BC>
__global__ void __launch_bounds__(128, 2) pixtral_bidir_attn_mma_kernel(
    const __nv_bfloat16* __restrict__ Q,   /* [N, n_heads, HD] */
    const __nv_bfloat16* __restrict__ K,   /* [N, n_heads, HD] */
    const __nv_bfloat16* __restrict__ V,   /* [N, n_heads, HD] */
    __nv_bfloat16* __restrict__ Out,       /* [N, n_heads, HD] */
    uint32_t N,
    uint32_t n_heads,
    float scale_log2e)
{
    constexpr uint32_t BR         = 64u;
    constexpr uint32_t STRIDE     = HD + 8u; /* +16B -> 0-way bank conflicts */
    constexpr uint32_t KS_D       = HD / 16u;
    constexpr uint32_t DT_N       = HD / 8u;
    constexpr uint32_t DP_D       = HD / 16u;
    constexpr uint32_t NP_C       = BC / 16u;
    constexpr uint32_t NT_C       = BC / 8u;
    constexpr uint32_t KT_C       = BC / 16u;
    constexpr uint32_t U4_PER_ROW = HD / 8u;
    constexpr uint32_t LOAD_STEPS = (BC * U4_PER_ROW) / 128u;

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sK = smem;
    __nv_bfloat16* sV = smem + BC * STRIDE;

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    const uint32_t head   = blockIdx.y;
    const uint32_t q_base = blockIdx.x * BR + warp_id * 16u;
    const size_t   tok_stride = (size_t)n_heads * HD;
    const size_t   head_off   = (size_t)head * HD;

    /* 1. Preload Q [16, HD] directly into MMA A registers */
    const uint32_t r0 = q_base + group_id;
    const uint32_t r1 = q_base + group_id + 8u;
    const __nv_bfloat16* qr0 = (r0 < N) ? (Q + (size_t)r0 * tok_stride + head_off) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < N) ? (Q + (size_t)r1 * tok_stride + head_off) : nullptr;

    uint32_t q_a[KS_D][4];
    #pragma unroll
    for (uint32_t ks = 0u; ks < KS_D; ++ks) {
        const uint32_t c0 = ks * 16u + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        q_a[ks][0] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
        q_a[ks][1] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
        q_a[ks][2] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
        q_a[ks][3] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
    }

    auto load_kv_tile_async = [&](__nv_bfloat16* dst_s, const __nv_bfloat16* g_base,
                                  uint32_t k_start, uint32_t tile_len) {
        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx  = tid + step * 128u;
            const uint32_t r    = idx / U4_PER_ROW;
            const uint32_t c_u4 = idx % U4_PER_ROW;
            __nv_bfloat16* s_ptr = dst_s + r * STRIDE + (c_u4 << 3);
            if (r < tile_len) {
                const __nv_bfloat16* g_ptr =
                    g_base + (size_t)(k_start + r) * tok_stride + head_off + (c_u4 << 3);
                sparkles::sm121::cp_async_cg_16(s_ptr, g_ptr, 16);
            } else {
                *reinterpret_cast<uint4*>(s_ptr) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        sparkles::sm121::cp_async_commit();
    };

    const uint32_t ldm_k_row = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_k_col = ((lane >> 3) & 1u) * 8u;
    const uint32_t ldm_v_row = lane & 15u;
    const uint32_t ldm_v_col = (lane >> 4) * 8u;

    /* 2. Prime pipeline with sK[0] */
    const uint32_t num_tiles = (N + BC - 1u) / BC;
    load_kv_tile_async(sK, K, 0u, min(BC, N));
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* FP32 O accumulators: [16, HD] */
    float o[DT_N][4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < DT_N; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    /* 3. Main KV tile loop */
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t k_start  = t * BC;
        const uint32_t tile_len = min(BC, N - k_start);

        load_kv_tile_async(sV, V, k_start, tile_len);

        /* 3a. S = Q * K^T ([16, HD] x [HD, BC] -> [16, BC] FP32) */
        float s[NT_C][4];
        #pragma unroll
        for (uint32_t nt = 0u; nt < NT_C; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (uint32_t ks = 0u; ks < KS_D; ++ks) {
            const uint32_t k_col = ks * 16u + ldm_k_col;
            #pragma unroll
            for (uint32_t np = 0u; np < NP_C; ++np) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                const uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sK + (np * 16u + ldm_k_row) * STRIDE + k_col));
                vis_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2u][0], s[np * 2u][1], s[np * 2u][2], s[np * 2u][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_0, b1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2u + 1u][0], s[np * 2u + 1u][1], s[np * 2u + 1u][2], s[np * 2u + 1u][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_1, b1_1);
            }
        }

        /* 3b. Scale + tail mask + online FP32 softmax + register-pack P */
        float r0_max = -FLT_MAX;
        float r1_max = -FLT_MAX;
        if (tile_len == BC) {
            #pragma unroll
            for (uint32_t nt = 0u; nt < NT_C; ++nt) {
                s[nt][0] *= scale_log2e;
                s[nt][1] *= scale_log2e;
                s[nt][2] *= scale_log2e;
                s[nt][3] *= scale_log2e;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (uint32_t nt = 0u; nt < NT_C; ++nt) {
                const uint32_t c0 = nt * 8u + tid_in_grp * 2u;
                const uint32_t c1 = c0 + 1u;
                s[nt][0] = (c0 < tile_len) ? (s[nt][0] * scale_log2e) : -FLT_MAX;
                s[nt][1] = (c1 < tile_len) ? (s[nt][1] * scale_log2e) : -FLT_MAX;
                s[nt][2] = (c0 < tile_len) ? (s[nt][2] * scale_log2e) : -FLT_MAX;
                s[nt][3] = (c1 < tile_len) ? (s[nt][3] * scale_log2e) : -FLT_MAX;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        }

        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 1));
        r0_max = fmaxf(r0_max, __shfl_xor_sync(0xffffffffu, r0_max, 2));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 1));
        r1_max = fmaxf(r1_max, __shfl_xor_sync(0xffffffffu, r1_max, 2));

        const float new_m0 = fmaxf(m0, r0_max);
        const float new_m1 = fmaxf(m1, r1_max);
        const float alpha0 = (m0 == -FLT_MAX) ? 0.0f : exp2f(m0 - new_m0);
        const float alpha1 = (m1 == -FLT_MAX) ? 0.0f : exp2f(m1 - new_m1);

        #pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            o[dt][0] *= alpha0;
            o[dt][1] *= alpha0;
            o[dt][2] *= alpha1;
            o[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[KT_C][4];
        if (tile_len == BC) {
            #pragma unroll
            for (uint32_t kt = 0u; kt < KT_C; ++kt) {
                const uint32_t nt0 = kt * 2u;
                const uint32_t nt1 = kt * 2u + 1u;
                const float p00 = exp2f(s[nt0][0] - new_m0);
                const float p01 = exp2f(s[nt0][1] - new_m0);
                const float p02 = exp2f(s[nt0][2] - new_m1);
                const float p03 = exp2f(s[nt0][3] - new_m1);
                const float p10 = exp2f(s[nt1][0] - new_m0);
                const float p11 = exp2f(s[nt1][1] - new_m0);
                const float p12 = exp2f(s[nt1][2] - new_m1);
                const float p13 = exp2f(s[nt1][3] - new_m1);
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        } else {
            #pragma unroll
            for (uint32_t kt = 0u; kt < KT_C; ++kt) {
                const uint32_t nt0 = kt * 2u;
                const uint32_t nt1 = kt * 2u + 1u;
                const uint32_t c00 = nt0 * 8u + tid_in_grp * 2u;
                const uint32_t c01 = c00 + 1u;
                const uint32_t c10 = nt1 * 8u + tid_in_grp * 2u;
                const uint32_t c11 = c10 + 1u;
                const float p00 = (c00 < tile_len) ? exp2f(s[nt0][0] - new_m0) : 0.0f;
                const float p01 = (c01 < tile_len) ? exp2f(s[nt0][1] - new_m0) : 0.0f;
                const float p02 = (c00 < tile_len) ? exp2f(s[nt0][2] - new_m1) : 0.0f;
                const float p03 = (c01 < tile_len) ? exp2f(s[nt0][3] - new_m1) : 0.0f;
                const float p10 = (c10 < tile_len) ? exp2f(s[nt1][0] - new_m0) : 0.0f;
                const float p11 = (c11 < tile_len) ? exp2f(s[nt1][1] - new_m0) : 0.0f;
                const float p12 = (c10 < tile_len) ? exp2f(s[nt1][2] - new_m1) : 0.0f;
                const float p13 = (c11 < tile_len) ? exp2f(s[nt1][3] - new_m1) : 0.0f;
                p0_sum += (p00 + p01) + (p10 + p11);
                p1_sum += (p02 + p03) + (p12 + p13);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p02, p03);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p10, p11);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p12, p13);
                p_a[kt][0] = *reinterpret_cast<const uint32_t*>(&b0);
                p_a[kt][1] = *reinterpret_cast<const uint32_t*>(&b1);
                p_a[kt][2] = *reinterpret_cast<const uint32_t*>(&b2);
                p_a[kt][3] = *reinterpret_cast<const uint32_t*>(&b3);
            }
        }

        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 1);
        p0_sum += __shfl_xor_sync(0xffffffffu, p0_sum, 2);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 1);
        p1_sum += __shfl_xor_sync(0xffffffffu, p1_sum, 2);
        l0 = l0 * alpha0 + p0_sum;
        l1 = l1 * alpha1 + p1_sum;
        m0 = new_m0;
        m1 = new_m1;

        sparkles::sm121::cp_async_wait_all();
        __syncthreads();

        if (t + 1u < num_tiles) {
            const uint32_t next_k   = (t + 1u) * BC;
            const uint32_t next_len = min(BC, N - next_k);
            load_kv_tile_async(sK, K, next_k, next_len);
        }

        /* 3c. O += P * V ([16, BC] x [BC, HD] -> [16, HD] FP32) */
        #pragma unroll
        for (uint32_t kt = 0u; kt < KT_C; ++kt) {
            const uint32_t v_row = kt * 16u + ldm_v_row;
            #pragma unroll
            for (uint32_t dp = 0u; dp < DP_D; ++dp) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sV + v_row * STRIDE + (dp * 16u + ldm_v_col)));
                vis_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2u][0], o[dp * 2u][1], o[dp * 2u][2], o[dp * 2u][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_0, vb1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2u + 1u][0], o[dp * 2u + 1u][1], o[dp * 2u + 1u][2], o[dp * 2u + 1u][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_1, vb1_1);
            }
        }

        if (t + 1u < num_tiles) {
            sparkles::sm121::cp_async_wait_all();
            __syncthreads();
        }
    }

    /* 4. Normalize and store [16, HD] BF16 output into [N, n_heads, HD] */
    const float inv_l0 = (l0 > 0.0f) ? sparkles::sm121::fast_rcp_f32(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? sparkles::sm121::fast_rcp_f32(l1) : 0.0f;
    if (r0 < N) {
        __nv_bfloat16* out_r0 = Out + (size_t)r0 * tok_stride + head_off;
        #pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
    if (r1 < N) {
        __nv_bfloat16* out_r1 = Out + (size_t)r1 * tok_stride + head_off;
        #pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
}

/* Generic tiled shared-memory online-softmax bidirectional FlashAttention fallback
 * for any head_dim D not in {32, 64, 128} (D <= 256). Block = 128 (4 warps x 1 Q row). */
__global__ void __launch_bounds__(128) pixtral_bidir_attn_tiled_fallback_kernel(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    __nv_bfloat16* __restrict__ out,
    uint32_t N, uint32_t n_heads, uint32_t D, float scale)
{
    constexpr uint32_t BLOCK_N = 32u;
    extern __shared__ __nv_bfloat16 smem[];
    const uint32_t D_pad = (D + 7u) & ~7u;
    __nv_bfloat16* sK = smem;
    __nv_bfloat16* sV = smem + BLOCK_N * D_pad;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t h       = blockIdx.y;
    const uint32_t qi      = blockIdx.x * 4u + warp_id;
    const size_t   tok_stride = (size_t)n_heads * D;
    const size_t   head_off   = (size_t)h * D;

    float q_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc[8]   = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (qi < N) {
        const __nv_bfloat16* q_row = q + (size_t)qi * tok_stride + head_off;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = lane + e * 32u;
            if (d < D) q_reg[e] = __bfloat162float(q_row[d]);
        }
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;

    for (uint32_t k0 = 0u; k0 < N; k0 += BLOCK_N) {
        const uint32_t tile_len = min(BLOCK_N, N - k0);
        const uint32_t total_elems = BLOCK_N * D;
        for (uint32_t idx = tid; idx < total_elems; idx += 128u) {
            const uint32_t r = idx / D;
            const uint32_t d = idx % D;
            if (r < tile_len) {
                const size_t g_off = (size_t)(k0 + r) * tok_stride + head_off + d;
                sK[r * D_pad + d] = k[g_off];
                sV[r * D_pad + d] = v[g_off];
            } else {
                sK[r * D_pad + d] = __float2bfloat16(0.0f);
                sV[r * D_pad + d] = __float2bfloat16(0.0f);
            }
        }
        __syncthreads();

        if (qi < N) {
            for (uint32_t r = 0u; r < tile_len; ++r) {
                const __nv_bfloat16* kr = sK + r * D_pad;
                const __nv_bfloat16* vr = sV + r * D_pad;
                float dot = 0.0f;
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t d = lane + e * 32u;
                    if (d < D) dot = fmaf(q_reg[e], __bfloat162float(kr[d]), dot);
                }
                dot = sparkles::sm121::warp_sum(dot) * scale;
                const float m_new = fmaxf(m_max, dot);
                const float alpha = (m_max == -FLT_MAX) ? 0.0f : expf(m_max - m_new);
                const float p     = expf(dot - m_new);
                l_sum = l_sum * alpha + p;
                m_max = m_new;
                #pragma unroll
                for (uint32_t e = 0u; e < 8u; ++e) {
                    const uint32_t d = lane + e * 32u;
                    if (d < D) acc[e] = fmaf(p, __bfloat162float(vr[d]), acc[e] * alpha);
                }
            }
        }
        __syncthreads();
    }

    if (qi < N) {
        const float inv_l = (l_sum > 0.0f) ? sparkles::sm121::fast_rcp_f32(l_sum) : 0.0f;
        __nv_bfloat16* o_row = out + (size_t)qi * tok_stride + head_off;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = lane + e * 32u;
            if (d < D) o_row[d] = __float2bfloat16(acc[e] * inv_l);
        }
    }
}

/* Vectorized SwiGLU in-place: gate[i] = silu(gate[i]) * up[i] (8 BF16/thread via uint4). */
__global__ void __launch_bounds__(256) swiglu_bf16_inplace_vec8_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n_vec8)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_vec8) return;

    uint4*       g_ptr = reinterpret_cast<uint4*>(gate) + i;
    const uint4* u_ptr = reinterpret_cast<const uint4*>(up) + i;
    const uint4  gv    = *g_ptr;
    const uint4  uv    = *u_ptr;

    auto silu_mul = [](uint32_t gb, uint32_t ub) -> uint32_t {
        const float g0 = sparkles::sm121::bf16x2_lo_f32(gb);
        const float g1 = sparkles::sm121::bf16x2_hi_f32(gb);
        const float u0 = sparkles::sm121::bf16x2_lo_f32(ub);
        const float u1 = sparkles::sm121::bf16x2_hi_f32(ub);
        const __nv_bfloat162 out = __floats2bfloat162_rn(
            sparkles::sm121::fast_silu_f32(g0) * u0,
            sparkles::sm121::fast_silu_f32(g1) * u1);
        return *reinterpret_cast<const uint32_t*>(&out);
    };

    *g_ptr = make_uint4(
        silu_mul(gv.x, uv.x),
        silu_mul(gv.y, uv.y),
        silu_mul(gv.z, uv.z),
        silu_mul(gv.w, uv.w));
}

__global__ void __launch_bounds__(256) swiglu_bf16_inplace_scalar_kernel(
    __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    size_t n)
{
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    const float u = __bfloat162float(up[i]);
    gate[i] = __float2bfloat16(sparkles::sm121::fast_silu_f32(g) * u);
}

/* Mistral3 SxS Spatial Patch Concatenation (matching PyTorch F.unfold on [1, V, gh, gw]):
 *   src: [gh * gw, vis_H] -> dst: [(gh/S)*(gw/S), vis_H * S * S] with channel order (d, dy, dx). */
__global__ void __launch_bounds__(256) spatial_merge_concat_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t gh, uint32_t gw, uint32_t S, uint32_t V)
{
    const uint32_t mgh = gh / S;
    const uint32_t mgw = gw / S;
    const uint32_t m_idx = blockIdx.y;
    const uint32_t c_idx = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t ss = S * S;
    const uint32_t merged_dim = ss * V;
    if (m_idx >= mgh * mgw || c_idx >= merged_dim) return;

    const uint32_t my  = m_idx / mgw;
    const uint32_t mx  = m_idx % mgw;
    const uint32_t d   = c_idx / ss;
    const uint32_t sub = c_idx % ss;
    const uint32_t dy  = sub / S;
    const uint32_t dx  = sub % S;
    const uint32_t py  = my * S + dy;
    const uint32_t px  = mx * S + dx;

    dst[(size_t)m_idx * merged_dim + c_idx] = src[((size_t)py * gw + px) * V + d];
}

/* Optional bias add + GELU (exact erf or tanh-approximate) in-place. */
__global__ void __launch_bounds__(256) add_bias_gelu_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t T, uint32_t D, bool apply_gelu, bool gelu_tanh)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || d >= D) return;
    float v = __bfloat162float(x[(size_t)t * D + d]);
    if (bias) v += __bfloat162float(bias[d]);
    if (apply_gelu) {
        if (gelu_tanh) {
            constexpr float kSqrt2OverPi = 0.7978845608028654f;
            v = 0.5f * v * (1.0f + vis_fast_tanh_f32(kSqrt2OverPi * (v + 0.044715f * v * v * v)));
        } else {
            v = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        }
    }
    x[(size_t)t * D + d] = __float2bfloat16(v);
}

} /* anonymous namespace */

/* ============================================================================
 * 4. M5VisionModule Definition
 * ============================================================================ */

struct M5VisionLayer {
    const __nv_bfloat16* attn_norm_w = nullptr;
    bool                 fused_qkv   = false;
    M5LinearWeight       qkv_proj{};
    M5LinearWeight       q_proj{};
    M5LinearWeight       k_proj{};
    M5LinearWeight       v_proj{};
    M5LinearWeight       o_proj{};
    const __nv_bfloat16* ffn_norm_w  = nullptr;
    M5LinearWeight       gate_proj{};
    M5LinearWeight       up_proj{};
    M5LinearWeight       down_proj{};
};

struct VisionCacheEntry {
    uint64_t       hash       = 0ull;
    uint32_t       num_tokens = 0u;
    size_t         nbytes     = 0u;
    __nv_bfloat16* d_embeds   = nullptr; /* [num_tokens, text_H] */
};

struct M5VisionModule {
    static constexpr size_t kLtWorkspaceBytes  = 16ull * 1024ull * 1024ull; /* 16 MiB */
    static constexpr size_t kMaxDequantElems   = 32ull * 1024ull * 1024ull; /* 64 MiB BF16 cap */
    static constexpr size_t kMaxCacheEntries   = 16u;

    bool     ready            = false;
    bool     vision_fp8       = false;
    bool     has_any_fused_qkv = false;
    bool     has_any_quant_w  = false;
    uint32_t text_H           = 0u;
    uint32_t vis_H            = 1024u;
    uint32_t vis_I            = 4096u;
    uint32_t num_layers       = 24u;
    uint32_t num_heads        = 16u;
    uint32_t head_dim         = 64u;
    uint32_t patch_size       = 16u;
    uint32_t patch_dim        = 768u;
    uint32_t patch_dim_pad    = 768u;
    uint32_t spatial_merge    = 2u;
    float    rope_theta       = 10000.0f;
    float    norm_eps         = 1.0e-5f;
    bool     gelu_tanh        = false;
    bool     interleaved_rope = false;

    std::vector<void*> gpu_allocs;
    uint8_t*           d_weight_slab = nullptr;
    size_t             weight_bytes  = 0u;
    size_t             cache_bytes   = 0u;

    /* Weights */
    M5LinearWeight             patch_conv{};     /* [vis_H, patch_dim_pad] BF16 */
    const __nv_bfloat16*       ln_pre_w = nullptr;
    std::vector<M5VisionLayer> layers;

    /* Mistral3 spatial merger + projector */
    const __nv_bfloat16*       proj_norm_w   = nullptr;
    M5LinearWeight             merging_layer{};  /* [vis_H, S*S*vis_H] */
    M5LinearWeight             linear_1{};       /* [text_H, vis_H] */
    const __nv_bfloat16*       linear_1_bias = nullptr;
    M5LinearWeight             linear_2{};       /* [text_H, text_H] */
    const __nv_bfloat16*       linear_2_bias = nullptr;

    /* Persistent reusable GPU scratch arena (high-water-mark, 0 per-image cudaMalloc/cudaFree) */
    uint8_t* d_scratch_arena     = nullptr;
    size_t   scratch_arena_bytes = 0u;
    uint32_t scratch_cap_N       = 0u;
    uint32_t scratch_cap_merged  = 0u;

    /* Owned cuBLASLt handle, workspace, algo cache, and MXFP8/FP8 -> BF16 staging buffer */
    cublasLtHandle_t lt_handle      = nullptr;
    void*            d_lt_workspace = nullptr;
    size_t           lt_ws_bytes    = 0u;
    __nv_bfloat16*   d_dequant_buf  = nullptr;
    size_t           dequant_cap    = 0u; /* BF16 elements */
    size_t           dequant_bytes  = 0u;
    std::unordered_map<VisLtAlgoKey, cublasLtMatmulAlgo_t, VisLtAlgoKeyHash> lt_algo_cache;

    /* Optional profiling events (allocated only when SPARKLES_VISION_PROFILE=1) */
    bool        profile_enabled = false;
    cudaEvent_t ev_prof_start   = nullptr;
    cudaEvent_t ev_prof_stop    = nullptr;
    double      last_encode_ms  = 0.0;

    /* LRU VisionEmbedCache */
    std::list<VisionCacheEntry>                                         lru_list;
    std::unordered_map<uint64_t, std::list<VisionCacheEntry>::iterator> lru_map;

    template <typename T>
    T* alloc_gpu(size_t count) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (cudaMalloc(&p, bytes) != cudaSuccess) return nullptr;
        gpu_allocs.push_back(p);
        weight_bytes += bytes;
        return static_cast<T*>(p);
    }
};

/* ============================================================================
 * 5. Offset-Sorted Multi-Threaded Pinned-Staging Vision Weight Loader
 * ============================================================================ */

namespace {

enum class VisSlabKind : uint8_t {
    RAW_1D      = 0u,
    RAW_2D_PAD  = 1u,
    QUANT_MXFP8 = 2u,
};

struct VisTransferSlab {
    VisSlabKind kind        = VisSlabKind::RAW_1D;
    uint32_t    shard_idx   = 0u;
    size_t      file_offset = 0u;
    size_t      nbytes      = 0u;
    void*       dst_gpu     = nullptr;
    uint8_t*    dst_ue8m0   = nullptr; /* QUANT_MXFP8 only */
    size_t      dst_pitch   = 0u;      /* RAW_2D_PAD only */
    size_t      src_pitch   = 0u;      /* RAW_2D_PAD only */
    uint32_t    rows        = 0u;      /* RAW_2D_PAD & QUANT_MXFP8 */
    uint32_t    cols        = 0u;      /* QUANT_MXFP8 only */
};

struct VisFallbackTask {
    const StTensorInfo* info         = nullptr;
    bool                quant_mxfp8  = false;
    bool                pad_2d       = false;
    uint32_t            rows         = 0u;
    uint32_t            cols         = 0u;
    uint32_t            cols_pad     = 0u;
    void*               dst_gpu      = nullptr;
    uint8_t*            dst_ue8m0    = nullptr;
};

struct VisLoadPlan {
    static constexpr size_t kMaxSlabBytes   = 16ull * 1024ull * 1024ull; /* 16 MiB */
    static constexpr size_t kMaxGapBytes    = 256ull * 1024ull;          /* bridge tiny <= 256 KiB gaps */
    static constexpr size_t kRingSlots      = 6u;
    static constexpr size_t kReaderThreads  = 6u;

    struct SlabAlloc {
        size_t   offset = 0u;
        size_t   nbytes = 0u;
        void**   out_ptr = nullptr;
    };

    size_t                       slab_total_bytes = 0u;
    std::vector<SlabAlloc>       slab_allocs;
    std::vector<VisTransferSlab> slabs;
    std::vector<VisFallbackTask> fallbacks;

    /* Deferred single-allocation GPU slab sub-allocator (1 cudaMalloc for all weights). */
    size_t reserve_slab(size_t bytes) {
        const size_t off = vis_align_up(slab_total_bytes, 256u);
        slab_total_bytes = off + vis_align_up(bytes, 256u);
        return off;
    }

    bool materialize_slab(M5VisionModule* vis) {
        if (slab_total_bytes == 0u) return true;
        void* p = nullptr;
        if (cudaMalloc(&p, slab_total_bytes) != cudaSuccess) return false;
        vis->d_weight_slab = static_cast<uint8_t*>(p);
        vis->weight_bytes += slab_total_bytes;
        uint8_t* base = vis->d_weight_slab;
        for (const auto& a : slab_allocs) {
            if (a.out_ptr) *a.out_ptr = base + a.offset;
        }
        for (auto& s : slabs) {
            s.dst_gpu = base + reinterpret_cast<uintptr_t>(s.dst_gpu);
            if (s.kind == VisSlabKind::QUANT_MXFP8) {
                s.dst_ue8m0 = base + reinterpret_cast<uintptr_t>(s.dst_ue8m0);
            }
        }
        for (auto& fb : fallbacks) {
            fb.dst_gpu = base + reinterpret_cast<uintptr_t>(fb.dst_gpu);
            if (fb.quant_mxfp8) {
                fb.dst_ue8m0 = base + reinterpret_cast<uintptr_t>(fb.dst_ue8m0);
            }
        }
        return true;
    }

    bool queue_bf16_1d(M5VisionModule* vis, const StTensorInfo* info, const __nv_bfloat16*& dst) {
        (void)vis;
        if (!info) return false;
        const size_t n     = info->numel();
        const size_t bytes = n * sizeof(__nv_bfloat16);
        const size_t off   = reserve_slab(bytes);
        slab_allocs.push_back(SlabAlloc{off, bytes, reinterpret_cast<void**>(const_cast<__nv_bfloat16**>(&dst))});
        if (info->dtype == StDtype::BF16) {
            queue_raw_1d(info->shard_idx, info->data_off, info->nbytes, reinterpret_cast<void*>(off));
        } else {
            fallbacks.push_back(VisFallbackTask{
                info, false, false, 1u, (uint32_t)n, (uint32_t)n, reinterpret_cast<void*>(off), nullptr});
        }
        return true;
    }

    bool queue_linear(M5VisionModule* vis, const M5SafetensorsReader& r,
                      const std::string& suffix, uint32_t rows, uint32_t cols,
                      uint32_t cols_pad, bool allow_fp8, M5LinearWeight& out) {
        const StTensorInfo* info = r.find_vision(suffix + ".weight");
        if (!info) return false;
        out = M5LinearWeight{};
        out.rows = rows;
        out.cols = cols_pad;

        /* Native FP8 / MXFP8 vision weights already stored in safetensors */
        if (info->dtype == StDtype::F8_E4M3 && info->nbytes == (size_t)rows * cols && cols == cols_pad) {
            const size_t w_off = reserve_slab(info->nbytes);
            slab_allocs.push_back(SlabAlloc{w_off, info->nbytes, const_cast<void**>(&out.data)});
            queue_raw_1d(info->shard_idx, info->data_off, info->nbytes, reinterpret_cast<void*>(w_off));
            vis->has_any_quant_w = true;

            const StTensorInfo* si = r.find_vision(suffix + ".weight_scale");
            if (!si) si = r.find_vision(suffix + ".qscale_weight");
            if (!si) si = r.find_vision(suffix + ".weight_scale_inv");
            if (!si) si = r.find_vision(suffix + "_scale");
            if (!si) {
                out.format = M5_WEIGHT_FP8_TENSOR;
                out.scale2 = 1.0f;
                return true;
            }
            if (si->dtype == StDtype::U8 && (cols % 32u == 0u) && si->numel() == (size_t)rows * (cols / 32u)) {
                const size_t s_off = reserve_slab(si->nbytes);
                slab_allocs.push_back(SlabAlloc{
                    s_off, si->nbytes, reinterpret_cast<void**>(const_cast<uint8_t**>(&out.scale))});
                queue_raw_1d(si->shard_idx, si->data_off, si->nbytes, reinterpret_cast<void*>(s_off));
                out.format = M5_WEIGHT_MXFP8;
                return true;
            }
            std::vector<float> sf;
            if (!r.read_as_f32(si, sf) || sf.empty()) return false;
            if (sf.size() == 1u) {
                out.format = M5_WEIGHT_FP8_TENSOR;
                out.scale2 = sf[0];
                return true;
            }
            float* d_sf = vis->alloc_gpu<float>(sf.size());
            if (!d_sf || cudaMemcpy(d_sf, sf.data(), sf.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                return false;
            }
            out.scale_f32 = d_sf;
            out.format    = (sf.size() == (size_t)rows) ? M5_WEIGHT_FP8_CHANNEL : M5_WEIGHT_FP8_BLOCK128;
            return true;
        }

        if (info->numel() != (size_t)rows * cols) return false;

        /* On-load GPU MXFP8 quantization when --vision-fp8 is active */
        const bool do_mxfp8 = allow_fp8 && vis->vision_fp8 && (cols == cols_pad) && ((cols & 31u) == 0u);
        if (do_mxfp8) {
            const size_t n_e4m3  = (size_t)rows * cols;
            const size_t n_ue8m0 = (size_t)rows * (cols >> 5);
            const size_t w_off   = reserve_slab(n_e4m3);
            const size_t s_off   = reserve_slab(n_ue8m0);
            slab_allocs.push_back(SlabAlloc{w_off, n_e4m3, const_cast<void**>(&out.data)});
            slab_allocs.push_back(SlabAlloc{
                s_off, n_ue8m0, reinterpret_cast<void**>(const_cast<uint8_t**>(&out.scale))});

            out.format = M5_WEIGHT_MXFP8;
            vis->has_any_quant_w = true;

            if (info->dtype == StDtype::BF16) {
                const size_t row_bytes = (size_t)cols * sizeof(__nv_bfloat16);
                const uint32_t max_rows = std::max<uint32_t>(1u, (uint32_t)(kMaxSlabBytes / row_bytes));
                for (uint32_t r0 = 0u; r0 < rows; r0 += max_rows) {
                    const uint32_t nr = std::min(rows - r0, max_rows);
                    VisTransferSlab s{};
                    s.kind        = VisSlabKind::QUANT_MXFP8;
                    s.shard_idx   = info->shard_idx;
                    s.file_offset = info->data_off + (size_t)r0 * row_bytes;
                    s.nbytes      = (size_t)nr * row_bytes;
                    s.dst_gpu     = reinterpret_cast<void*>(w_off + (size_t)r0 * cols);
                    s.dst_ue8m0   = reinterpret_cast<uint8_t*>(s_off + (size_t)r0 * (cols >> 5));
                    s.rows        = nr;
                    s.cols        = cols;
                    slabs.push_back(s);
                }
            } else {
                fallbacks.push_back(VisFallbackTask{
                    info, true, false, rows, cols, cols,
                    reinterpret_cast<void*>(w_off), reinterpret_cast<uint8_t*>(s_off)});
            }
            return true;
        }

        /* BF16 destination (optionally right-padded along cols for 16-elem Tensor Core alignment) */
        const size_t dst_bytes = (size_t)rows * cols_pad * sizeof(__nv_bfloat16);
        const size_t w_off     = reserve_slab(dst_bytes);
        slab_allocs.push_back(SlabAlloc{w_off, dst_bytes, const_cast<void**>(&out.data)});
        out.format = M5_WEIGHT_BF16;

        if (cols_pad != cols) {
            if (info->dtype == StDtype::BF16) {
                const size_t src_pitch = (size_t)cols * sizeof(__nv_bfloat16);
                const size_t dst_pitch = (size_t)cols_pad * sizeof(__nv_bfloat16);
                const uint32_t max_rows = std::max<uint32_t>(1u, (uint32_t)(kMaxSlabBytes / src_pitch));
                for (uint32_t r0 = 0u; r0 < rows; r0 += max_rows) {
                    const uint32_t nr = std::min(rows - r0, max_rows);
                    VisTransferSlab s{};
                    s.kind        = VisSlabKind::RAW_2D_PAD;
                    s.shard_idx   = info->shard_idx;
                    s.file_offset = info->data_off + (size_t)r0 * src_pitch;
                    s.nbytes      = (size_t)nr * src_pitch;
                    s.dst_gpu     = reinterpret_cast<void*>(w_off + (size_t)r0 * dst_pitch);
                    s.dst_pitch   = dst_pitch;
                    s.src_pitch   = src_pitch;
                    s.rows        = nr;
                    s.cols        = cols;
                    slabs.push_back(s);
                }
            } else {
                fallbacks.push_back(VisFallbackTask{
                    info, false, true, rows, cols, cols_pad, reinterpret_cast<void*>(w_off), nullptr});
            }
            return true;
        }

        if (info->dtype == StDtype::BF16) {
            queue_raw_1d(info->shard_idx, info->data_off, info->nbytes, reinterpret_cast<void*>(w_off));
        } else {
            fallbacks.push_back(VisFallbackTask{
                info, false, false, rows, cols, cols, reinterpret_cast<void*>(w_off), nullptr});
        }
        return true;
    }

    bool queue_linear_any(M5VisionModule* vis, const M5SafetensorsReader& r,
                          const std::string& p1, const std::string& p2,
                          uint32_t rows, uint32_t cols, bool allow_fp8, M5LinearWeight& out) {
        return queue_linear(vis, r, p1, rows, cols, cols, allow_fp8, out) ||
               queue_linear(vis, r, p2, rows, cols, cols, allow_fp8, out);
    }

    bool execute(M5VisionModule* vis, const M5SafetensorsReader& r) {
        if (!materialize_slab(vis)) return false;

        cudaStream_t load_st = nullptr;
        if (cudaStreamCreateWithFlags(&load_st, cudaStreamNonBlocking) != cudaSuccess) return false;
        struct StreamGuard {
            cudaStream_t& st;
            ~StreamGuard() { if (st) cudaStreamDestroy(st); }
        } st_guard{load_st};

        /* Determine max temporary GPU BF16 staging buffer size (only needed for MXFP8 quant) */
        size_t max_quant_bytes = 0u;
        for (const auto& s : slabs) {
            if (s.kind == VisSlabKind::QUANT_MXFP8) {
                max_quant_bytes = std::max(max_quant_bytes, s.nbytes);
            }
        }
        for (const auto& fb : fallbacks) {
            if (fb.quant_mxfp8) {
                max_quant_bytes = std::max(max_quant_bytes, (size_t)fb.rows * fb.cols * sizeof(__nv_bfloat16));
            }
        }

        __nv_bfloat16* d_stage_bf16 = nullptr;
        struct StageGuard {
            __nv_bfloat16*& ptr;
            ~StageGuard() { if (ptr) cudaFree(ptr); }
        } stage_guard{d_stage_bf16};

        if (max_quant_bytes > 0u) {
            if (cudaMalloc(&d_stage_bf16, max_quant_bytes) != cudaSuccess) {
                return false;
            }
        }

        /* 1. Offset-sorted coalesced multi-threaded pinned-staging transfer */
        if (!slabs.empty()) {
            std::sort(slabs.begin(), slabs.end(), [](const VisTransferSlab& a, const VisTransferSlab& b) {
                if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
                return a.file_offset < b.file_offset;
            });

            /* Coalesce nearby sorted same-shard slabs into <= 16 MiB sequential pread chunks */
            struct ReadChunk {
                uint32_t shard_idx  = 0u;
                size_t   file_start = 0u;
                size_t   read_bytes = 0u;
                size_t   op_begin   = 0u;
                size_t   op_end     = 0u;
            };
            std::vector<ReadChunk> chunks;
            chunks.reserve(slabs.size() / 2u + 1u);
            size_t max_chunk_bytes = 0u;
            for (size_t i = 0u; i < slabs.size(); ) {
                ReadChunk ch{};
                ch.shard_idx  = slabs[i].shard_idx;
                ch.file_start = slabs[i].file_offset;
                size_t ch_end = slabs[i].file_offset + slabs[i].nbytes;
                ch.op_begin   = i;
                ++i;
                while (i < slabs.size() && slabs[i].shard_idx == ch.shard_idx) {
                    const size_t op_start = slabs[i].file_offset;
                    const size_t op_end   = op_start + slabs[i].nbytes;
                    const size_t gap      = (op_start > ch_end) ? (op_start - ch_end) : 0u;
                    const size_t new_end  = std::max(ch_end, op_end);
                    if (gap > kMaxGapBytes || (new_end - ch.file_start) > kMaxSlabBytes) break;
                    ch_end = new_end;
                    ++i;
                }
                ch.read_bytes = ch_end - ch.file_start;
                ch.op_end     = i;
                max_chunk_bytes = std::max(max_chunk_bytes, ch.read_bytes);
                chunks.push_back(ch);
            }

            struct RingSlot {
                uint8_t*    buf = nullptr;
                cudaEvent_t ev  = nullptr;
            };
            const size_t num_slots   = std::min(kRingSlots, chunks.size());
            const size_t num_threads = std::min(kReaderThreads, chunks.size());
            const size_t slot_bytes  = std::max<size_t>(max_chunk_bytes, 4096u);

            std::vector<RingSlot> ring(num_slots);
            struct RingGuard {
                std::vector<RingSlot>& r;
                ~RingGuard() {
                    for (auto& sl : r) {
                        if (sl.ev)  cudaEventDestroy(sl.ev);
                        if (sl.buf) cudaFreeHost(sl.buf);
                    }
                }
            } ring_guard{ring};

            for (size_t s = 0u; s < num_slots; ++s) {
                if (cudaHostAlloc(&ring[s].buf, slot_bytes, cudaHostAllocDefault) != cudaSuccess ||
                    cudaEventCreateWithFlags(&ring[s].ev, cudaEventDisableTiming) != cudaSuccess) {
                    return false;
                }
            }

            std::mutex              mu;
            std::condition_variable cv_free;
            std::condition_variable cv_ready;
            std::deque<size_t>      free_q;
            std::deque<std::pair<size_t, size_t>> ready_q; /* (slot_idx, chunk_idx) */
            std::deque<size_t>      in_flight;
            std::atomic<size_t>     next_chunk{0u};
            std::atomic<bool>       stop{false};
            bool                    io_err = false;

            for (size_t s = 0u; s < num_slots; ++s) free_q.push_back(s);

            std::vector<std::thread> workers;
            workers.reserve(num_threads);
            for (size_t t = 0u; t < num_threads; ++t) {
                workers.emplace_back([&]() {
                    while (true) {
                        size_t s_idx = 0u;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv_free.wait(lk, [&]() { return !free_q.empty() || stop.load(); });
                            if (stop.load()) return;
                            s_idx = free_q.front();
                            free_q.pop_front();
                        }
                        const size_t ci = next_chunk.fetch_add(1u);
                        if (ci >= chunks.size()) {
                            std::lock_guard<std::mutex> lk(mu);
                            free_q.push_back(s_idx);
                            cv_free.notify_one();
                            return;
                        }
                        const ReadChunk& ch = chunks[ci];
                        if (!r.pread_exact(ch.shard_idx, ch.file_start, ring[s_idx].buf, ch.read_bytes)) {
                            std::lock_guard<std::mutex> lk(mu);
                            io_err = true;
                            stop.store(true);
                            cv_ready.notify_all();
                            cv_free.notify_all();
                            return;
                        }
                        {
                            std::lock_guard<std::mutex> lk(mu);
                            ready_q.emplace_back(s_idx, ci);
                        }
                        cv_ready.notify_one();
                    }
                });
            }

            bool cuda_ok = true;
            size_t dispatched = 0u;
            while (dispatched < chunks.size()) {
                while (!in_flight.empty()) {
                    const size_t sd = in_flight.front();
                    const cudaError_t q = cudaEventQuery(ring[sd].ev);
                    if (q == cudaSuccess) {
                        in_flight.pop_front();
                        std::lock_guard<std::mutex> lk(mu);
                        free_q.push_back(sd);
                        cv_free.notify_one();
                    } else if (q == cudaErrorNotReady) {
                        break;
                    } else {
                        cuda_ok = false;
                        break;
                    }
                }
                if (!cuda_ok) break;

                size_t s_idx = 0u, ci = 0u;
                bool got = false;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    if (ready_q.empty() && !in_flight.empty() && !io_err) {
                        lk.unlock();
                        const size_t sd = in_flight.front();
                        if (cudaEventSynchronize(ring[sd].ev) != cudaSuccess) {
                            cuda_ok = false;
                            break;
                        }
                        in_flight.pop_front();
                        std::lock_guard<std::mutex> lk2(mu);
                        free_q.push_back(sd);
                        cv_free.notify_one();
                        continue;
                    }
                    cv_ready.wait(lk, [&]() { return !ready_q.empty() || io_err || stop.load(); });
                    if (!ready_q.empty()) {
                        s_idx = ready_q.front().first;
                        ci    = ready_q.front().second;
                        ready_q.pop_front();
                        got   = true;
                    }
                }
                if (!got) {
                    if (io_err) break;
                    continue;
                }

                const ReadChunk& ch = chunks[ci];
                cudaError_t ce = cudaSuccess;
                for (size_t oi = ch.op_begin; oi < ch.op_end && ce == cudaSuccess; ++oi) {
                    const VisTransferSlab& sl = slabs[oi];
                    const uint8_t* src_ptr = ring[s_idx].buf + (sl.file_offset - ch.file_start);
                    if (sl.kind == VisSlabKind::RAW_1D) {
                        ce = cudaMemcpyAsync(sl.dst_gpu, src_ptr, sl.nbytes,
                                             cudaMemcpyHostToDevice, load_st);
                    } else if (sl.kind == VisSlabKind::RAW_2D_PAD) {
                        ce = cudaMemsetAsync(sl.dst_gpu, 0, sl.dst_pitch * sl.rows, load_st);
                        if (ce == cudaSuccess) {
                            ce = cudaMemcpy2DAsync(sl.dst_gpu, sl.dst_pitch,
                                                   src_ptr, sl.src_pitch,
                                                   sl.src_pitch, sl.rows,
                                                   cudaMemcpyHostToDevice, load_st);
                        }
                    } else if (sl.kind == VisSlabKind::QUANT_MXFP8) {
                        ce = cudaMemcpyAsync(d_stage_bf16, src_ptr, sl.nbytes,
                                             cudaMemcpyHostToDevice, load_st);
                        if (ce == cudaSuccess) {
                            const uint64_t total_blks = (uint64_t)sl.rows * (uint64_t)(sl.cols >> 5);
                            const uint32_t grid = (uint32_t)((total_blks + 7ull) / 8ull);
                            k_vis_quantize_bf16_to_mxfp8<<<grid, 256u, 0, load_st>>>(
                                d_stage_bf16,
                                static_cast<uint8_t*>(sl.dst_gpu),
                                sl.dst_ue8m0,
                                sl.rows, sl.cols);
                            ce = cudaGetLastError();
                        }
                    }
                }
                if (ce == cudaSuccess) {
                    ce = cudaEventRecord(ring[s_idx].ev, load_st);
                }

                if (ce != cudaSuccess) {
                    cuda_ok = false;
                    break;
                }
                in_flight.push_back(s_idx);
                ++dispatched;
            }

            stop.store(true);
            cv_free.notify_all();
            cv_ready.notify_all();
            for (auto& th : workers) th.join();

            if (!cuda_ok || io_err || cudaStreamSynchronize(load_st) != cudaSuccess) {
                return false;
            }
        }

        /* 2. Rare non-BF16 float fallback (F32/F16 vision weights on disk) */
        for (const auto& fb : fallbacks) {
            std::vector<uint16_t> h;
            if (!r.read_as_bf16_u16(fb.info, h) || h.size() != (size_t)fb.rows * fb.cols) return false;
            if (fb.quant_mxfp8) {
                if (cudaMemcpyAsync(d_stage_bf16, h.data(), h.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, load_st) != cudaSuccess) return false;
                const uint64_t total_blks = (uint64_t)fb.rows * (uint64_t)(fb.cols >> 5);
                const uint32_t grid = (uint32_t)((total_blks + 7ull) / 8ull);
                k_vis_quantize_bf16_to_mxfp8<<<grid, 256u, 0, load_st>>>(
                    d_stage_bf16, static_cast<uint8_t*>(fb.dst_gpu), fb.dst_ue8m0, fb.rows, fb.cols);
                if (cudaStreamSynchronize(load_st) != cudaSuccess) return false;
            } else if (fb.pad_2d) {
                const size_t sp = (size_t)fb.cols * sizeof(uint16_t);
                const size_t dp = (size_t)fb.cols_pad * sizeof(uint16_t);
                if (cudaMemsetAsync(fb.dst_gpu, 0, dp * fb.rows, load_st) != cudaSuccess ||
                    cudaMemcpy2DAsync(fb.dst_gpu, dp, h.data(), sp, sp, fb.rows,
                                      cudaMemcpyHostToDevice, load_st) != cudaSuccess ||
                    cudaStreamSynchronize(load_st) != cudaSuccess) return false;
            } else {
                if (cudaMemcpyAsync(fb.dst_gpu, h.data(), h.size() * sizeof(uint16_t),
                                    cudaMemcpyHostToDevice, load_st) != cudaSuccess ||
                    cudaStreamSynchronize(load_st) != cudaSuccess) return false;
            }
        }
        return true;
    }

private:
    void queue_raw_1d(uint32_t shard_idx, size_t file_offset, size_t nbytes, void* dst_gpu) {
        uint8_t* dst = static_cast<uint8_t*>(dst_gpu);
        size_t off = 0u;
        while (off < nbytes) {
            const size_t step = std::min(kMaxSlabBytes, nbytes - off);
            VisTransferSlab s{};
            s.kind        = VisSlabKind::RAW_1D;
            s.shard_idx   = shard_idx;
            s.file_offset = file_offset + off;
            s.nbytes      = step;
            s.dst_gpu     = dst + off;
            slabs.push_back(s);
            off += step;
        }
    }
};

/* ============================================================================
 * 6. Persistent Scratch Arena & cuBLASLt Projection Dispatcher
 * ============================================================================ */

struct VisScratchViews {
    float*         d_patches_f32 = nullptr;
    __nv_bfloat16* d_patches     = nullptr;
    __nv_bfloat16* d_x           = nullptr;
    __nv_bfloat16* d_norm        = nullptr;
    __nv_bfloat16* d_qkv         = nullptr; /* only used if has_any_fused_qkv */
    __nv_bfloat16* d_q           = nullptr;
    __nv_bfloat16* d_k           = nullptr;
    __nv_bfloat16* d_v           = nullptr;
    __nv_bfloat16* d_attn        = nullptr;
    __nv_bfloat16* d_gate        = nullptr;
    __nv_bfloat16* d_up          = nullptr;
    __nv_bfloat16* d_merged_cat  = nullptr;
    __nv_bfloat16* d_merged      = nullptr;
    __nv_bfloat16* d_lin1        = nullptr;
};

bool ensure_vision_scratch(M5VisionModule* vis, uint32_t N, uint32_t n_merged,
                           cudaStream_t st, VisScratchViews& v) {
    const uint32_t V  = vis->vis_H;
    const uint32_t I  = vis->vis_I;
    const uint32_t S  = vis->spatial_merge;
    const uint32_t pd = vis->patch_dim;
    const uint32_t pp = vis->patch_dim_pad;

    auto compute_bytes = [&](uint32_t capN, uint32_t capM,
                             size_t& off_x, size_t& off_norm, size_t& off_work) -> size_t {
        const size_t b_x    = vis_align_up((size_t)capN * V * sizeof(__nv_bfloat16), 256u);
        const size_t b_norm = vis_align_up((size_t)capN * V * sizeof(__nv_bfloat16), 256u);
        off_x    = 0u;
        off_norm = off_x + b_x;
        off_work = off_norm + b_norm;

        /* Phase 1: patches_f32 + patches_bf16 */
        const size_t b_ph_patch =
            vis_align_up((size_t)capN * pd * sizeof(float), 256u) +
            vis_align_up((size_t)capN * pp * sizeof(__nv_bfloat16), 256u);

        /* Phase 2: q, k, v, attn (+ optional qkv) */
        const size_t b_nv = vis_align_up((size_t)capN * V * sizeof(__nv_bfloat16), 256u);
        const size_t b_ph_attn =
            b_nv * 4u +
            (vis->has_any_fused_qkv ? vis_align_up((size_t)capN * 3u * V * sizeof(__nv_bfloat16), 256u) : 0u);

        /* Phase 3: gate + up */
        const size_t b_ph_ffn =
            vis_align_up((size_t)capN * I * sizeof(__nv_bfloat16), 256u) * 2u;

        /* Phase 4: merged_cat + merged + lin1 */
        const size_t b_ph_proj =
            vis_align_up((size_t)capM * S * S * V * sizeof(__nv_bfloat16), 256u) +
            vis_align_up((size_t)capM * V * sizeof(__nv_bfloat16), 256u) +
            vis_align_up((size_t)capM * vis->text_H * sizeof(__nv_bfloat16), 256u);

        const size_t b_work = std::max(std::max(b_ph_patch, b_ph_attn),
                                       std::max(b_ph_ffn, b_ph_proj));
        return off_work + b_work;
    };

    size_t off_x = 0u, off_norm = 0u, off_work = 0u;
    if (!vis->d_scratch_arena || N > vis->scratch_cap_N || n_merged > vis->scratch_cap_merged) {
        const uint32_t newN = std::max(N, vis->scratch_cap_N);
        const uint32_t newM = std::max(n_merged, vis->scratch_cap_merged);
        const size_t need_bytes = compute_bytes(newN, newM, off_x, off_norm, off_work);
        if (vis->d_scratch_arena) {
            cudaStreamSynchronize(st);
            cudaFree(vis->d_scratch_arena);
            vis->d_scratch_arena     = nullptr;
            vis->scratch_arena_bytes = 0u;
            vis->scratch_cap_N       = 0u;
            vis->scratch_cap_merged  = 0u;
        }
        if (cudaMalloc(&vis->d_scratch_arena, need_bytes) != cudaSuccess) {
            vis->d_scratch_arena     = nullptr;
            vis->scratch_arena_bytes = 0u;
            return false;
        }
        vis->scratch_arena_bytes = need_bytes;
        vis->scratch_cap_N       = newN;
        vis->scratch_cap_merged  = newM;
    } else {
        (void)compute_bytes(vis->scratch_cap_N, vis->scratch_cap_merged, off_x, off_norm, off_work);
    }

    uint8_t* base = vis->d_scratch_arena;
    uint8_t* work = base + off_work;
    v.d_x    = reinterpret_cast<__nv_bfloat16*>(base + off_x);
    v.d_norm = reinterpret_cast<__nv_bfloat16*>(base + off_norm);

    /* Phase 1 views */
    v.d_patches_f32 = reinterpret_cast<float*>(work);
    v.d_patches     = reinterpret_cast<__nv_bfloat16*>(work + vis_align_up((size_t)N * pd * sizeof(float), 256u));

    /* Phase 2 views */
    const size_t b_nv = vis_align_up((size_t)N * V * sizeof(__nv_bfloat16), 256u);
    v.d_q    = reinterpret_cast<__nv_bfloat16*>(work);
    v.d_k    = reinterpret_cast<__nv_bfloat16*>(work + b_nv);
    v.d_v    = reinterpret_cast<__nv_bfloat16*>(work + b_nv * 2u);
    v.d_attn = reinterpret_cast<__nv_bfloat16*>(work + b_nv * 3u);
    v.d_qkv  = vis->has_any_fused_qkv ? reinterpret_cast<__nv_bfloat16*>(work + b_nv * 4u) : nullptr;

    /* Phase 3 views */
    const size_t b_ni = vis_align_up((size_t)N * I * sizeof(__nv_bfloat16), 256u);
    v.d_gate = reinterpret_cast<__nv_bfloat16*>(work);
    v.d_up   = reinterpret_cast<__nv_bfloat16*>(work + b_ni);

    /* Phase 4 views */
    const size_t b_mc = vis_align_up((size_t)n_merged * S * S * V * sizeof(__nv_bfloat16), 256u);
    const size_t b_mg = vis_align_up((size_t)n_merged * V * sizeof(__nv_bfloat16), 256u);
    v.d_merged_cat = reinterpret_cast<__nv_bfloat16*>(work);
    v.d_merged     = reinterpret_cast<__nv_bfloat16*>(work + b_mc);
    v.d_lin1       = reinterpret_cast<__nv_bfloat16*>(work + b_mc + b_mg);
    return true;
}

bool ensure_vision_lt(M5VisionModule* vis, cudaStream_t st) {
    if (vis->lt_handle && vis->d_lt_workspace) return true;
    if (is_stream_capturing(st)) return false;
    if (!vis->lt_handle) {
        if (cublasLtCreate(&vis->lt_handle) != CUBLAS_STATUS_SUCCESS) {
            vis->lt_handle = nullptr;
            return false;
        }
    }
    if (!vis->d_lt_workspace) {
        if (cudaMalloc(&vis->d_lt_workspace, M5VisionModule::kLtWorkspaceBytes) != cudaSuccess) {
            vis->d_lt_workspace = nullptr;
            vis->lt_ws_bytes    = 0u;
            return false;
        }
        vis->lt_ws_bytes = M5VisionModule::kLtWorkspaceBytes;
    }
    return true;
}

bool ensure_vision_dequant(M5VisionModule* vis, size_t need_elems, cudaStream_t st) {
    const size_t clamped = std::min(need_elems, M5VisionModule::kMaxDequantElems);
    if (vis->d_dequant_buf && vis->dequant_cap >= clamped) return true;
    if (is_stream_capturing(st)) return false;
    if (vis->d_dequant_buf) {
        cudaStreamSynchronize(st);
        cudaFree(vis->d_dequant_buf);
        vis->d_dequant_buf = nullptr;
        vis->dequant_cap   = 0u;
        vis->dequant_bytes = 0u;
    }
    const size_t bytes = clamped * sizeof(__nv_bfloat16);
    if (cudaMalloc(&vis->d_dequant_buf, bytes) != cudaSuccess) {
        vis->d_dequant_buf = nullptr;
        vis->dequant_cap   = 0u;
        vis->dequant_bytes = 0u;
        return false;
    }
    vis->dequant_cap   = clamped;
    vis->dequant_bytes = bytes;
    return true;
}

bool vis_lt_lookup_or_find_algo(
    M5VisionModule* vis,
    uint32_t m, uint32_t n, uint32_t k, uint32_t ld_out,
    cublasLtMatmulDesc_t desc,
    cublasLtMatrixLayout_t layA,
    cublasLtMatrixLayout_t layB,
    cublasLtMatrixLayout_t layC,
    cublasLtMatrixLayout_t layD,
    cublasLtMatmulAlgo_t& out_algo)
{
    const VisLtAlgoKey key{m, n, k, ld_out};
    auto it = vis->lt_algo_cache.find(key);
    if (it != vis->lt_algo_cache.end()) {
        out_algo = it->second;
        return true;
    }

    cublasLtMatmulPreference_t pref = nullptr;
    if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) return false;
    size_t max_ws = vis->lt_ws_bytes;
    cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

    cublasLtMatmulHeuristicResult_t heur[8];
    int returned = 0;
    bool found = false;
    if (cublasLtMatmulAlgoGetHeuristic(
            vis->lt_handle, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
        for (int i = 0; i < returned; ++i) {
            if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                out_algo = heur[i].algo;
                found    = true;
                break;
            }
        }
    }
    cublasLtMatmulPreferenceDestroy(pref);
    if (found) vis->lt_algo_cache[key] = out_algo;
    return found;
}

bool vis_run_bf16_lt_gemm(
    M5VisionModule* vis,
    const __nv_bfloat16* d_w_bf16, /* [m_rows, k_cols] row-major */
    const __nv_bfloat16* d_x_bf16, /* [n_toks, k_cols] row-major */
    __nv_bfloat16* d_y_bf16,       /* [n_toks, ld_out] row-major */
    uint32_t m_rows,
    uint32_t n_toks,
    uint32_t k_cols,
    uint32_t ld_out,
    bool accumulate,
    cudaStream_t st)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, k_cols, m_rows, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, k_cols, n_toks, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (vis_lt_lookup_or_find_algo(vis, m_rows, n_toks, k_cols, ld_out, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = accumulate ? 1.0f : 0.0f;
            const cublasStatus_t status = cublasLtMatmul(
                vis->lt_handle,
                desc,
                &alpha,
                d_w_bf16, layA,
                d_x_bf16, layB,
                &beta,
                d_y_bf16, layC,
                d_y_bf16, layD,
                &algo,
                vis->d_lt_workspace,
                vis->lt_ws_bytes,
                st);
            ok = (status == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    return ok;
}

void vis_linear_bf16(
    M5VisionModule* vis,
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t st)
{
    const bool aligned = ((((uintptr_t)X | (uintptr_t)W.data | (uintptr_t)Y) & 15u) == 0u);
    const bool shapes_ok = (T >= 1u && W.rows >= 16u && W.cols >= 16u && ((W.cols & 7u) == 0u));

    if (aligned && shapes_ok && ensure_vision_lt(vis, st)) {
        if (W.format == M5_WEIGHT_BF16) {
            if (vis_run_bf16_lt_gemm(
                    vis,
                    reinterpret_cast<const __nv_bfloat16*>(W.data),
                    X, Y,
                    W.rows, T, W.cols, W.rows,
                    accumulate, st)) {
                return;
            }
        } else if ((W.format == M5_WEIGHT_MXFP8 && ((W.cols & 31u) == 0u) && W.scale != nullptr) ||
                   ((W.format == M5_WEIGHT_FP8_TENSOR ||
                     W.format == M5_WEIGHT_FP8_CHANNEL ||
                     W.format == M5_WEIGHT_FP8_BLOCK128) && ((W.cols & 15u) == 0u))) {
            const size_t total_elems = (size_t)W.rows * (size_t)W.cols;
            if (ensure_vision_dequant(vis, total_elems, st)) {
                uint32_t max_rows_per_slab = (uint32_t)(vis->dequant_cap / (size_t)W.cols);
                if (max_rows_per_slab < W.rows) {
                    max_rows_per_slab &= ~127u;
                }
                if (max_rows_per_slab > 0u) {
                    const uint32_t vec16_per_row = W.cols >> 4;
                    const uint32_t grid_x        = (vec16_per_row + 255u) / 256u;
                    bool all_ok = true;
                    for (uint32_t row_off = 0u; row_off < W.rows; row_off += max_rows_per_slab) {
                        const uint32_t chunk_rows = std::min(W.rows - row_off, max_rows_per_slab);
                        const dim3     grid(grid_x, chunk_rows);
                        if (W.format == M5_WEIGHT_MXFP8) {
                            k_vis_mxfp8_to_bf16_vec<<<grid, 256u, 0, st>>>(
                                reinterpret_cast<const uint8_t*>(W.data), W.scale,
                                vis->d_dequant_buf, row_off, chunk_rows, W.cols);
                        } else if (W.format == M5_WEIGHT_FP8_TENSOR) {
                            k_vis_fp8_to_bf16_vec<M5_WEIGHT_FP8_TENSOR><<<grid, 256u, 0, st>>>(
                                reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2,
                                vis->d_dequant_buf, row_off, chunk_rows, W.cols);
                        } else if (W.format == M5_WEIGHT_FP8_CHANNEL) {
                            k_vis_fp8_to_bf16_vec<M5_WEIGHT_FP8_CHANNEL><<<grid, 256u, 0, st>>>(
                                reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                                vis->d_dequant_buf, row_off, chunk_rows, W.cols);
                        } else {
                            k_vis_fp8_to_bf16_vec<M5_WEIGHT_FP8_BLOCK128><<<grid, 256u, 0, st>>>(
                                reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                                vis->d_dequant_buf, row_off, chunk_rows, W.cols);
                        }
                        if (!vis_run_bf16_lt_gemm(
                                vis,
                                vis->d_dequant_buf,
                                X,
                                Y + row_off,
                                chunk_rows, T, W.cols, W.rows,
                                accumulate, st)) {
                            all_ok = false;
                            break;
                        }
                    }
                    if (all_ok) return;
                }
            }
        }
    }

    launch_linear_bf16(X, W, Y, T, accumulate, st);
}

void launch_pixtral_bidir_attn(
    const __nv_bfloat16* d_q,
    const __nv_bfloat16* d_k,
    const __nv_bfloat16* d_v,
    __nv_bfloat16* d_attn,
    uint32_t N,
    uint32_t n_heads,
    uint32_t head_dim,
    float attn_scale,
    cudaStream_t st)
{
    const float scale_log2e = attn_scale * 1.4426950408889634074f;
    if (head_dim == 128u) {
        constexpr uint32_t HD = 128u;
        constexpr uint32_t BC = 64u;
        constexpr size_t smem = 2u * BC * (HD + 8u) * sizeof(__nv_bfloat16);
        const dim3 grid((N + 63u) / 64u, n_heads);
        pixtral_bidir_attn_mma_kernel<HD, BC><<<grid, 128u, smem, st>>>(
            d_q, d_k, d_v, d_attn, N, n_heads, scale_log2e);
    } else if (head_dim == 64u) {
        constexpr uint32_t HD = 64u;
        constexpr uint32_t BC = 64u;
        constexpr size_t smem = 2u * BC * (HD + 8u) * sizeof(__nv_bfloat16);
        const dim3 grid((N + 63u) / 64u, n_heads);
        pixtral_bidir_attn_mma_kernel<HD, BC><<<grid, 128u, smem, st>>>(
            d_q, d_k, d_v, d_attn, N, n_heads, scale_log2e);
    } else if (head_dim == 32u) {
        constexpr uint32_t HD = 32u;
        constexpr uint32_t BC = 32u;
        constexpr size_t smem = 2u * BC * (HD + 8u) * sizeof(__nv_bfloat16);
        const dim3 grid((N + 63u) / 64u, n_heads);
        pixtral_bidir_attn_mma_kernel<HD, BC><<<grid, 128u, smem, st>>>(
            d_q, d_k, d_v, d_attn, N, n_heads, scale_log2e);
    } else {
        const uint32_t D_pad = (head_dim + 7u) & ~7u;
        const size_t smem = 2u * 32u * D_pad * sizeof(__nv_bfloat16);
        const dim3 grid((N + 3u) / 4u, n_heads);
        pixtral_bidir_attn_tiled_fallback_kernel<<<grid, 128u, smem, st>>>(
            d_q, d_k, d_v, d_attn, N, n_heads, head_dim, attn_scale);
    }
}

} /* anonymous namespace */

/* ============================================================================
 * 7. Public C++ API
 * ============================================================================ */

M5VisionModule* m5_vision_create(const char* model_dir,
                                 const M5ModelConfig& cfg,
                                 bool vision_fp8) {
    if (!model_dir || !cfg.has_vision_config) return nullptr;
    const auto t0 = std::chrono::steady_clock::now();

    M5SafetensorsReader reader;
    std::string err;
    if (!reader.open(model_dir, err)) return nullptr;
    const auto t_xfer0 = std::chrono::steady_clock::now();

    if (!reader.find_vision("vision_tower.patch_conv.weight")) {
        return nullptr; /* No vision weights in this checkpoint */
    }

    M5VisionModule* vis = new M5VisionModule();
    vis->vision_fp8     = vision_fp8;
    vis->text_H         = cfg.hidden_size;
    vis->vis_H          = cfg.vision_hidden_size;
    vis->vis_I          = cfg.vision_intermediate_size;
    vis->num_layers     = cfg.vision_num_layers;
    vis->num_heads      = cfg.vision_num_heads;
    vis->head_dim       = cfg.vision_hidden_size / cfg.vision_num_heads;
    vis->patch_size     = cfg.vision_patch_size;
    vis->patch_dim      = 3u * vis->patch_size * vis->patch_size;
    vis->patch_dim_pad  = (vis->patch_dim + 15u) & ~15u;
    vis->spatial_merge  = cfg.vision_spatial_merge;
    vis->rope_theta     = cfg.vision_rope_theta;
    vis->norm_eps       = cfg.projector_norm_eps;
    vis->gelu_tanh      = cfg.projector_gelu_tanh;
    vis->interleaved_rope = (reader.find_vision("vision_tower.transformer.layers.0.attention.wq.weight") != nullptr);

    if (const char* prof = std::getenv("SPARKLES_VISION_PROFILE")) {
        if (prof[0] != '\0' && prof[0] != '0') {
            vis->profile_enabled = true;
            if (cudaEventCreate(&vis->ev_prof_start) != cudaSuccess ||
                cudaEventCreate(&vis->ev_prof_stop) != cudaSuccess) {
                vis->profile_enabled = false;
            }
        }
    }

    VisLoadPlan plan;
    bool ok = plan.queue_linear(vis, reader, "vision_tower.patch_conv",
                                vis->vis_H, vis->patch_dim, vis->patch_dim_pad,
                                /*allow_fp8=*/false, vis->patch_conv) &&
              plan.queue_bf16_1d(vis, reader.find_vision("vision_tower.ln_pre.weight"), vis->ln_pre_w);

    vis->layers.resize(vis->num_layers);
    for (uint32_t l = 0u; l < vis->num_layers && ok; ++l) {
        M5VisionLayer& vl = vis->layers[l];
        const std::string lp = "vision_tower.transformer.layers." + std::to_string(l);
        ok = plan.queue_bf16_1d(vis, reader.find_vision(lp + ".attention_norm.weight"), vl.attn_norm_w);
        if (ok) {
            if (reader.find_vision(lp + ".attention.qkv_proj.weight")) {
                vl.fused_qkv = true;
                vis->has_any_fused_qkv = true;
                ok = plan.queue_linear(vis, reader, lp + ".attention.qkv_proj",
                                       3u * vis->vis_H, vis->vis_H, vis->vis_H,
                                       /*allow_fp8=*/true, vl.qkv_proj);
            } else {
                vl.fused_qkv = false;
                ok = plan.queue_linear_any(vis, reader, lp + ".attention.q_proj", lp + ".attention.wq",
                                           vis->vis_H, vis->vis_H, true, vl.q_proj) &&
                     plan.queue_linear_any(vis, reader, lp + ".attention.k_proj", lp + ".attention.wk",
                                           vis->vis_H, vis->vis_H, true, vl.k_proj) &&
                     plan.queue_linear_any(vis, reader, lp + ".attention.v_proj", lp + ".attention.wv",
                                           vis->vis_H, vis->vis_H, true, vl.v_proj);
            }
            ok = ok &&
                 plan.queue_linear_any(vis, reader, lp + ".attention.o_proj", lp + ".attention.wo",
                                       vis->vis_H, vis->vis_H, true, vl.o_proj) &&
                 plan.queue_bf16_1d(vis, reader.find_vision(lp + ".ffn_norm.weight"), vl.ffn_norm_w) &&
                 plan.queue_linear_any(vis, reader, lp + ".feed_forward.gate_proj", lp + ".feed_forward.w1",
                                       vis->vis_I, vis->vis_H, true, vl.gate_proj) &&
                 plan.queue_linear_any(vis, reader, lp + ".feed_forward.up_proj", lp + ".feed_forward.w3",
                                       vis->vis_I, vis->vis_H, true, vl.up_proj) &&
                 plan.queue_linear_any(vis, reader, lp + ".feed_forward.down_proj", lp + ".feed_forward.w2",
                                       vis->vis_H, vis->vis_I, true, vl.down_proj);
        }
    }

    const uint32_t merged_in = vis->spatial_merge * vis->spatial_merge * vis->vis_H;
    const StTensorInfo* pn = reader.find_vision("multi_modal_projector.norm.weight");
    if (!pn) pn = reader.find_vision("multi_modal_projector.pre_mm_projector_norm.weight");
    if (pn && pn->numel() != vis->vis_H) {
        std::fprintf(stderr,
                     "[m5_vision] invalid projector norm %s: expected %u elements, got %zu\n",
                     pn->name.c_str(), vis->vis_H, pn->numel());
        ok = false;
    }
    ok = ok &&
         plan.queue_bf16_1d(vis, pn, vis->proj_norm_w) &&
         plan.queue_linear_any(vis, reader,
                               "multi_modal_projector.patch_merger.merging_layer",
                               "vision_tower.patch_merger.merging_layer",
                               vis->vis_H, merged_in, true, vis->merging_layer) &&
         (plan.queue_linear_any(vis, reader,
                                "multi_modal_projector.linear_1",
                                "multi_modal_projector.w_in",
                                vis->text_H, vis->vis_H, true, vis->linear_1) ||
          plan.queue_linear(vis, reader, "multi_modal_projector.vision_language_projection.0",
                            vis->text_H, vis->vis_H, vis->vis_H, true, vis->linear_1)) &&
         (plan.queue_linear_any(vis, reader,
                                "multi_modal_projector.linear_2",
                                "multi_modal_projector.w_out",
                                vis->text_H, vis->text_H, true, vis->linear_2) ||
          plan.queue_linear(vis, reader, "multi_modal_projector.vision_language_projection.2",
                            vis->text_H, vis->text_H, vis->text_H, true, vis->linear_2));

    if (ok) {
        if (const StTensorInfo* b1 = reader.find_vision("multi_modal_projector.linear_1.bias")) {
            ok = plan.queue_bf16_1d(vis, b1, vis->linear_1_bias);
        }
    }
    if (ok) {
        if (const StTensorInfo* b2 = reader.find_vision("multi_modal_projector.linear_2.bias")) {
            ok = plan.queue_bf16_1d(vis, b2, vis->linear_2_bias);
        }
    }

    if (ok) {
        ok = plan.execute(vis, reader);
    }

    if (!ok) {
        std::fprintf(stderr, "[m5_vision] warning: incomplete Pixtral vision weights in %s, disabling vision\n", model_dir);
        m5_vision_destroy(vis);
        return nullptr;
    }

    /* Pre-initialize cuBLASLt handle & workspace so the first image has zero cold-init stall. */
    (void)ensure_vision_lt(vis, nullptr);

    vis->ready = true;
    const auto t_end = std::chrono::steady_clock::now();
    const double load_s = std::chrono::duration<double>(t_end - t0).count();
    const double xfer_s = std::chrono::duration<double>(t_end - t_xfer0).count();
    std::fprintf(stderr, "[m5_vision] loaded %u-layer Pixtral ViT (%s, %.3f GiB) in %.3fs (xfer=%.3fs)\n",
                 vis->num_layers, vis->vision_fp8 ? "MXFP8" : "BF16",
                 (double)vis->weight_bytes / (1024.0 * 1024.0 * 1024.0), load_s, xfer_s);
    return vis;
}

void m5_vision_destroy(M5VisionModule* vis) {
    if (!vis) return;
    int dev = 0;
    const bool live = (cudaGetDevice(&dev) != cudaErrorCudartUnloading);
    if (live) {
        cudaDeviceSynchronize();
        if (vis->ev_prof_start) { cudaEventDestroy(vis->ev_prof_start); vis->ev_prof_start = nullptr; }
        if (vis->ev_prof_stop)  { cudaEventDestroy(vis->ev_prof_stop);  vis->ev_prof_stop  = nullptr; }
        for (auto& e : vis->lru_list) {
            if (e.d_embeds) cudaFree(e.d_embeds);
        }
        if (vis->d_scratch_arena) { cudaFree(vis->d_scratch_arena); vis->d_scratch_arena = nullptr; }
        if (vis->d_dequant_buf)   { cudaFree(vis->d_dequant_buf);   vis->d_dequant_buf   = nullptr; }
        if (vis->d_lt_workspace)  { cudaFree(vis->d_lt_workspace);  vis->d_lt_workspace  = nullptr; }
        if (vis->lt_handle)       { cublasLtDestroy(vis->lt_handle); vis->lt_handle      = nullptr; }
        if (vis->d_weight_slab)   { cudaFree(vis->d_weight_slab);   vis->d_weight_slab   = nullptr; }
        for (void* p : vis->gpu_allocs) { if (p) cudaFree(p); }
    }
    vis->lru_list.clear();
    vis->lru_map.clear();
    vis->lt_algo_cache.clear();
    vis->gpu_allocs.clear();
    vis->scratch_arena_bytes = 0u;
    vis->dequant_bytes       = 0u;
    vis->dequant_cap         = 0u;
    vis->lt_ws_bytes         = 0u;
    vis->weight_bytes        = 0u;
    vis->cache_bytes         = 0u;
    delete vis;
}

bool   m5_vision_is_ready(const M5VisionModule* vis) { return vis && vis->ready; }
bool   m5_vision_is_fp8(const M5VisionModule* vis)   { return vis && vis->ready && vis->vision_fp8; }
double m5_vision_last_encode_ms(const M5VisionModule* vis) { return vis ? vis->last_encode_ms : 0.0; }

double m5_vision_gpu_allocated_gb(const M5VisionModule* vis) {
    if (!vis) return 0.0;
    const size_t total = vis->weight_bytes + vis->scratch_arena_bytes +
                         vis->lt_ws_bytes + vis->dequant_bytes + vis->cache_bytes;
    return (double)total / (1024.0 * 1024.0 * 1024.0);
}

bool m5_vision_encode_to_gpu(M5VisionModule* vis,
                             const sparkles::ImageSpanPayload& payload,
                             void* d_out_bf16,
                             uint32_t* out_num_tokens,
                             void* cuda_stream_ptr) {
    if (!vis || !vis->ready || !d_out_bf16 || !payload.backend_data) return false;
    const auto* prep = static_cast<const M5PreprocessedImage*>(payload.backend_data.get());
    if (!prep || prep->patches_f32.empty()) return false;

    cudaStream_t st = static_cast<cudaStream_t>(cuda_stream_ptr);
    const uint32_t n_merged = prep->num_img_tokens;

    /* 1. LRU GPU Cache lookup */
    auto it = vis->lru_map.find(prep->content_hash);
    if (it != vis->lru_map.end()) {
        vis->lru_list.splice(vis->lru_list.begin(), vis->lru_list, it->second);
        cudaMemcpyAsync(d_out_bf16, it->second->d_embeds,
                        (size_t)it->second->num_tokens * vis->text_H * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
        if (out_num_tokens) *out_num_tokens = it->second->num_tokens;
        vis->last_encode_ms = 0.0;
        if (vis->profile_enabled) {
            std::fprintf(stderr, "[m5_vision] encode %ux%u (%u tokens): 0.00 ms (cache=HIT)\n",
                         prep->resized_w, prep->resized_h, it->second->num_tokens);
        }
        return true;
    }

    /* 2. Ensure persistent reusable GPU scratch arena (0 per-image cudaMalloc/cudaFree) */
    const uint32_t gh = prep->patch_grid_h;
    const uint32_t gw = prep->patch_grid_w;
    const uint32_t N  = gh * gw;
    const uint32_t V  = vis->vis_H;
    const uint32_t I  = vis->vis_I;
    const uint32_t S  = vis->spatial_merge;

    VisScratchViews sc{};
    if (!ensure_vision_scratch(vis, N, n_merged, st, sc)) {
        return false;
    }

    if (vis->profile_enabled && vis->ev_prof_start) {
        cudaEventRecord(vis->ev_prof_start, st);
    }

    /* 3. Upload patches -> Patch Conv2d (cuBLASLt) -> ln_pre */
    cudaMemcpyAsync(sc.d_patches_f32, prep->patches_f32.data(),
                    prep->patches_f32.size() * sizeof(float), cudaMemcpyHostToDevice, st);
    {
        const dim3 pg((vis->patch_dim_pad + 255u) / 256u, N);
        f32_to_bf16_pad_kernel<<<pg, 256u, 0, st>>>(
            sc.d_patches_f32, sc.d_patches, N, vis->patch_dim, vis->patch_dim_pad);
    }

    vis_linear_bf16(vis, sc.d_patches, vis->patch_conv, sc.d_norm, N, false, st);
    launch_rmsnorm_bf16(sc.d_norm, vis->ln_pre_w, sc.d_x, N, V, vis->norm_eps, st);

    /* 4. Pixtral Transformer Blocks (cuBLASLt + SM121 HMMA FlashAttention + beta=1 residual) */
    const float attn_scale = 1.0f / std::sqrt((float)vis->head_dim);
    const dim3 rope_grid(vis->num_heads, N);
    const size_t total_ni = (size_t)N * I;
    const bool swiglu_vec8 = ((total_ni & 7u) == 0u);

    for (uint32_t l = 0u; l < vis->num_layers; ++l) {
        const M5VisionLayer& vl = vis->layers[l];
        launch_rmsnorm_bf16(sc.d_x, vl.attn_norm_w, sc.d_norm, N, V, vis->norm_eps, st);
        if (vl.fused_qkv) {
            vis_linear_bf16(vis, sc.d_norm, vl.qkv_proj, sc.d_qkv, N, false, st);
            if ((V & 7u) == 0u) {
                const uint32_t v8 = V >> 3;
                split_qkv_vision_vec8_kernel<<<dim3((3u * v8 + 255u) / 256u, N), 256u, 0, st>>>(
                    sc.d_qkv, sc.d_q, sc.d_k, sc.d_v, N, V);
            } else {
                split_qkv_vision_scalar_kernel<<<dim3((3u * V + 255u) / 256u, N), 256u, 0, st>>>(
                    sc.d_qkv, sc.d_q, sc.d_k, sc.d_v, N, V);
            }
        } else {
            vis_linear_bf16(vis, sc.d_norm, vl.q_proj, sc.d_q, N, false, st);
            vis_linear_bf16(vis, sc.d_norm, vl.k_proj, sc.d_k, N, false, st);
            vis_linear_bf16(vis, sc.d_norm, vl.v_proj, sc.d_v, N, false, st);
        }

        pixtral_2d_rope_kernel<<<rope_grid, vis->head_dim / 2u, 0, st>>>(
            sc.d_q, sc.d_k, gh, gw, vis->num_heads, vis->head_dim, vis->rope_theta, vis->interleaved_rope);

        launch_pixtral_bidir_attn(
            sc.d_q, sc.d_k, sc.d_v, sc.d_attn, N, vis->num_heads, vis->head_dim, attn_scale, st);

        /* Fused o_proj + residual add directly into sc.d_x (beta = 1.0f) */
        vis_linear_bf16(vis, sc.d_attn, vl.o_proj, sc.d_x, N, /*accumulate=*/true, st);

        launch_rmsnorm_bf16(sc.d_x, vl.ffn_norm_w, sc.d_norm, N, V, vis->norm_eps, st);
        vis_linear_bf16(vis, sc.d_norm, vl.gate_proj, sc.d_gate, N, false, st);
        vis_linear_bf16(vis, sc.d_norm, vl.up_proj,   sc.d_up,   N, false, st);
        if (swiglu_vec8) {
            const size_t n8 = total_ni >> 3;
            swiglu_bf16_inplace_vec8_kernel<<<(uint32_t)((n8 + 255u) / 256u), 256u, 0, st>>>(
                sc.d_gate, sc.d_up, n8);
        } else {
            swiglu_bf16_inplace_scalar_kernel<<<(uint32_t)((total_ni + 255u) / 256u), 256u, 0, st>>>(
                sc.d_gate, sc.d_up, total_ni);
        }
        /* Fused down_proj + residual add directly into sc.d_x (beta = 1.0f) */
        vis_linear_bf16(vis, sc.d_gate, vl.down_proj, sc.d_x, N, /*accumulate=*/true, st);
    }

    /* 5. Mistral3 Spatial Merger + 2-layer GELU Projector */
    launch_rmsnorm_bf16(sc.d_x, vis->proj_norm_w, sc.d_norm, N, V, vis->norm_eps, st);
    {
        const dim3 mg_grid((S * S * V + 255u) / 256u, n_merged);
        spatial_merge_concat_kernel<<<mg_grid, 256u, 0, st>>>(sc.d_norm, sc.d_merged_cat, gh, gw, S, V);
    }
    vis_linear_bf16(vis, sc.d_merged_cat, vis->merging_layer, sc.d_merged, n_merged, false, st);
    vis_linear_bf16(vis, sc.d_merged, vis->linear_1, sc.d_lin1, n_merged, false, st);
    {
        const dim3 g1((vis->text_H + 255u) / 256u, n_merged);
        add_bias_gelu_kernel<<<g1, 256u, 0, st>>>(
            sc.d_lin1, vis->linear_1_bias, n_merged, vis->text_H, /*apply_gelu=*/true, vis->gelu_tanh);
    }
    vis_linear_bf16(vis, sc.d_lin1, vis->linear_2, static_cast<__nv_bfloat16*>(d_out_bf16), n_merged, false, st);
    if (vis->linear_2_bias) {
        const dim3 g2((vis->text_H + 255u) / 256u, n_merged);
        add_bias_gelu_kernel<<<g2, 256u, 0, st>>>(
            static_cast<__nv_bfloat16*>(d_out_bf16), vis->linear_2_bias, n_merged, vis->text_H,
            /*apply_gelu=*/false, false);
    }

    if (vis->profile_enabled && vis->ev_prof_stop) {
        cudaEventRecord(vis->ev_prof_stop, st);
        cudaEventSynchronize(vis->ev_prof_stop);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, vis->ev_prof_start, vis->ev_prof_stop);
        vis->last_encode_ms = (double)ms;
        std::fprintf(stderr, "[m5_vision] encode %ux%u (%u patches -> %u tokens, %s): %.2f ms (cache=MISS)\n",
                     prep->resized_w, prep->resized_h, N, n_merged,
                     vis->vision_fp8 ? "MXFP8" : "BF16", ms);
    }

    /* 6. Insert into LRU GPU Cache */
    const size_t embed_bytes = (size_t)n_merged * vis->text_H * sizeof(__nv_bfloat16);
    __nv_bfloat16* d_cached = nullptr;
    if (cudaMalloc(&d_cached, embed_bytes) == cudaSuccess) {
        cudaMemcpyAsync(d_cached, d_out_bf16, embed_bytes, cudaMemcpyDeviceToDevice, st);
        if (vis->lru_list.size() >= M5VisionModule::kMaxCacheEntries) {
            const auto& victim = vis->lru_list.back();
            vis->lru_map.erase(victim.hash);
            if (victim.d_embeds) {
                cudaStreamSynchronize(st);
                cudaFree(victim.d_embeds);
                vis->cache_bytes -= victim.nbytes;
            }
            vis->lru_list.pop_back();
        }
        vis->lru_list.push_front(VisionCacheEntry{prep->content_hash, n_merged, embed_bytes, d_cached});
        vis->lru_map[prep->content_hash] = vis->lru_list.begin();
        vis->cache_bytes += embed_bytes;
    }

    if (out_num_tokens) *out_num_tokens = n_merged;
    return true;
}
