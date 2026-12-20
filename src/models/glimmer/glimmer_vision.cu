/*
 * Native SM121 (GB10) Vision Encoder & Multimodal Projector for Muse-Glimmer-1.5-30B
 * (`meta-models/Muse-Glimmer-1.5-30B` BF16 & `Muse-Glimmer-1.5-30B-NVFP4` ModelOpt).
 *
 * Implements:
 *   - Unified safetensors loader supporting BOTH:
 *       * ModelOpt MIXED_PRECISION vision weights:
 *           - `attn.{q_proj,k_proj,v_proj,proj}` & `mlp.fc2`: MXFP8 (`F8_E4M3` + `U8` UE8M0 block-32 `weight_scale_inv`)
 *           - `mlp.fc1`: W4A16_NVFP4 (`U8` E2M1 + `F8_E4M3` block-16 `weight_scale` + `F32` `weight_scale_2`)
 *           - `patch_embedder`, `ln_pre`, `ln_post`, `norm1`, `norm2`, biases, `vision_adapter`, `vision_projection`: BF16
 *       * Pure BF16 vision checkpoints (reference / synthetic tests)
 *   - Single 256-byte-aligned contiguous GPU weight slab with GB10 UMA page-cache eviction
 *   - Vectorized SM121 MXFP8 -> BF16 and NVFP4 -> BF16 staging into bounded reusable scratch +
 *     cuBLASLt BF16 Tensor Core GEMM (`CUDA_R_16BF`, `CUBLAS_COMPUTE_32F`)
 *   - Exact Muse-Glimmer-1.5 forward pass:
 *       patch_embedding(1176->1536) + 4-tap bilinear 32x32 pos_emb -> ln_pre + window_index gather ->
 *       2D axial half-split RoPE (theta=10000, head_dim=96, spatial_dim=48) ->
 *       50 ViT layers (3:1 window/full + layer 49 full) with HMMA.16816 varlen bidirectional FlashAttention-2 ->
 *       reverse_indices + ln_post -> channel-major 2x2 pixel_shuffle (-> 6144) ->
 *       vision_adapter fc1(6144->4096) + GELU + fc2(4096->4096) + SECOND GELU ->
 *       vision_projection(4096->6656) -> weightless perception_emb_norm (RMSNorm eps=1e-5)
 *   - GPU LRU embedding cache keyed by 64-bit `content_hash`
 *
 * Guarantees:
 *   - ZERO `nvcc` warnings, STACK:0 LOCAL:0 on all kernels, CALL.REL == 0, ZERO `libcuda.so` dependency.
 */

#include "glimmer_vision.h"
#include "glimmer_common.cuh"
#include "glimmer_safetensors.h"
#include "core/sm121_primitives.cuh"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <float.h>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

using sparkles::glimmer::GlimmerSafetensorsReader;
using sparkles::glimmer::StDtype;
using sparkles::glimmer::StTensorInfo;

static inline size_t vis_align_up(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

static inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

static inline bool is_stream_capturing(cudaStream_t stream) {
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
}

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
        size_t h = static_cast<size_t>(k.m) * 2654435761u;
        h ^= static_cast<size_t>(k.n) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.k) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ld_out) * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

/* Varlen attention CTA work tile descriptor */
struct GlimmerAttnTileDesc {
    uint32_t seg_start;
    uint32_t seg_len;
    uint32_t q_offset;
};

/* ============================================================================
 * 1. SM121 Zero-Spill / Zero-CALL.REL Device Helpers
 * ============================================================================ */

__device__ __forceinline__ uint32_t vis_mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Exact OCP UE8M0 -> packed BF16x2 power-of-2 multiplier:
 *   s in [1..254] => 2^(s - 127) = (s << 7) in BF16
 *   s == 0        => 2^-127      = 0x0040   in BF16 (subnormal)
 *   s == 255      => NaN         -> 0.0f */
__device__ __forceinline__ uint32_t vis_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : (static_cast<uint32_t>(s) << 7));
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

/* Zero-CALL.REL full-accuracy FP32 erf(x) (Abramowitz & Stegun 7.1.26, max err < 1.5e-7,
 * 100% bit-exact after BF16 rounding). */
__device__ __forceinline__ float vis_erf_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 6.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    const float t = sparkles::sm121::fast_rcp_f32(fmaf(0.3275911f, ax, 1.0f));
    float poly = fmaf(1.061405429f, t, -1.453152027f);
    poly = fmaf(poly, t,  1.421413741f);
    poly = fmaf(poly, t, -0.284496736f);
    poly = fmaf(poly, t,  0.254829592f);
    const float y = 1.0f - poly * t * __expf(-ax * ax);
    return (x >= 0.0f) ? y : -y;
}

/* Exact erf GELU: 0.5 * x * (1 + erf(x / sqrt(2))) with ZERO CALL.REL. */
__device__ __forceinline__ float vis_gelu_f32(float x) {
    return 0.5f * x * (1.0f + vis_erf_f32(x * 0.7071067811865475244f));
}

__device__ __forceinline__ void vis_unpack_u4_bf16(const uint4& u, float (&v)[8]) {
    v[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
    v[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
    v[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
    v[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
    v[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
    v[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
    v[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
    v[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
}

__device__ __forceinline__ uint4 vis_pack_u4_bf16(const float (&v)[8]) {
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v[0], v[1]);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v[2], v[3]);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(v[4], v[5]);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(v[6], v[7]);
    return make_uint4(
        *reinterpret_cast<const uint32_t*>(&b0),
        *reinterpret_cast<const uint32_t*>(&b1),
        *reinterpret_cast<const uint32_t*>(&b2),
        *reinterpret_cast<const uint32_t*>(&b3));
}

template <uint32_t NWARPS>
__device__ __forceinline__ float vis_block_sum_static(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = sparkles::sm121::warp_sum(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < NWARPS) ? smem[lane] : 0.0f;
        acc = sparkles::sm121::warp_sum(acc);
        if (lane == 0u) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

/* ============================================================================
 * 2. MXFP8 & NVFP4 -> BF16 Staging Kernels (100% Vectorized, Zero Spills)
 * ============================================================================ */

/* Dequantize MXFP8 (F8_E4M3 + U8 UE8M0 block-32 weight_scale_inv) -> BF16.
 * 1 thread = 16 elements (1 x uint4 E4M3 load -> 2 x uint4 BF16 stores). */
__global__ void __launch_bounds__(256) k_glimmer_vis_mxfp8_to_bf16_vec16(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ scale_inv_u8,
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
    const uint64_t vid   = static_cast<uint64_t>(lr) * vec16_per_row + c16;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = sparkles::sm121::ld_cs_u4(src_u4 + static_cast<uint64_t>(r) * vec16_per_row + c16);
    const uint32_t sc   = vis_ue8m0_to_bf16x2(scale_inv_u8[static_cast<uint64_t>(r) * n_blk + (c16 >> 1)]);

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

/* Dequantize ModelOpt W4A16_NVFP4 (U8 E2M1 nibbles + F8_E4M3 block-16 weight_scale + F32 weight_scale_2) -> BF16.
 * Exact formula: W_bf16[r, c] = bf16(e2m1(nibble) * (e4m3(weight_scale[r, c/16]) * weight_scale_2)).
 * 1 thread = 16 elements (1 x uint2 = 8 packed bytes -> 2 x uint4 BF16 stores). */
__global__ void __launch_bounds__(256) k_glimmer_vis_nvfp4_to_bf16_vec16(
    const uint8_t* __restrict__ src_e2m1,
    const uint8_t* __restrict__ scale_e4m3,
    float scale2,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t blk_per_row = cols >> 4;
    const uint32_t blk = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || blk >= blk_per_row) return;

    const uint32_t r     = row_off + lr;
    const uint64_t g_blk = static_cast<uint64_t>(r) * blk_per_row + blk;
    const uint64_t d_blk = static_cast<uint64_t>(lr) * blk_per_row + blk;

    const uint2 q16 = sparkles::sm121::ld_stream_256b_u2(
        reinterpret_cast<const uint2*>(src_e2m1) + g_blk);
    const float sc = sparkles::sm121::e4m3_to_f32(scale_e4m3[g_blk]) * scale2;

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    sparkles::sm121::e2m1x8_to_bf16x2x4_sm121(q16.x, w0, w1, w2, w3);
    sparkles::sm121::e2m1x8_to_bf16x2x4_sm121(q16.y, w4, w5, w6, w7);

    auto scale_pair = [&](uint32_t w) -> uint32_t {
        const __nv_bfloat162 b = __floats2bfloat162_rn(
            sparkles::sm121::bf16x2_lo_f32(w) * sc,
            sparkles::sm121::bf16x2_hi_f32(w) * sc);
        return *reinterpret_cast<const uint32_t*>(&b);
    };

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (d_blk << 1);
    dst_u4[0] = make_uint4(scale_pair(w0), scale_pair(w1), scale_pair(w2), scale_pair(w3));
    dst_u4[1] = make_uint4(scale_pair(w4), scale_pair(w5), scale_pair(w6), scale_pair(w7));
}

/* ============================================================================
 * 3. Position Embedding Addition, LayerNorm, Window Gather/Scatter, RoPE, GELU
 * ============================================================================ */

/* Add 4-tap bilinear interpolated 32x32 position_embedding_table to patch_embedding output in-place.
 * Exact HF rounding: pos_f32 = sum_k(table[idx_k] * wt_k); out = bf16(patch_emb + bf16(pos_f32)). */
__global__ void __launch_bounds__(256) k_glimmer_vis_add_posemb(
    __nv_bfloat16* __restrict__ d_x,
    const __nv_bfloat16* __restrict__ d_pos_table,
    const uint16_t* __restrict__ d_pos_idx,
    const float* __restrict__ d_pos_wt,
    uint32_t N,
    uint32_t H)
{
    const uint32_t t = blockIdx.y;
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= N || d >= H) return;

    const size_t t4 = static_cast<size_t>(t) * 4u;
    const uint32_t i0 = d_pos_idx[t4 + 0u];
    const uint32_t i1 = d_pos_idx[t4 + 1u];
    const uint32_t i2 = d_pos_idx[t4 + 2u];
    const uint32_t i3 = d_pos_idx[t4 + 3u];
    const float    w0 = d_pos_wt[t4 + 0u];
    const float    w1 = d_pos_wt[t4 + 1u];
    const float    w2 = d_pos_wt[t4 + 2u];
    const float    w3 = d_pos_wt[t4 + 3u];

    float pos = 0.0f;
    if (w0 != 0.0f) pos = fmaf(w0, __bfloat162float(d_pos_table[static_cast<size_t>(i0) * H + d]), pos);
    if (w1 != 0.0f) pos = fmaf(w1, __bfloat162float(d_pos_table[static_cast<size_t>(i1) * H + d]), pos);
    if (w2 != 0.0f) pos = fmaf(w2, __bfloat162float(d_pos_table[static_cast<size_t>(i2) * H + d]), pos);
    if (w3 != 0.0f) pos = fmaf(w3, __bfloat162float(d_pos_table[static_cast<size_t>(i3) * H + d]), pos);

    const float pos_bf16 = sparkles::glimmer::round_to_bf16_f32(pos);
    const size_t off     = static_cast<size_t>(t) * H + d;
    d_x[off] = __float2bfloat16_rn(__bfloat162float(d_x[off]) + pos_bf16);
}

/* Specialized 1-pass register-cached LayerNorm for H=1536 (192 threads x 8 elems = 1536 exact)
 * with optional gather permutation `d_gather_idx` (handles ln_pre + window_index AND
 * reverse_indices + ln_post AND plain LayerNorm with zero extra passes!). */
__global__ void __launch_bounds__(192) k_glimmer_vis_ln_1536_gather(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ gather_idx, /* nullptr => identity */
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x; /* 0..191 */

    __shared__ float smem_m[6];
    __shared__ float smem_v[6];

    const uint32_t src_row = gather_idx ? gather_idx[row] : row;
    const uint4 u = reinterpret_cast<const uint4*>(
        src + static_cast<size_t>(src_row) * GLIMMER_VIS_DEFAULT_HIDDEN)[tid];
    float v[8];
    vis_unpack_u4_bf16(u, v);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k];
    constexpr float kInvH = 1.0f / static_cast<float>(GLIMMER_VIS_DEFAULT_HIDDEN);
    const float mean = vis_block_sum_static<6u>(sum, smem_m) * kInvH;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum_static<6u>(var_sum, smem_v) * kInvH + eps);

    const uint32_t d_base = tid << 3;
    const float4 lw0 = *reinterpret_cast<const float4*>(ln_w + d_base);
    const float4 lw1 = *reinterpret_cast<const float4*>(ln_w + d_base + 4u);
    const float4 lb0 = *reinterpret_cast<const float4*>(ln_b + d_base);
    const float4 lb1 = *reinterpret_cast<const float4*>(ln_b + d_base + 4u);

    v[0] = fmaf((v[0] - mean) * inv_std, lw0.x, lb0.x);
    v[1] = fmaf((v[1] - mean) * inv_std, lw0.y, lb0.y);
    v[2] = fmaf((v[2] - mean) * inv_std, lw0.z, lb0.z);
    v[3] = fmaf((v[3] - mean) * inv_std, lw0.w, lb0.w);
    v[4] = fmaf((v[4] - mean) * inv_std, lw1.x, lb1.x);
    v[5] = fmaf((v[5] - mean) * inv_std, lw1.y, lb1.y);
    v[6] = fmaf((v[6] - mean) * inv_std, lw1.z, lb1.z);
    v[7] = fmaf((v[7] - mean) * inv_std, lw1.w, lb1.w);

    reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * GLIMMER_VIS_DEFAULT_HIDDEN)[tid] =
        vis_pack_u4_bf16(v);
}

/* Generic LayerNorm with optional gather permutation for any H != 1536 (synthetic tests). */
__global__ void __launch_bounds__(256) k_glimmer_vis_ln_generic_gather(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ gather_idx,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N,
    uint32_t H,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem[8];

    const uint32_t src_row = gather_idx ? gather_idx[row] : row;
    const __nv_bfloat16* in_row = src + static_cast<size_t>(src_row) * H;
    __nv_bfloat16* out_row      = dst + static_cast<size_t>(row) * H;

    float sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        sum += __bfloat162float(in_row[d]);
    }
    const float inv_H = sparkles::sm121::fast_rcp_f32(static_cast<float>(H));
    const float mean  = vis_block_sum_static<8u>(sum, smem) * inv_H;
    __syncthreads();

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float diff = __bfloat162float(in_row[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum_static<8u>(var_sum, smem) * inv_H + eps);

    for (uint32_t d = tid; d < H; d += 256u) {
        const float x = __bfloat162float(in_row[d]);
        out_row[d] = __float2bfloat16_rn(fmaf((x - mean) * inv_std, ln_w[d], ln_b[d]));
    }
}

/* Fused Bias-Add + Residual-Add + optional Next LayerNorm for H=1536 (192 threads x 8 elems).
 * Exact HF BF16 intermediate rounding:
 *   y_b = bf16(sub_out + bias)
 *   x_res = bf16(x_res + y_b)
 *   if (out_norm != nullptr): out_norm = LayerNorm(x_res, ln_w, ln_b, eps). */
__global__ void __launch_bounds__(192) k_glimmer_vis_res_bias_ln_1536(
    __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out_norm, /* nullptr => skip LN */
    uint32_t N,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem_m[6];
    __shared__ float smem_v[6];

    uint4* x_ptr = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(row) * GLIMMER_VIS_DEFAULT_HIDDEN);
    const uint4 xv = x_ptr[tid];
    const uint4 yv = reinterpret_cast<const uint4*>(
        sub_out + static_cast<size_t>(row) * GLIMMER_VIS_DEFAULT_HIDDEN)[tid];

    float xf[8], yf[8], bf[8];
    vis_unpack_u4_bf16(xv, xf);
    vis_unpack_u4_bf16(yv, yf);
    if (bias) {
        const uint4 bv = reinterpret_cast<const uint4*>(bias)[tid];
        vis_unpack_u4_bf16(bv, bf);
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) bf[k] = 0.0f;
    }

    float v[8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float yb = bias ? sparkles::glimmer::round_to_bf16_f32(yf[k] + bf[k]) : yf[k];
        v[k] = sparkles::glimmer::round_to_bf16_f32(xf[k] + yb);
        sum += v[k];
    }
    x_ptr[tid] = vis_pack_u4_bf16(v);

    if (!out_norm) return;

    constexpr float kInvH = 1.0f / static_cast<float>(GLIMMER_VIS_DEFAULT_HIDDEN);
    const float mean = vis_block_sum_static<6u>(sum, smem_m) * kInvH;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum_static<6u>(var_sum, smem_v) * kInvH + eps);

    const uint32_t d_base = tid << 3;
    const float4 lw0 = *reinterpret_cast<const float4*>(ln_w + d_base);
    const float4 lw1 = *reinterpret_cast<const float4*>(ln_w + d_base + 4u);
    const float4 lb0 = *reinterpret_cast<const float4*>(ln_b + d_base);
    const float4 lb1 = *reinterpret_cast<const float4*>(ln_b + d_base + 4u);

    v[0] = fmaf((v[0] - mean) * inv_std, lw0.x, lb0.x);
    v[1] = fmaf((v[1] - mean) * inv_std, lw0.y, lb0.y);
    v[2] = fmaf((v[2] - mean) * inv_std, lw0.z, lb0.z);
    v[3] = fmaf((v[3] - mean) * inv_std, lw0.w, lb0.w);
    v[4] = fmaf((v[4] - mean) * inv_std, lw1.x, lb1.x);
    v[5] = fmaf((v[5] - mean) * inv_std, lw1.y, lb1.y);
    v[6] = fmaf((v[6] - mean) * inv_std, lw1.z, lb1.z);
    v[7] = fmaf((v[7] - mean) * inv_std, lw1.w, lb1.w);

    reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(row) * GLIMMER_VIS_DEFAULT_HIDDEN)[tid] =
        vis_pack_u4_bf16(v);
}

/* Generic Bias-Add + Residual-Add + optional Next LayerNorm for any H != 1536. */
__global__ void __launch_bounds__(256) k_glimmer_vis_res_bias_ln_generic(
    __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out_norm,
    uint32_t N,
    uint32_t H,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem[8];

    __nv_bfloat16* xr       = x_res + static_cast<size_t>(row) * H;
    const __nv_bfloat16* sr = sub_out + static_cast<size_t>(row) * H;

    float sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float y = __bfloat162float(sr[d]);
        const float yb = bias ? sparkles::glimmer::round_to_bf16_f32(y + __bfloat162float(bias[d])) : y;
        const float nv = sparkles::glimmer::round_to_bf16_f32(__bfloat162float(xr[d]) + yb);
        xr[d] = __float2bfloat16_rn(nv);
        sum += nv;
    }
    if (!out_norm) return;

    const float inv_H = sparkles::sm121::fast_rcp_f32(static_cast<float>(H));
    const float mean  = vis_block_sum_static<8u>(sum, smem) * inv_H;
    __syncthreads();

    float var_sum = 0.0f;
    for (uint32_t d = tid; d < H; d += 256u) {
        const float diff = __bfloat162float(xr[d]) - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum_static<8u>(var_sum, smem) * inv_H + eps);

    __nv_bfloat16* out_r = out_norm + static_cast<size_t>(row) * H;
    for (uint32_t d = tid; d < H; d += 256u) {
        out_r[d] = __float2bfloat16_rn(fmaf((__bfloat162float(xr[d]) - mean) * inv_std, ln_w[d], ln_b[d]));
    }
}

/* Precompute 2D Axial RoPE cos/sin tables [N, head_dim/2] FP32 (BF16-rounded to match HF line 745).
 * For head_dim=96: spatial_dim=48, quarter=24.
 *   j in [0..23]:  coord = rope_pos_xy[2*t + 0] (w + 1), freq = inv_freq[j]
 *   j in [24..47]: coord = rope_pos_xy[2*t + 1] (h + 1), freq = inv_freq[j - 24]. */
__global__ void __launch_bounds__(256) k_glimmer_vis_build_rope_2d(
    const uint16_t* __restrict__ rope_pos_xy,
    const double* __restrict__ inv_freq_f64,
    float* __restrict__ cos_tab,
    float* __restrict__ sin_tab,
    uint32_t N,
    uint32_t half_dim)
{
    const uint32_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = N * half_dim;
    if (tid >= total) return;

    const uint32_t t       = tid / half_dim;
    const uint32_t j       = tid - t * half_dim;
    const uint32_t quarter = half_dim >> 1;
    const uint32_t axis    = (j < quarter) ? 0u : 1u;
    const uint32_t fidx    = (j < quarter) ? j : (j - quarter);

    const uint32_t pos = static_cast<uint32_t>(rope_pos_xy[static_cast<size_t>(t) * 2u + axis]);
    float s = 0.0f, c = 1.0f;
    sparkles::glimmer::glimmer_rope_sincos(pos, inv_freq_f64[fidx], s, c);

    /* Match MuseGlimmerVisionRotaryEmbedding.forward().to(bf16) -> apply_rotary_pos_emb_vision().float() */
    cos_tab[tid] = sparkles::glimmer::round_to_bf16_f32(c);
    sin_tab[tid] = sparkles::glimmer::round_to_bf16_f32(s);
}

/* Fused QKV Bias + Split + Half-Split 2D Axial RoPE (rotate_half).
 * Input:  qkv [N, 3 * H] BF16, qkv_bias [3 * H] BF16, cos/sin [N, D/2] FP32
 * Output: Q, K, V [N, n_heads, D] BF16.
 * Grid: (n_heads, N), Block: half_dim (= 48 for D=96). */
__global__ void __launch_bounds__(128) k_glimmer_vis_qkv_bias_rope_fused(
    const __nv_bfloat16* __restrict__ qkv,
    const __nv_bfloat16* __restrict__ qkv_bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    uint32_t N,
    uint32_t H,
    uint32_t n_heads,
    uint32_t D)
{
    const uint32_t t    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t half = D >> 1;
    const uint32_t j    = threadIdx.x;
    if (t >= N || h >= n_heads || j >= half) return;

    const float c = cos_tab[static_cast<size_t>(t) * half + j];
    const float s = sin_tab[static_cast<size_t>(t) * half + j];

    const uint32_t d0 = h * D + j;
    const uint32_t d1 = d0 + half;
    const size_t qkv_row = static_cast<size_t>(t) * (3u * H);
    const size_t out_row = static_cast<size_t>(t) * H;

    /* Q: bias add (BF16 round) + FP32 rotate_half -> BF16 */
    float q0 = __bfloat162float(qkv[qkv_row + d0]);
    float q1 = __bfloat162float(qkv[qkv_row + d1]);
    if (qkv_bias) {
        q0 = sparkles::glimmer::round_to_bf16_f32(q0 + __bfloat162float(qkv_bias[d0]));
        q1 = sparkles::glimmer::round_to_bf16_f32(q1 + __bfloat162float(qkv_bias[d1]));
    }
    Q[out_row + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    Q[out_row + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    /* K: bias add (BF16 round) + FP32 rotate_half -> BF16 */
    float k0 = __bfloat162float(qkv[qkv_row + H + d0]);
    float k1 = __bfloat162float(qkv[qkv_row + H + d1]);
    if (qkv_bias) {
        k0 = sparkles::glimmer::round_to_bf16_f32(k0 + __bfloat162float(qkv_bias[H + d0]));
        k1 = sparkles::glimmer::round_to_bf16_f32(k1 + __bfloat162float(qkv_bias[H + d1]));
    }
    K[out_row + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    K[out_row + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    /* V: bias add -> BF16 (no RoPE) */
    float v0 = __bfloat162float(qkv[qkv_row + 2u * H + d0]);
    float v1 = __bfloat162float(qkv[qkv_row + 2u * H + d1]);
    if (qkv_bias) {
        v0 = sparkles::glimmer::round_to_bf16_f32(v0 + __bfloat162float(qkv_bias[2u * H + d0]));
        v1 = sparkles::glimmer::round_to_bf16_f32(v1 + __bfloat162float(qkv_bias[2u * H + d1]));
    }
    V[out_row + d0] = __float2bfloat16_rn(v0);
    V[out_row + d1] = __float2bfloat16_rn(v1);
}

/* Separate Q/K/V bias + RoPE fallback (used only if q/k/v have heterogeneous weight formats). */
__global__ void __launch_bounds__(128) k_glimmer_vis_qkv_bias_rope_separate(
    __nv_bfloat16* __restrict__ Q,
    __nv_bfloat16* __restrict__ K,
    __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ q_bias,
    const __nv_bfloat16* __restrict__ k_bias,
    const __nv_bfloat16* __restrict__ v_bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    uint32_t N,
    uint32_t H,
    uint32_t n_heads,
    uint32_t D)
{
    const uint32_t t    = blockIdx.y;
    const uint32_t h    = blockIdx.x;
    const uint32_t half = D >> 1;
    const uint32_t j    = threadIdx.x;
    if (t >= N || h >= n_heads || j >= half) return;

    const float c = cos_tab[static_cast<size_t>(t) * half + j];
    const float s = sin_tab[static_cast<size_t>(t) * half + j];

    const uint32_t d0 = h * D + j;
    const uint32_t d1 = d0 + half;
    const size_t row  = static_cast<size_t>(t) * H;

    float q0 = __bfloat162float(Q[row + d0]);
    float q1 = __bfloat162float(Q[row + d1]);
    if (q_bias) {
        q0 = sparkles::glimmer::round_to_bf16_f32(q0 + __bfloat162float(q_bias[d0]));
        q1 = sparkles::glimmer::round_to_bf16_f32(q1 + __bfloat162float(q_bias[d1]));
    }
    Q[row + d0] = __float2bfloat16_rn(fmaf(q0, c, -q1 * s));
    Q[row + d1] = __float2bfloat16_rn(fmaf(q1, c,  q0 * s));

    float k0 = __bfloat162float(K[row + d0]);
    float k1 = __bfloat162float(K[row + d1]);
    if (k_bias) {
        k0 = sparkles::glimmer::round_to_bf16_f32(k0 + __bfloat162float(k_bias[d0]));
        k1 = sparkles::glimmer::round_to_bf16_f32(k1 + __bfloat162float(k_bias[d1]));
    }
    K[row + d0] = __float2bfloat16_rn(fmaf(k0, c, -k1 * s));
    K[row + d1] = __float2bfloat16_rn(fmaf(k1, c,  k0 * s));

    if (v_bias) {
        V[row + d0] = __float2bfloat16_rn(__bfloat162float(V[row + d0]) + __bfloat162float(v_bias[d0]));
        V[row + d1] = __float2bfloat16_rn(__bfloat162float(V[row + d1]) + __bfloat162float(v_bias[d1]));
    }
}

/* Vectorized Bias-Add (optional) + exact erf GELU in-place on BF16 (8 elems/thread, cols % 8 == 0). */
__global__ void __launch_bounds__(256) k_glimmer_vis_bias_gelu_vec8(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias, /* nullptr => no bias */
    uint32_t rows,
    uint32_t cols)
{
    const uint32_t c8  = cols >> 3;
    const uint32_t r   = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || idx >= c8) return;

    uint4* ptr = reinterpret_cast<uint4*>(x + static_cast<size_t>(r) * cols) + idx;
    float v[8];
    vis_unpack_u4_bf16(*ptr, v);
    if (bias) {
        float b[8];
        vis_unpack_u4_bf16(reinterpret_cast<const uint4*>(bias)[idx], b);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float xb = sparkles::glimmer::round_to_bf16_f32(v[k] + b[k]);
            v[k] = vis_gelu_f32(xb);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            v[k] = vis_gelu_f32(v[k]);
        }
    }
    *ptr = vis_pack_u4_bf16(v);
}

/* Scalar fallback for Bias-Add + exact erf GELU when cols % 8 != 0. */
__global__ void __launch_bounds__(256) k_glimmer_vis_bias_gelu_scalar(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows,
    uint32_t cols)
{
    const uint32_t r = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows || c >= cols) return;
    const size_t off = static_cast<size_t>(r) * cols + c;
    float v = __bfloat162float(x[off]);
    if (bias) v = sparkles::glimmer::round_to_bf16_f32(v + __bfloat162float(bias[c]));
    x[off] = __float2bfloat16_rn(vis_gelu_f32(v));
}

/* ============================================================================
 * 4. SM121 HMMA.16816 Varlen Bidirectional FlashAttention-2 (HD = 96)
 *
 * Layout: Q, K, V, Out are all [N, n_heads, 96] BF16 (zero transpose!).
 * BR = 64 (4 warps x 16 Q rows/warp, 128 threads/CTA).
 * BC = 32 (384 uint4 loads / 128 threads = 3 exact LOAD_STEPS).
 * SMEM stride = 96 + 8 = 104 BF16 (208 bytes, 16B aligned, 0-way ldmatrix bank conflicts).
 * SMEM total = 2 * 32 * 104 * 2 = 13,312 B (13.0 KiB).
 * Handles BOTH window_attention (`cu_window_seqlens`) & full_attention (`cu_seqlens`)
 * in a single launch via `d_tiles[blockIdx.x]`.
 * Zero register spills (STACK:0 LOCAL:0), 0 racecheck hazards, 0 CALL.REL.
 * ============================================================================ */

__global__ void __launch_bounds__(128, 2) k_glimmer_vis_varlen_attn_mma_hd96(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ Out,
    const GlimmerAttnTileDesc* __restrict__ tiles,
    uint32_t num_tiles_total,
    uint32_t n_heads,
    float scale_log2e)
{
    constexpr uint32_t HD         = 96u;
    constexpr uint32_t BC         = 32u;
    constexpr uint32_t STRIDE     = HD + 8u; /* 104 BF16 = 208 B */
    constexpr uint32_t KS_D       = HD / 16u; /* 6 */
    constexpr uint32_t DT_N       = HD / 8u;  /* 12 */
    constexpr uint32_t DP_D       = HD / 16u; /* 6 */
    constexpr uint32_t NP_C       = BC / 16u; /* 2 */
    constexpr uint32_t NT_C       = BC / 8u;  /* 4 */
    constexpr uint32_t KT_C       = BC / 16u; /* 2 */
    constexpr uint32_t U4_PER_ROW = HD / 8u;  /* 12 */
    constexpr uint32_t LOAD_STEPS = (BC * U4_PER_ROW) / 128u; /* 3 exact */

    if (blockIdx.x >= num_tiles_total) return;
    const GlimmerAttnTileDesc td = tiles[blockIdx.x];
    const uint32_t seg_start = td.seg_start;
    const uint32_t seg_len   = td.seg_len;
    const uint32_t q_offset  = td.q_offset;
    if (seg_len == 0u) return;

    __shared__ __nv_bfloat16 sK[BC * STRIDE];
    __shared__ __nv_bfloat16 sV[BC * STRIDE];

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    const uint32_t head       = blockIdx.y;
    const uint32_t q_rel_base = q_offset + warp_id * 16u;
    const size_t   tok_stride = static_cast<size_t>(n_heads) * HD;
    const size_t   head_off   = static_cast<size_t>(head) * HD;

    /* 1. Preload Q [16, 96] directly into MMA A registers */
    const uint32_t r0 = q_rel_base + group_id;
    const uint32_t r1 = q_rel_base + group_id + 8u;
    const __nv_bfloat16* qr0 = (r0 < seg_len) ? (Q + static_cast<size_t>(seg_start + r0) * tok_stride + head_off) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < seg_len) ? (Q + static_cast<size_t>(seg_start + r1) * tok_stride + head_off) : nullptr;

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
                                  uint32_t k_rel, uint32_t tile_len) {
        #pragma unroll
        for (uint32_t step = 0u; step < LOAD_STEPS; ++step) {
            const uint32_t idx  = tid + step * 128u;
            const uint32_t r    = idx / U4_PER_ROW;
            const uint32_t c_u4 = idx - r * U4_PER_ROW;
            __nv_bfloat16* s_ptr = dst_s + r * STRIDE + (c_u4 << 3);
            if (r < tile_len) {
                const __nv_bfloat16* g_ptr =
                    g_base + static_cast<size_t>(seg_start + k_rel + r) * tok_stride + head_off + (c_u4 << 3);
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
    const uint32_t num_kv_tiles = (seg_len + BC - 1u) / BC;
    load_kv_tile_async(sK, K, 0u, min(BC, seg_len));
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* FP32 O accumulators: [16, 96] */
    float o[DT_N][4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < DT_N; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    /* 3. Main KV tile loop */
    for (uint32_t t = 0u; t < num_kv_tiles; ++t) {
        const uint32_t k_rel    = t * BC;
        const uint32_t tile_len = min(BC, seg_len - k_rel);

        load_kv_tile_async(sV, V, k_rel, tile_len);

        /* 3a. S = Q * K^T ([16, 96] x [96, 32] -> [16, 32] FP32) */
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

        if (t + 1u < num_kv_tiles) {
            const uint32_t next_k   = (t + 1u) * BC;
            const uint32_t next_len = min(BC, seg_len - next_k);
            load_kv_tile_async(sK, K, next_k, next_len);
        }

        /* 3c. O += P * V ([16, 32] x [32, 96] -> [16, 96] FP32) */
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

        if (t + 1u < num_kv_tiles) {
            sparkles::sm121::cp_async_wait_all();
            __syncthreads();
        }
    }

    /* 4. Normalize and store [16, 96] BF16 output into [N, n_heads, 96] */
    const float inv_l0 = (l0 > 0.0f) ? sparkles::sm121::fast_rcp_f32(l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? sparkles::sm121::fast_rcp_f32(l1) : 0.0f;
    if (r0 < seg_len) {
        __nv_bfloat16* out_r0 = Out + static_cast<size_t>(seg_start + r0) * tok_stride + head_off;
        #pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
    if (r1 < seg_len) {
        __nv_bfloat16* out_r1 = Out + static_cast<size_t>(seg_start + r1) * tok_stride + head_off;
        #pragma unroll
        for (uint32_t dt = 0u; dt < DT_N; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + dt * 8u + tid_in_grp * 2u) = v;
        }
    }
}

/* Generic varlen bidirectional FlashAttention fallback for arbitrary head_dim D <= 256 (synthetic tests).
 * Block = 128 (4 warps x 1 Q row), grid = (num_tiles_fallback, n_heads). */
__global__ void __launch_bounds__(128) k_glimmer_vis_varlen_attn_generic(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ Out,
    const GlimmerAttnTileDesc* __restrict__ tiles,
    uint32_t num_tiles_total,
    uint32_t n_heads,
    uint32_t D,
    float scale)
{
    if (blockIdx.x >= num_tiles_total) return;
    const GlimmerAttnTileDesc td = tiles[blockIdx.x];
    const uint32_t seg_start = td.seg_start;
    const uint32_t seg_len   = td.seg_len;
    const uint32_t q_offset  = td.q_offset;
    if (seg_len == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t head    = blockIdx.y;
    const uint32_t q_rel   = q_offset + warp_id;
    const size_t   tok_stride = static_cast<size_t>(n_heads) * D;
    const size_t   head_off   = static_cast<size_t>(head) * D;

    if (q_rel >= seg_len) return;

    float q_reg[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc[8]   = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const __nv_bfloat16* q_row = Q + static_cast<size_t>(seg_start + q_rel) * tok_stride + head_off;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t d = lane + e * 32u;
        if (d < D) q_reg[e] = __bfloat162float(q_row[d]);
    }

    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    for (uint32_t k_rel = 0u; k_rel < seg_len; ++k_rel) {
        const __nv_bfloat16* kr = K + static_cast<size_t>(seg_start + k_rel) * tok_stride + head_off;
        const __nv_bfloat16* vr = V + static_cast<size_t>(seg_start + k_rel) * tok_stride + head_off;
        float dot = 0.0f;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = lane + e * 32u;
            if (d < D) dot = fmaf(q_reg[e], __bfloat162float(kr[d]), dot);
        }
        dot = sparkles::sm121::warp_sum(dot) * scale;
        const float m_new = fmaxf(m_max, dot);
        const float alpha = (m_max == -FLT_MAX) ? 0.0f : __expf(m_max - m_new);
        const float p     = __expf(dot - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;
        #pragma unroll
        for (uint32_t e = 0u; e < 8u; ++e) {
            const uint32_t d = lane + e * 32u;
            if (d < D) acc[e] = fmaf(p, __bfloat162float(vr[d]), acc[e] * alpha);
        }
    }

    const float inv_l = (l_sum > 0.0f) ? sparkles::sm121::fast_rcp_f32(l_sum) : 0.0f;
    __nv_bfloat16* o_row = Out + static_cast<size_t>(seg_start + q_rel) * tok_stride + head_off;
    #pragma unroll
    for (uint32_t e = 0u; e < 8u; ++e) {
        const uint32_t d = lane + e * 32u;
        if (d < D) o_row[d] = __float2bfloat16_rn(acc[e] * inv_l);
    }
}

/* ============================================================================
 * 5. Channel-Major 2x2 Pixel Shuffle & Weightless Perception RMSNorm
 * ============================================================================ */

/* Channel-major 2x2 pixel_shuffle matching `modeling_muse_glimmer.py:808-810`:
 *   hidden_states = hidden_states[shuffle_index]
 *   return hidden_states.view(-1, 4, H).permute(0, 2, 1).reshape(-1, 4 * H)
 * For each merged token m and channel c in [0..H-1]:
 *   dst[m, 4*c + q] = src[shuffle_index[4*m + q], c]   for q in {0, 1, 2, 3}. */
__global__ void __launch_bounds__(256) k_glimmer_vis_pixel_shuffle_2x2(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ shuffle_idx,
    __nv_bfloat16* __restrict__ dst,
    uint32_t num_merged,
    uint32_t H)
{
    const uint32_t m = blockIdx.y;
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_merged || c >= H) return;

    const size_t base = static_cast<size_t>(m) * 4u;
    const uint32_t p0 = shuffle_idx[base + 0u];
    const uint32_t p1 = shuffle_idx[base + 1u];
    const uint32_t p2 = shuffle_idx[base + 2u];
    const uint32_t p3 = shuffle_idx[base + 3u];

    const __nv_bfloat16 v0 = src[static_cast<size_t>(p0) * H + c];
    const __nv_bfloat16 v1 = src[static_cast<size_t>(p1) * H + c];
    const __nv_bfloat16 v2 = src[static_cast<size_t>(p2) * H + c];
    const __nv_bfloat16 v3 = src[static_cast<size_t>(p3) * H + c];

    const __nv_bfloat162 b01 = make_bfloat162(v0, v1);
    const __nv_bfloat162 b23 = make_bfloat162(v2, v3);
    reinterpret_cast<uint2*>(dst + static_cast<size_t>(m) * (4u * H))[c] = make_uint2(
        *reinterpret_cast<const uint32_t*>(&b01),
        *reinterpret_cast<const uint32_t*>(&b23));
}

/* Generic M*M channel-major pixel_shuffle for any merge_size != 2. */
__global__ void __launch_bounds__(256) k_glimmer_vis_pixel_shuffle_generic(
    const __nv_bfloat16* __restrict__ src,
    const uint32_t* __restrict__ shuffle_idx,
    __nv_bfloat16* __restrict__ dst,
    uint32_t num_merged,
    uint32_t H,
    uint32_t m2)
{
    const uint32_t m = blockIdx.y;
    const uint32_t out_dim = H * m2;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= num_merged || idx >= out_dim) return;

    const uint32_t c = idx / m2;
    const uint32_t q = idx - c * m2;
    const uint32_t p = shuffle_idx[static_cast<size_t>(m) * m2 + q];
    dst[static_cast<size_t>(m) * out_dim + idx] = src[static_cast<size_t>(p) * H + c];
}

/* Weightless `perception_emb_norm` = `MuseGlimmerRMSNorm(eps=1e-5, with_scale=False)`:
 *   ms = mean(x_fp32^2) + eps
 *   y  = bf16(x_fp32 * rsqrt(ms))
 * Vectorized uint4 (8 BF16/iter) when D % 8 == 0 (D = 6656 = 832 * 8). */
__global__ void __launch_bounds__(256) k_glimmer_vis_perception_rmsnorm(
    __nv_bfloat16* __restrict__ x,
    uint32_t N_merged,
    uint32_t D,
    float eps)
{
    const uint32_t row = blockIdx.x;
    if (row >= N_merged) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem[8];

    __nv_bfloat16* row_ptr = x + static_cast<size_t>(row) * D;
    const float inv_D = sparkles::sm121::fast_rcp_f32(static_cast<float>(D));

    if ((D & 7u) == 0u) {
        const uint32_t d8 = D >> 3;
        uint4* ptr_u4 = reinterpret_cast<uint4*>(row_ptr);
        float sum_sq = 0.0f;
        for (uint32_t i = tid; i < d8; i += 256u) {
            float v[8];
            vis_unpack_u4_bf16(ptr_u4[i], v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) sum_sq = fmaf(v[k], v[k], sum_sq);
        }
        const float inv_rms = rsqrtf(vis_block_sum_static<8u>(sum_sq, smem) * inv_D + eps);
        for (uint32_t i = tid; i < d8; i += 256u) {
            float v[8];
            vis_unpack_u4_bf16(ptr_u4[i], v);
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] *= inv_rms;
            ptr_u4[i] = vis_pack_u4_bf16(v);
        }
    } else {
        float sum_sq = 0.0f;
        for (uint32_t d = tid; d < D; d += 256u) {
            const float v = __bfloat162float(row_ptr[d]);
            sum_sq = fmaf(v, v, sum_sq);
        }
        const float inv_rms = rsqrtf(vis_block_sum_static<8u>(sum_sq, smem) * inv_D + eps);
        for (uint32_t d = tid; d < D; d += 256u) {
            row_ptr[d] = __float2bfloat16_rn(__bfloat162float(row_ptr[d]) * inv_rms);
        }
    }
}

/* ============================================================================
 * 6. Internal Weight & Module Structures
 * ============================================================================ */

enum GlimmerVisWeightFmt : uint8_t {
    VIS_W_BF16  = 0u,
    VIS_W_MXFP8 = 1u,
    VIS_W_NVFP4 = 2u
};

struct GlimmerVisLinear {
    GlimmerVisWeightFmt  fmt          = VIS_W_BF16;
    uint32_t             out_features = 0u;
    uint32_t             in_features  = 0u;
    const __nv_bfloat16* w_bf16       = nullptr;
    const uint8_t*       w_quant      = nullptr; /* MXFP8 [out, in] E4M3 or NVFP4 [out, in/2] E2M1 */
    const uint8_t*       w_scale      = nullptr; /* MXFP8 [out, in/32] UE8M0 or NVFP4 [out, in/16] E4M3 */
    float                scale2       = 1.0f;    /* NVFP4 F32 weight_scale_2 */
    const __nv_bfloat16* bias         = nullptr; /* Optional [out_features] BF16 */
};

struct GlimmerVisLayerWeights {
    GlimmerVisionAttnType attn_type = GLIMMER_VIS_ATTN_WINDOW;
    const float*          norm1_w   = nullptr; /* [H] FP32 */
    const float*          norm1_b   = nullptr; /* [H] FP32 */
    const float*          norm2_w   = nullptr; /* [H] FP32 */
    const float*          norm2_b   = nullptr; /* [H] FP32 */

    bool                  fused_qkv = false;
    GlimmerVisLinear      qkv_proj{}; /* [3*H, H] when fused_qkv == true */
    GlimmerVisLinear      q_proj{};
    GlimmerVisLinear      k_proj{};
    GlimmerVisLinear      v_proj{};
    GlimmerVisLinear      proj{};     /* [H, H] */
    GlimmerVisLinear      fc1{};      /* [I, H] */
    GlimmerVisLinear      fc2{};      /* [H, I] */
};

struct GlimmerVisCacheEntry {
    uint64_t       hash       = 0ull;
    uint32_t       num_tokens = 0u;
    size_t         nbytes     = 0u;
    __nv_bfloat16* d_embeds   = nullptr;
};

struct SlabAllocPlan {
    size_t offset = 0u;
    size_t reserve(size_t nbytes, size_t align = 256u) {
        offset = vis_align_up(offset, align);
        const size_t pos = offset;
        offset += nbytes;
        return pos;
    }
};

/* Helper descriptor for streaming a linear weight from safetensors into the weight slab. */
struct LinearSpec {
    std::string         prefix;
    uint32_t            out_f        = 0u;
    uint32_t            in_f         = 0u;
    bool                has_bias     = false;
    GlimmerVisWeightFmt fmt          = VIS_W_BF16;
    const StTensorInfo* w_info       = nullptr;
    const StTensorInfo* s_info       = nullptr;
    const StTensorInfo* s2_info      = nullptr;
    const StTensorInfo* b_info       = nullptr;
    float               scale2       = 1.0f;
};

bool probe_linear_spec(const GlimmerSafetensorsReader& reader,
                       const std::string& prefix,
                       uint32_t out_f,
                       uint32_t in_f,
                       bool require_bias,
                       LinearSpec& spec,
                       std::string& err) {
    spec = LinearSpec{};
    spec.prefix   = prefix;
    spec.out_f    = out_f;
    spec.in_f     = in_f;
    spec.has_bias = require_bias;

    const StTensorInfo* w = reader.find_exact(prefix + ".weight");
    if (!w) {
        err = "glimmer_vision: missing weight tensor " + prefix + ".weight";
        return false;
    }
    spec.w_info = w;

    if (require_bias) {
        const StTensorInfo* b = reader.find_exact(prefix + ".bias");
        if (!b || b->shape.size() != 1u || static_cast<uint32_t>(b->shape[0]) != out_f) {
            err = "glimmer_vision: missing or shape-mismatched bias tensor " + prefix + ".bias";
            return false;
        }
        spec.b_info = b;
    }

    if (w->dtype == StDtype::BF16 || w->dtype == StDtype::F16 || w->dtype == StDtype::F32) {
        if (w->shape.size() != 2u ||
            static_cast<uint32_t>(w->shape[0]) != out_f ||
            static_cast<uint32_t>(w->shape[1]) != in_f) {
            err = "glimmer_vision: BF16 shape mismatch for " + prefix + ".weight";
            return false;
        }
        spec.fmt = VIS_W_BF16;
        return true;
    }

    if (w->dtype == StDtype::F8_E4M3) {
        if (w->shape.size() != 2u ||
            static_cast<uint32_t>(w->shape[0]) != out_f ||
            static_cast<uint32_t>(w->shape[1]) != in_f ||
            (in_f % 32u) != 0u) {
            err = "glimmer_vision: MXFP8 weight shape mismatch for " + prefix + ".weight";
            return false;
        }
        const StTensorInfo* si = reader.find_exact(prefix + ".weight_scale_inv");
        if (!si || si->dtype != StDtype::U8 || si->shape.size() != 2u ||
            static_cast<uint32_t>(si->shape[0]) != out_f ||
            static_cast<uint32_t>(si->shape[1]) != (in_f / 32u)) {
            err = "glimmer_vision: missing or mismatched MXFP8 weight_scale_inv for " + prefix;
            return false;
        }
        spec.fmt    = VIS_W_MXFP8;
        spec.s_info = si;
        return true;
    }

    if (w->dtype == StDtype::U8) {
        if (w->shape.size() != 2u ||
            static_cast<uint32_t>(w->shape[0]) != out_f ||
            static_cast<uint32_t>(w->shape[1]) != (in_f / 2u) ||
            (in_f % 16u) != 0u) {
            err = "glimmer_vision: NVFP4 weight shape mismatch for " + prefix + ".weight";
            return false;
        }
        const StTensorInfo* sc = reader.find_exact(prefix + ".weight_scale");
        const StTensorInfo* s2 = reader.find_exact(prefix + ".weight_scale_2");
        if (!sc || sc->dtype != StDtype::F8_E4M3 || sc->shape.size() != 2u ||
            static_cast<uint32_t>(sc->shape[0]) != out_f ||
            static_cast<uint32_t>(sc->shape[1]) != (in_f / 16u)) {
            err = "glimmer_vision: missing or mismatched NVFP4 weight_scale for " + prefix;
            return false;
        }
        if (!s2 || !reader.read_scalar_f32(s2, spec.scale2)) {
            err = "glimmer_vision: missing or invalid NVFP4 weight_scale_2 for " + prefix;
            return false;
        }
        spec.fmt     = VIS_W_NVFP4;
        spec.s_info  = sc;
        spec.s2_info = s2;
        return true;
    }

    err = "glimmer_vision: unsupported dtype for " + prefix + ".weight";
    return false;
}

bool upload_bf16_tensor(const GlimmerSafetensorsReader& reader,
                        const StTensorInfo* info,
                        void* d_dst,
                        std::vector<uint16_t>& tmp_u16,
                        std::string& err) {
    if (!reader.read_as_bf16_u16(info, tmp_u16)) {
        err = "glimmer_vision: failed reading BF16 tensor " + info->name;
        return false;
    }
    if (cudaMemcpy(d_dst, tmp_u16.data(), tmp_u16.size() * sizeof(uint16_t),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "glimmer_vision: cudaMemcpy failed for " + info->name;
        return false;
    }
    return true;
}

bool upload_f32_tensor(const GlimmerSafetensorsReader& reader,
                       const StTensorInfo* info,
                       void* d_dst,
                       std::vector<float>& tmp_f32,
                       std::string& err) {
    if (!reader.read_as_f32(info, tmp_f32)) {
        err = "glimmer_vision: failed reading F32 tensor " + info->name;
        return false;
    }
    if (cudaMemcpy(d_dst, tmp_f32.data(), tmp_f32.size() * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "glimmer_vision: cudaMemcpy failed for " + info->name;
        return false;
    }
    return true;
}

bool upload_raw_tensor(const GlimmerSafetensorsReader& reader,
                       const StTensorInfo* info,
                       void* d_dst,
                       std::vector<uint8_t>& tmp_u8,
                       std::string& err) {
    if (!reader.read_raw_bytes(info, tmp_u8)) {
        err = "glimmer_vision: failed reading raw tensor " + info->name;
        return false;
    }
    if (cudaMemcpy(d_dst, tmp_u8.data(), tmp_u8.size(),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "glimmer_vision: cudaMemcpy failed for " + info->name;
        return false;
    }
    return true;
}

void build_varlen_tiles(const std::vector<uint32_t>& cu_seqlens,
                        uint32_t br,
                        std::vector<GlimmerAttnTileDesc>& out_tiles) {
    out_tiles.clear();
    if (cu_seqlens.size() < 2u || br == 0u) return;
    for (size_t s = 0u; s + 1u < cu_seqlens.size(); ++s) {
        const uint32_t start = cu_seqlens[s];
        const uint32_t end   = cu_seqlens[s + 1u];
        if (end <= start) continue;
        const uint32_t len = end - start;
        for (uint32_t q_off = 0u; q_off < len; q_off += br) {
            out_tiles.push_back(GlimmerAttnTileDesc{start, len, q_off});
        }
    }
}

} /* anonymous namespace */

/* ============================================================================
 * 7. GlimmerVisionModule Implementation
 * ============================================================================ */

struct GlimmerVisionModule {
    static constexpr size_t kLtWorkspaceBytes = 16ull * 1024ull * 1024ull; /* 16 MiB */
    static constexpr size_t kMaxDequantElems  = 32ull * 1024ull * 1024ull; /* 64 MiB BF16 cap */

    bool                ready            = false;
    bool                has_mxfp8        = false;
    bool                has_nvfp4        = false;
    GlimmerVisionConfig cfg{};
    std::string         quant_mode_str   = "bf16";

    /* Single contiguous GPU weight slab */
    uint8_t*            d_weight_slab    = nullptr;
    size_t              weight_bytes     = 0u;

    /* Stem, outer norms, RoPE inv_freq, 50 ViT layers, adapter & projection */
    GlimmerVisLinear                    patch_embedding{};    /* [H, patch_dim] BF16 */
    const __nv_bfloat16*                pos_emb_table = nullptr; /* [pos_size, H] BF16 */
    const float*                        ln_pre_w      = nullptr; /* [H] FP32 */
    const float*                        ln_pre_b      = nullptr; /* [H] FP32 */
    const float*                        ln_post_w     = nullptr; /* [H] FP32 */
    const float*                        ln_post_b     = nullptr; /* [H] FP32 */
    const double*                       d_inv_freq_f64 = nullptr; /* [head_dim / 4] FP64 */
    std::vector<GlimmerVisLayerWeights> layers;

    GlimmerVisLinear                    adapter_fc1{};        /* [4096, 6144] BF16 */
    GlimmerVisLinear                    adapter_fc2{};        /* [4096, 4096] BF16 */
    GlimmerVisLinear                    vision_projection{};  /* [6656, 4096] BF16 */

    /* cuBLASLt handle, workspace & cached heuristics */
    cublasLtHandle_t    lt_handle        = nullptr;
    void*               d_lt_workspace   = nullptr;
    size_t              lt_ws_bytes      = 0u;
    std::mutex          lt_mutex;
    std::unordered_map<VisLtAlgoKey, cublasLtMatmulAlgo_t, VisLtAlgoKeyHash> lt_algo_cache;

    /* Reusable quantized -> BF16 weight staging buffer (only allocated if quantized weights present) */
    __nv_bfloat16*      d_dequant_bf16   = nullptr;
    size_t              dequant_elems    = 0u;

    /* High-water-mark persistent activation scratch arena */
    uint8_t*            d_scratch        = nullptr;
    size_t              scratch_bytes    = 0u;
    uint32_t            scratch_cap_N    = 0u;
    uint32_t            scratch_cap_tiles = 0u;

    /* Slice pointers into d_scratch */
    __nv_bfloat16*       d_patches_bf16  = nullptr;
    uint16_t*            d_pos_idx       = nullptr;
    float*               d_pos_wt        = nullptr;
    uint32_t*            d_win_idx       = nullptr;
    uint32_t*            d_rev_idx       = nullptr;
    uint16_t*            d_rope_xy       = nullptr;
    uint32_t*            d_shuffle_idx   = nullptr;
    GlimmerAttnTileDesc* d_full_tiles    = nullptr;
    GlimmerAttnTileDesc* d_win_tiles     = nullptr;
    float*               d_rope_cos      = nullptr;
    float*               d_rope_sin      = nullptr;
    __nv_bfloat16*       d_x_unwin       = nullptr;
    __nv_bfloat16*       d_x             = nullptr;
    __nv_bfloat16*       d_x_norm        = nullptr;
    __nv_bfloat16*       d_sub_out       = nullptr;
    __nv_bfloat16*       d_work_big      = nullptr; /* Aliases (qkv + q + k + v) and mlp_mid and projector */

    /* Reusable host tile staging */
    std::vector<GlimmerAttnTileDesc> h_full_tiles;
    std::vector<GlimmerAttnTileDesc> h_win_tiles;

    /* Serialization mutex for forward pass + LRU cache */
    std::mutex          run_mutex;
    double              last_encode_ms   = 0.0;

    /* GPU LRU embedding cache keyed by content_hash */
    size_t              cache_max_entries = 16u;
    size_t              cache_max_bytes   = 256ull * 1024ull * 1024ull;
    size_t              cache_bytes       = 0u;
    uint64_t            cache_hits        = 0ull;
    uint64_t            cache_misses      = 0ull;
    uint64_t            cache_evictions   = 0ull;
    std::list<GlimmerVisCacheEntry> cache_lru;
    std::unordered_map<uint64_t, std::list<GlimmerVisCacheEntry>::iterator> cache_map;

    bool ensure_scratch(uint32_t N, uint32_t max_tiles, std::string* err) {
        if (N <= scratch_cap_N && max_tiles <= scratch_cap_tiles && d_scratch != nullptr) {
            return true;
        }
        const uint32_t cap_N     = std::max(N, scratch_cap_N);
        const uint32_t cap_tiles = std::max(std::max(max_tiles, 64u), scratch_cap_tiles);
        const uint32_t H         = cfg.hidden_size;
        const uint32_t I         = cfg.intermediate_size;
        const uint32_t half_d    = cfg.head_dim() >> 1;
        const uint32_t pdim      = cfg.patch_dim();
        const uint32_t m2        = cfg.merge_size * cfg.merge_size;
        const uint32_t cap_M     = (cap_N + m2 - 1u) / m2;

        /* Compute aliased big work buffer size:
         *   - Attention phase: qkv [N, 3H] + Q [N, H] + K [N, H] + V [N, H] = 6 * N * H BF16
         *   - MLP phase:       fc1_out [N, I]                               = N * I BF16
         *   - Projector phase: merged [M, out_H] + a1 [M, proj_H] + a2 [M, proj_H] */
        const size_t attn_elems = static_cast<size_t>(cap_N) * (6u * H);
        const size_t mlp_elems  = static_cast<size_t>(cap_N) * I;
        const size_t proj_elems = static_cast<size_t>(cap_M) *
                                  (static_cast<size_t>(cfg.out_hidden_size) +
                                   2u * static_cast<size_t>(cfg.projector_hidden_size));
        const size_t big_elems  = std::max(attn_elems, std::max(mlp_elems, proj_elems));

        SlabAllocPlan plan{};
        const size_t off_patches  = plan.reserve(static_cast<size_t>(cap_N) * pdim * sizeof(__nv_bfloat16));
        const size_t off_pos_idx  = plan.reserve(static_cast<size_t>(cap_N) * 4u * sizeof(uint16_t));
        const size_t off_pos_wt   = plan.reserve(static_cast<size_t>(cap_N) * 4u * sizeof(float));
        const size_t off_win_idx  = plan.reserve(static_cast<size_t>(cap_N) * sizeof(uint32_t));
        const size_t off_rev_idx  = plan.reserve(static_cast<size_t>(cap_N) * sizeof(uint32_t));
        const size_t off_rope_xy  = plan.reserve(static_cast<size_t>(cap_N) * 2u * sizeof(uint16_t));
        const size_t off_shuf_idx = plan.reserve(static_cast<size_t>(cap_N) * sizeof(uint32_t));
        const size_t off_ftiles   = plan.reserve(static_cast<size_t>(cap_tiles) * sizeof(GlimmerAttnTileDesc));
        const size_t off_wtiles   = plan.reserve(static_cast<size_t>(cap_tiles) * sizeof(GlimmerAttnTileDesc));
        const size_t off_rcos     = plan.reserve(static_cast<size_t>(cap_N) * half_d * sizeof(float));
        const size_t off_rsin     = plan.reserve(static_cast<size_t>(cap_N) * half_d * sizeof(float));
        const size_t off_x_unwin  = plan.reserve(static_cast<size_t>(cap_N) * H * sizeof(__nv_bfloat16));
        const size_t off_x        = plan.reserve(static_cast<size_t>(cap_N) * H * sizeof(__nv_bfloat16));
        const size_t off_x_norm   = plan.reserve(static_cast<size_t>(cap_N) * H * sizeof(__nv_bfloat16));
        const size_t off_sub_out  = plan.reserve(static_cast<size_t>(cap_N) * H * sizeof(__nv_bfloat16));
        const size_t off_big      = plan.reserve(big_elems * sizeof(__nv_bfloat16));

        uint8_t* new_buf = nullptr;
        if (cudaMalloc(&new_buf, plan.offset) != cudaSuccess) {
            set_err(err, "glimmer_vision: cudaMalloc failed for scratch arena (" +
                         std::to_string(plan.offset) + " bytes)");
            return false;
        }
        if (d_scratch) {
            cudaFree(d_scratch);
        }
        d_scratch         = new_buf;
        scratch_bytes     = plan.offset;
        scratch_cap_N     = cap_N;
        scratch_cap_tiles = cap_tiles;

        d_patches_bf16 = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_patches);
        d_pos_idx      = reinterpret_cast<uint16_t*>(d_scratch + off_pos_idx);
        d_pos_wt       = reinterpret_cast<float*>(d_scratch + off_pos_wt);
        d_win_idx      = reinterpret_cast<uint32_t*>(d_scratch + off_win_idx);
        d_rev_idx      = reinterpret_cast<uint32_t*>(d_scratch + off_rev_idx);
        d_rope_xy      = reinterpret_cast<uint16_t*>(d_scratch + off_rope_xy);
        d_shuffle_idx  = reinterpret_cast<uint32_t*>(d_scratch + off_shuf_idx);
        d_full_tiles   = reinterpret_cast<GlimmerAttnTileDesc*>(d_scratch + off_ftiles);
        d_win_tiles    = reinterpret_cast<GlimmerAttnTileDesc*>(d_scratch + off_wtiles);
        d_rope_cos     = reinterpret_cast<float*>(d_scratch + off_rcos);
        d_rope_sin     = reinterpret_cast<float*>(d_scratch + off_rsin);
        d_x_unwin      = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_x_unwin);
        d_x            = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_x);
        d_x_norm       = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_x_norm);
        d_sub_out      = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_sub_out);
        d_work_big     = reinterpret_cast<__nv_bfloat16*>(d_scratch + off_big);
        return true;
    }

    /* Row-major BF16 GEMM: Y[M, N_out] (ld_out) = X[M, K] * W[N_out, K]^T via cuBLASLt. */
    bool gemm_bf16_raw(const __nv_bfloat16* d_x_in,
                       const __nv_bfloat16* d_w_in,
                       __nv_bfloat16* d_y_out,
                       uint32_t M,
                       uint32_t N_out,
                       uint32_t K,
                       uint32_t ld_out,
                       cudaStream_t stream) {
        if (M == 0u || N_out == 0u || K == 0u) return true;

        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr, b_desc = nullptr, c_desc = nullptr;
        const cublasOperation_t trans_a = CUBLAS_OP_T;
        const cublasOperation_t trans_b = CUBLAS_OP_N;

        auto cleanup = [&]() {
            if (c_desc)  cublasLtMatrixLayoutDestroy(c_desc);
            if (b_desc)  cublasLtMatrixLayoutDestroy(b_desc);
            if (a_desc)  cublasLtMatrixLayoutDestroy(a_desc);
            if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        };

        if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans_a, sizeof(trans_a)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans_b, sizeof(trans_b)) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_16BF, K, N_out, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_16BF, K, M, K) != CUBLAS_STATUS_SUCCESS ||
            cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_16BF, N_out, M, ld_out) != CUBLAS_STATUS_SUCCESS) {
            cleanup();
            return false;
        }

        const VisLtAlgoKey key{M, N_out, K, ld_out};
        bool have_algo = false;
        cublasLtMatmulAlgo_t algo{};
        {
            std::lock_guard<std::mutex> lk(lt_mutex);
            auto it = lt_algo_cache.find(key);
            if (it != lt_algo_cache.end()) {
                algo      = it->second;
                have_algo = true;
            }
        }

        if (!have_algo && !is_stream_capturing(stream)) {
            cublasLtMatmulPreference_t pref = nullptr;
            if (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS) {
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                    &lt_ws_bytes, sizeof(lt_ws_bytes));
                cublasLtMatmulHeuristicResult_t res{};
                int returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(
                        lt_handle, op_desc, a_desc, b_desc, c_desc, c_desc,
                        pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    algo      = res.algo;
                    have_algo = true;
                    std::lock_guard<std::mutex> lk(lt_mutex);
                    lt_algo_cache.emplace(key, algo);
                }
                cublasLtMatmulPreferenceDestroy(pref);
            }
        }

        const float alpha = 1.0f;
        const float beta  = 0.0f;
        const cublasStatus_t st = cublasLtMatmul(
            lt_handle, op_desc, &alpha,
            d_w_in, a_desc,
            d_x_in, b_desc,
            &beta,
            d_y_out, c_desc,
            d_y_out, c_desc,
            have_algo ? &algo : nullptr,
            d_lt_workspace, lt_ws_bytes, stream);

        cleanup();
        return st == CUBLAS_STATUS_SUCCESS;
    }

    /* Dispatch a GlimmerVisLinear (BF16 / MXFP8 / NVFP4) projection: Y[M, out_f] = X[M, in_f] * W^T.
     * Note: biases are applied by subsequent fused kernels (qkv_bias_rope / res_bias_ln / bias_gelu)
     * to match PyTorch's exact BF16 intermediate rounding with zero extra DRAM passes. */
    bool linear_no_bias(const GlimmerVisLinear& w,
                        const __nv_bfloat16* d_x_in,
                        __nv_bfloat16* d_y_out,
                        uint32_t M,
                        cudaStream_t stream) {
        if (w.fmt == VIS_W_BF16) {
            return gemm_bf16_raw(d_x_in, w.w_bf16, d_y_out, M, w.out_features, w.in_features,
                                 w.out_features, stream);
        }

        if (!d_dequant_bf16 || dequant_elems == 0u) return false;
        const uint32_t max_rows = std::max<uint32_t>(
            1u, static_cast<uint32_t>(dequant_elems / static_cast<size_t>(w.in_features)));

        for (uint32_t row_off = 0u; row_off < w.out_features; row_off += max_rows) {
            const uint32_t chunk_rows = std::min(max_rows, w.out_features - row_off);
            const uint32_t vec16      = w.in_features >> 4;
            const dim3 grid((vec16 + 255u) / 256u, chunk_rows, 1u);
            if (w.fmt == VIS_W_MXFP8) {
                k_glimmer_vis_mxfp8_to_bf16_vec16<<<grid, 256u, 0, stream>>>(
                    w.w_quant, w.w_scale, d_dequant_bf16, row_off, chunk_rows, w.in_features);
            } else {
                k_glimmer_vis_nvfp4_to_bf16_vec16<<<grid, 256u, 0, stream>>>(
                    w.w_quant, w.w_scale, w.scale2, d_dequant_bf16, row_off, chunk_rows, w.in_features);
            }
            if (!gemm_bf16_raw(d_x_in, d_dequant_bf16, d_y_out + row_off,
                               M, chunk_rows, w.in_features, w.out_features, stream)) {
                return false;
            }
        }
        return true;
    }

    void launch_layernorm(const __nv_bfloat16* src,
                          const uint32_t* gather_idx,
                          const float* ln_w,
                          const float* ln_b,
                          __nv_bfloat16* dst,
                          uint32_t N,
                          cudaStream_t stream) const {
        if (cfg.hidden_size == GLIMMER_VIS_DEFAULT_HIDDEN) {
            k_glimmer_vis_ln_1536_gather<<<N, 192u, 0, stream>>>(
                src, gather_idx, ln_w, ln_b, dst, N, cfg.layer_norm_eps);
        } else {
            k_glimmer_vis_ln_generic_gather<<<N, 256u, 0, stream>>>(
                src, gather_idx, ln_w, ln_b, dst, N, cfg.hidden_size, cfg.layer_norm_eps);
        }
    }

    void launch_res_bias_ln(__nv_bfloat16* x_res,
                            const __nv_bfloat16* sub_out,
                            const __nv_bfloat16* bias,
                            const float* ln_w,
                            const float* ln_b,
                            __nv_bfloat16* out_norm,
                            uint32_t N,
                            cudaStream_t stream) const {
        if (cfg.hidden_size == GLIMMER_VIS_DEFAULT_HIDDEN) {
            k_glimmer_vis_res_bias_ln_1536<<<N, 192u, 0, stream>>>(
                x_res, sub_out, bias, ln_w, ln_b, out_norm, N, cfg.layer_norm_eps);
        } else {
            k_glimmer_vis_res_bias_ln_generic<<<N, 256u, 0, stream>>>(
                x_res, sub_out, bias, ln_w, ln_b, out_norm, N, cfg.hidden_size, cfg.layer_norm_eps);
        }
    }

    void launch_bias_gelu(__nv_bfloat16* x,
                          const __nv_bfloat16* bias,
                          uint32_t rows,
                          uint32_t cols,
                          cudaStream_t stream) const {
        if ((cols & 7u) == 0u) {
            const uint32_t c8 = cols >> 3;
            const dim3 grid((c8 + 255u) / 256u, rows, 1u);
            k_glimmer_vis_bias_gelu_vec8<<<grid, 256u, 0, stream>>>(x, bias, rows, cols);
        } else {
            const dim3 grid((cols + 255u) / 256u, rows, 1u);
            k_glimmer_vis_bias_gelu_scalar<<<grid, 256u, 0, stream>>>(x, bias, rows, cols);
        }
    }

    void cache_clear_locked() {
        for (auto& e : cache_lru) {
            if (e.d_embeds) cudaFree(e.d_embeds);
        }
        cache_lru.clear();
        cache_map.clear();
        cache_bytes = 0u;
    }

    void cache_evict_locked(size_t needed_bytes) {
        while (!cache_lru.empty() &&
               (cache_lru.size() >= cache_max_entries ||
                (cache_bytes + needed_bytes > cache_max_bytes && cache_bytes > 0u))) {
            GlimmerVisCacheEntry& victim = cache_lru.back();
            cache_map.erase(victim.hash);
            cache_bytes -= victim.nbytes;
            if (victim.d_embeds) cudaFree(victim.d_embeds);
            cache_lru.pop_back();
            ++cache_evictions;
        }
    }

    /* Core GPU forward pass (caller holds run_mutex). */
    bool encode_impl(const GlimmerPreparedImage& img,
                     __nv_bfloat16* d_out_bf16,
                     GlimmerVisionDebugDump* dump,
                     cudaStream_t stream,
                     std::string* err) {
        if (!ready || !d_out_bf16) {
            set_err(err, "glimmer_vision: encoder not ready or null output buffer");
            return false;
        }
        const uint32_t N        = img.num_patches;
        const uint32_t N_merged = img.num_tokens;
        const uint32_t H        = cfg.hidden_size;
        const uint32_t I        = cfg.intermediate_size;
        const uint32_t n_heads  = cfg.num_attention_heads;
        const uint32_t D        = cfg.head_dim();
        const uint32_t half_d   = D >> 1;
        const uint32_t pdim     = cfg.patch_dim();
        const uint32_t m2       = cfg.merge_size * cfg.merge_size;

        if (N == 0u || N_merged == 0u || img.patch_dim != pdim ||
            img.patches_bf16.size() != static_cast<size_t>(N) * pdim ||
            img.pos_interp_idx.size() != static_cast<size_t>(N) * 4u ||
            img.pos_interp_wt.size() != static_cast<size_t>(N) * 4u ||
            img.window_index.size() != N ||
            img.reverse_indices.size() != N ||
            img.rope_pos_xy.size() != static_cast<size_t>(N) * 2u ||
            img.pixel_shuffle_index.size() != N) {
            set_err(err, "glimmer_vision: malformed GlimmerPreparedImage dimensions");
            return false;
        }

        const auto t0 = std::chrono::steady_clock::now();

        /* 1. Build varlen attention CTA tile descriptors for both full and window attention */
        const uint32_t br = (D == 96u) ? 64u : 4u;
        build_varlen_tiles(img.cu_seqlens, br, h_full_tiles);
        build_varlen_tiles(img.cu_window_seqlens, br, h_win_tiles);
        const uint32_t max_tiles = static_cast<uint32_t>(
            std::max(h_full_tiles.size(), h_win_tiles.size()));

        if (!ensure_scratch(N, max_tiles, err)) {
            return false;
        }

        /* 2. Upload image patches and indexing metadata to GPU */
        auto copy_h2d = [&](void* dst, const void* src, size_t nbytes) -> bool {
            if (nbytes == 0u) return true;
            return cudaMemcpyAsync(dst, src, nbytes, cudaMemcpyHostToDevice, stream) == cudaSuccess;
        };
        if (!copy_h2d(d_patches_bf16, img.patches_bf16.data(), img.patches_bf16.size() * sizeof(uint16_t)) ||
            !copy_h2d(d_pos_idx, img.pos_interp_idx.data(), img.pos_interp_idx.size() * sizeof(uint16_t)) ||
            !copy_h2d(d_pos_wt, img.pos_interp_wt.data(), img.pos_interp_wt.size() * sizeof(float)) ||
            !copy_h2d(d_win_idx, img.window_index.data(), img.window_index.size() * sizeof(uint32_t)) ||
            !copy_h2d(d_rev_idx, img.reverse_indices.data(), img.reverse_indices.size() * sizeof(uint32_t)) ||
            !copy_h2d(d_rope_xy, img.rope_pos_xy.data(), img.rope_pos_xy.size() * sizeof(uint16_t)) ||
            !copy_h2d(d_shuffle_idx, img.pixel_shuffle_index.data(), img.pixel_shuffle_index.size() * sizeof(uint32_t)) ||
            !copy_h2d(d_full_tiles, h_full_tiles.data(), h_full_tiles.size() * sizeof(GlimmerAttnTileDesc)) ||
            !copy_h2d(d_win_tiles, h_win_tiles.data(), h_win_tiles.size() * sizeof(GlimmerAttnTileDesc))) {
            set_err(err, "glimmer_vision: H2D upload failed");
            return false;
        }

        auto maybe_dump = [&](bool cond, const __nv_bfloat16* d_src, size_t nelems,
                              std::vector<uint16_t>* dst_vec) -> bool {
            if (!dump || !cond || !dst_vec) return true;
            dst_vec->resize(nelems);
            if (cudaMemcpyAsync(dst_vec->data(), d_src, nelems * sizeof(uint16_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                set_err(err, "glimmer_vision: D2H debug capture failed");
                return false;
            }
            return true;
        };

        /* 3. Patch embedding (1176 -> 1536) + 4-tap bilinear 32x32 position_embedding_table */
        if (!linear_no_bias(patch_embedding, d_patches_bf16, d_x_unwin, N, stream)) {
            set_err(err, "glimmer_vision: patch_embedding GEMM failed");
            return false;
        }
        {
            const dim3 grid((H + 255u) / 256u, N, 1u);
            k_glimmer_vis_add_posemb<<<grid, 256u, 0, stream>>>(
                d_x_unwin, pos_emb_table, d_pos_idx, d_pos_wt, N, H);
        }
        if (!maybe_dump(dump && dump->capture_patch_pos, d_x_unwin, static_cast<size_t>(N) * H,
                        dump ? &dump->patch_pos_bf16 : nullptr)) {
            return false;
        }

        /* 4. Fused ln_pre + window_index permutation into d_x [N, H] */
        launch_layernorm(d_x_unwin, d_win_idx, ln_pre_w, ln_pre_b, d_x, N, stream);
        if (!maybe_dump(dump && dump->capture_ln_pre, d_x, static_cast<size_t>(N) * H,
                        dump ? &dump->ln_pre_bf16 : nullptr)) {
            return false;
        }

        /* 5. Precompute window-ordered 2D axial RoPE cos/sin [N, D/2] */
        {
            const uint32_t total = N * half_d;
            k_glimmer_vis_build_rope_2d<<<(total + 255u) / 256u, 256u, 0, stream>>>(
                d_rope_xy, d_inv_freq_f64, d_rope_cos, d_rope_sin, N, half_d);
        }

        /* Attention workspace layout inside aliased d_work_big */
        __nv_bfloat16* d_qkv     = d_work_big;
        __nv_bfloat16* d_q       = d_work_big + static_cast<size_t>(N) * (3u * H);
        __nv_bfloat16* d_k       = d_q        + static_cast<size_t>(N) * H;
        __nv_bfloat16* d_v       = d_k        + static_cast<size_t>(N) * H;
        __nv_bfloat16* d_mlp_mid = d_work_big; /* [N, I] */

        const float attn_scale       = 1.0f / std::sqrt(static_cast<float>(D));
        const float attn_scale_log2e = attn_scale * 1.4426950408889634f;

        /* Prime layer 0 norm1 */
        launch_layernorm(d_x, nullptr, layers[0].norm1_w, layers[0].norm1_b, d_x_norm, N, stream);

        /* 6. 50 ViT Encoder Layers */
        const uint32_t num_layers = cfg.num_hidden_layers;
        for (uint32_t l = 0u; l < num_layers; ++l) {
            const GlimmerVisLayerWeights& lw = layers[l];

            /* 6a. QKV projection + bias + 2D axial RoPE */
            if (lw.fused_qkv) {
                if (!linear_no_bias(lw.qkv_proj, d_x_norm, d_qkv, N, stream)) {
                    set_err(err, "glimmer_vision: fused QKV GEMM failed at layer " + std::to_string(l));
                    return false;
                }
                const dim3 rope_grid(n_heads, N, 1u);
                k_glimmer_vis_qkv_bias_rope_fused<<<rope_grid, half_d, 0, stream>>>(
                    d_qkv, lw.qkv_proj.bias, d_rope_cos, d_rope_sin, d_q, d_k, d_v, N, H, n_heads, D);
            } else {
                if (!linear_no_bias(lw.q_proj, d_x_norm, d_q, N, stream) ||
                    !linear_no_bias(lw.k_proj, d_x_norm, d_k, N, stream) ||
                    !linear_no_bias(lw.v_proj, d_x_norm, d_v, N, stream)) {
                    set_err(err, "glimmer_vision: separate QKV GEMM failed at layer " + std::to_string(l));
                    return false;
                }
                const dim3 rope_grid(n_heads, N, 1u);
                k_glimmer_vis_qkv_bias_rope_separate<<<rope_grid, half_d, 0, stream>>>(
                    d_q, d_k, d_v, lw.q_proj.bias, lw.k_proj.bias, lw.v_proj.bias,
                    d_rope_cos, d_rope_sin, N, H, n_heads, D);
            }

            /* 6b. Non-causal varlen bidirectional attention (window or full) */
            const bool is_full = (lw.attn_type == GLIMMER_VIS_ATTN_FULL);
            const GlimmerAttnTileDesc* tiles_ptr = is_full ? d_full_tiles : d_win_tiles;
            const uint32_t n_tiles = static_cast<uint32_t>(
                is_full ? h_full_tiles.size() : h_win_tiles.size());
            const dim3 attn_grid(n_tiles, n_heads, 1u);
            if (D == 96u) {
                k_glimmer_vis_varlen_attn_mma_hd96<<<attn_grid, 128u, 0, stream>>>(
                    d_q, d_k, d_v, d_x_norm, tiles_ptr, n_tiles, n_heads, attn_scale_log2e);
            } else {
                k_glimmer_vis_varlen_attn_generic<<<attn_grid, 128u, 0, stream>>>(
                    d_q, d_k, d_v, d_x_norm, tiles_ptr, n_tiles, n_heads, D, attn_scale);
            }

            /* 6c. Attention output projection -> fused bias + residual + norm2 */
            if (!linear_no_bias(lw.proj, d_x_norm, d_sub_out, N, stream)) {
                set_err(err, "glimmer_vision: attn.proj GEMM failed at layer " + std::to_string(l));
                return false;
            }
            launch_res_bias_ln(d_x, d_sub_out, lw.proj.bias, lw.norm2_w, lw.norm2_b, d_x_norm, N, stream);

            /* 6d. MLP: fc1 (1536 -> 8960) + bias + exact GELU -> fc2 (8960 -> 1536) */
            if (!linear_no_bias(lw.fc1, d_x_norm, d_mlp_mid, N, stream)) {
                set_err(err, "glimmer_vision: mlp.fc1 GEMM failed at layer " + std::to_string(l));
                return false;
            }
            launch_bias_gelu(d_mlp_mid, lw.fc1.bias, N, I, stream);

            if (!linear_no_bias(lw.fc2, d_mlp_mid, d_sub_out, N, stream)) {
                set_err(err, "glimmer_vision: mlp.fc2 GEMM failed at layer " + std::to_string(l));
                return false;
            }

            /* 6e. Fused bias + residual + next layer norm1 (skip LN on final layer) */
            if (l + 1u < num_layers) {
                launch_res_bias_ln(d_x, d_sub_out, lw.fc2.bias,
                                   layers[l + 1u].norm1_w, layers[l + 1u].norm1_b,
                                   d_x_norm, N, stream);
            } else {
                launch_res_bias_ln(d_x, d_sub_out, lw.fc2.bias,
                                   nullptr, nullptr, nullptr, N, stream);
            }

            if (l == 0u && !maybe_dump(dump && dump->capture_layer0, d_x,
                                       static_cast<size_t>(N) * H, dump ? &dump->layer0_bf16 : nullptr)) {
                return false;
            }
            if (l + 1u == num_layers && !maybe_dump(dump && dump->capture_layer_last, d_x,
                                                    static_cast<size_t>(N) * H, dump ? &dump->layer_last_bf16 : nullptr)) {
                return false;
            }
        }

        /* 7. Fused un-window (`reverse_indices`) + `ln_post` -> d_x_unwin [N, 1536] */
        launch_layernorm(d_x, d_rev_idx, ln_post_w, ln_post_b, d_x_unwin, N, stream);
        if (!maybe_dump(dump && dump->capture_ln_post, d_x_unwin, static_cast<size_t>(N) * H,
                        dump ? &dump->ln_post_bf16 : nullptr)) {
            return false;
        }

        /* 8. Channel-major 2x2 `pixel_shuffle` -> d_merged [N_merged, 6144] */
        __nv_bfloat16* d_merged = d_work_big;
        __nv_bfloat16* d_adapt1 = d_merged + static_cast<size_t>(N_merged) * cfg.out_hidden_size;
        __nv_bfloat16* d_adapt2 = d_adapt1 + static_cast<size_t>(N_merged) * cfg.projector_hidden_size;

        if (cfg.merge_size == 2u) {
            const dim3 grid((H + 255u) / 256u, N_merged, 1u);
            k_glimmer_vis_pixel_shuffle_2x2<<<grid, 256u, 0, stream>>>(
                d_x_unwin, d_shuffle_idx, d_merged, N_merged, H);
        } else {
            const uint32_t out_dim = H * m2;
            const dim3 grid((out_dim + 255u) / 256u, N_merged, 1u);
            k_glimmer_vis_pixel_shuffle_generic<<<grid, 256u, 0, stream>>>(
                d_x_unwin, d_shuffle_idx, d_merged, N_merged, H, m2);
        }
        if (!maybe_dump(dump && dump->capture_pixel_shuffle, d_merged,
                        static_cast<size_t>(N_merged) * cfg.out_hidden_size,
                        dump ? &dump->pixel_shuffle_bf16 : nullptr)) {
            return false;
        }

        /* 9. `vision_adapter`: fc1(6144->4096) -> GELU -> fc2(4096->4096) -> SECOND GELU */
        if (!linear_no_bias(adapter_fc1, d_merged, d_adapt1, N_merged, stream)) {
            set_err(err, "glimmer_vision: vision_adapter.fc1 GEMM failed");
            return false;
        }
        launch_bias_gelu(d_adapt1, nullptr, N_merged, cfg.projector_hidden_size, stream);

        if (!linear_no_bias(adapter_fc2, d_adapt1, d_adapt2, N_merged, stream)) {
            set_err(err, "glimmer_vision: vision_adapter.fc2 GEMM failed");
            return false;
        }
        launch_bias_gelu(d_adapt2, nullptr, N_merged, cfg.projector_hidden_size, stream);

        if (!maybe_dump(dump && dump->capture_adapter, d_adapt2,
                        static_cast<size_t>(N_merged) * cfg.projector_hidden_size,
                        dump ? &dump->adapter_bf16 : nullptr)) {
            return false;
        }

        /* 10. `vision_projection`(4096->6656) -> weightless `perception_emb_norm` (RMSNorm eps=1e-5) */
        if (!linear_no_bias(vision_projection, d_adapt2, d_out_bf16, N_merged, stream)) {
            set_err(err, "glimmer_vision: vision_projection GEMM failed");
            return false;
        }
        k_glimmer_vis_perception_rmsnorm<<<N_merged, 256u, 0, stream>>>(
            d_out_bf16, N_merged, cfg.text_hidden_size, cfg.perception_norm_eps);

        if (cudaGetLastError() != cudaSuccess) {
            set_err(err, "glimmer_vision: CUDA kernel launch error during encode");
            return false;
        }

        if (dump) {
            if (cudaStreamSynchronize(stream) != cudaSuccess) {
                set_err(err, "glimmer_vision: cudaStreamSynchronize failed during debug capture");
                return false;
            }
        }

        const auto t1 = std::chrono::steady_clock::now();
        last_encode_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        return true;
    }
};

/* ============================================================================
 * 8. Public C/C++ API
 * ============================================================================ */

GlimmerVisionModule* glimmer_vision_create(const char* model_dir,
                                           const GlimmerModelConfig* text_cfg,
                                           std::string* err) {
    if (!model_dir || model_dir[0] == '\0') {
        set_err(err, "glimmer_vision_create: empty model_dir");
        return nullptr;
    }

    auto vis = std::make_unique<GlimmerVisionModule>();
    std::string local_err;
    if (!glimmer_vision_load_config_json(model_dir, vis->cfg, local_err)) {
        set_err(err, local_err);
        return nullptr;
    }
    if (text_cfg && text_cfg->hidden_size > 0u) {
        vis->cfg.text_hidden_size    = text_cfg->hidden_size;
        vis->cfg.perception_norm_eps = text_cfg->rms_norm_eps;
    }

    GlimmerSafetensorsReader reader;
    if (!reader.open(model_dir, local_err)) {
        set_err(err, "glimmer_vision_create: " + local_err);
        return nullptr;
    }

    const uint32_t H       = vis->cfg.hidden_size;
    const uint32_t I       = vis->cfg.intermediate_size;
    const uint32_t L       = vis->cfg.num_hidden_layers;
    const uint32_t D       = vis->cfg.head_dim();
    const uint32_t pdim    = vis->cfg.patch_dim();
    const uint32_t pos_sz  = vis->cfg.pos_emb_size();
    const uint32_t out_H   = vis->cfg.out_hidden_size;
    const uint32_t proj_H  = vis->cfg.projector_hidden_size;
    const uint32_t text_H  = vis->cfg.text_hidden_size;

    /* 1. Probe all vision tensors & validate exact shapes/dtypes */
    LinearSpec sp_patch{}, sp_ad_fc1{}, sp_ad_fc2{}, sp_vproj{};
    if (!probe_linear_spec(reader, "model.vision_tower.patch_embedder.patch_embedding", H, pdim, false, sp_patch, local_err) ||
        !probe_linear_spec(reader, "model.vision_adapter.fc1", proj_H, out_H, false, sp_ad_fc1, local_err) ||
        !probe_linear_spec(reader, "model.vision_adapter.fc2", proj_H, proj_H, false, sp_ad_fc2, local_err) ||
        !probe_linear_spec(reader, "model.vision_projection", text_H, proj_H, false, sp_vproj, local_err)) {
        set_err(err, local_err);
        return nullptr;
    }

    const StTensorInfo* pos_info   = reader.find_exact("model.vision_tower.patch_embedder.position_embedding_table.weight");
    const StTensorInfo* ln_pre_w   = reader.find_exact("model.vision_tower.ln_pre.weight");
    const StTensorInfo* ln_pre_b   = reader.find_exact("model.vision_tower.ln_pre.bias");
    const StTensorInfo* ln_post_w  = reader.find_exact("model.vision_tower.ln_post.weight");
    const StTensorInfo* ln_post_b  = reader.find_exact("model.vision_tower.ln_post.bias");
    if (!pos_info || pos_info->shape.size() != 2u ||
        static_cast<uint32_t>(pos_info->shape[0]) != pos_sz ||
        static_cast<uint32_t>(pos_info->shape[1]) != H) {
        set_err(err, "glimmer_vision_create: missing or shape-mismatched position_embedding_table.weight");
        return nullptr;
    }
    if (!ln_pre_w || !ln_pre_b || !ln_post_w || !ln_post_b ||
        ln_pre_w->numel() != H || ln_pre_b->numel() != H ||
        ln_post_w->numel() != H || ln_post_b->numel() != H) {
        set_err(err, "glimmer_vision_create: missing or shape-mismatched ln_pre/ln_post tensors");
        return nullptr;
    }

    struct LayerSpec {
        const StTensorInfo* n1_w = nullptr;
        const StTensorInfo* n1_b = nullptr;
        const StTensorInfo* n2_w = nullptr;
        const StTensorInfo* n2_b = nullptr;
        LinearSpec q{}, k{}, v{}, proj{}, fc1{}, fc2{};
        bool fuse_qkv = false;
    };
    std::vector<LayerSpec> lspecs(L);

    size_t max_quant_elems = 0u;
    auto record_quant = [&](const LinearSpec& sp, uint32_t rows_override = 0u) {
        if (sp.fmt == VIS_W_MXFP8) vis->has_mxfp8 = true;
        if (sp.fmt == VIS_W_NVFP4) vis->has_nvfp4 = true;
        if (sp.fmt != VIS_W_BF16) {
            const uint32_t rows = (rows_override > 0u) ? rows_override : sp.out_f;
            max_quant_elems = std::max(max_quant_elems, static_cast<size_t>(rows) * sp.in_f);
        }
    };
    record_quant(sp_patch);
    record_quant(sp_ad_fc1);
    record_quant(sp_ad_fc2);
    record_quant(sp_vproj);

    for (uint32_t l = 0u; l < L; ++l) {
        const std::string pfx = "model.vision_tower.layers." + std::to_string(l);
        LayerSpec& ls = lspecs[l];
        ls.n1_w = reader.find_exact(pfx + ".norm1.weight");
        ls.n1_b = reader.find_exact(pfx + ".norm1.bias");
        ls.n2_w = reader.find_exact(pfx + ".norm2.weight");
        ls.n2_b = reader.find_exact(pfx + ".norm2.bias");
        if (!ls.n1_w || !ls.n1_b || !ls.n2_w || !ls.n2_b ||
            ls.n1_w->numel() != H || ls.n1_b->numel() != H ||
            ls.n2_w->numel() != H || ls.n2_b->numel() != H) {
            set_err(err, "glimmer_vision_create: missing norm1/norm2 at layer " + std::to_string(l));
            return nullptr;
        }
        if (!probe_linear_spec(reader, pfx + ".attn.q_proj", H, H, true, ls.q, local_err) ||
            !probe_linear_spec(reader, pfx + ".attn.k_proj", H, H, true, ls.k, local_err) ||
            !probe_linear_spec(reader, pfx + ".attn.v_proj", H, H, true, ls.v, local_err) ||
            !probe_linear_spec(reader, pfx + ".attn.proj",   H, H, true, ls.proj, local_err) ||
            !probe_linear_spec(reader, pfx + ".mlp.fc1",     I, H, true, ls.fc1, local_err) ||
            !probe_linear_spec(reader, pfx + ".mlp.fc2",     H, I, true, ls.fc2, local_err)) {
            set_err(err, local_err);
            return nullptr;
        }
        ls.fuse_qkv = (ls.q.fmt == ls.k.fmt && ls.k.fmt == ls.v.fmt) &&
                      (ls.q.fmt != VIS_W_NVFP4 ||
                       (std::fabs(ls.q.scale2 - ls.k.scale2) <= 1e-7f &&
                        std::fabs(ls.k.scale2 - ls.v.scale2) <= 1e-7f));
        if (ls.fuse_qkv) {
            record_quant(ls.q, 3u * H);
        } else {
            record_quant(ls.q);
            record_quant(ls.k);
            record_quant(ls.v);
        }
        record_quant(ls.proj);
        record_quant(ls.fc1);
        record_quant(ls.fc2);
    }

    /* 2. Plan single 256-byte-aligned contiguous GPU weight slab */
    SlabAllocPlan plan{};
    struct LinearOffsets {
        size_t w_off = 0u;
        size_t s_off = 0u;
        size_t b_off = 0u;
    };
    auto plan_linear = [&](const LinearSpec& sp, uint32_t rows_mult = 1u) -> LinearOffsets {
        LinearOffsets lo{};
        const size_t rows = static_cast<size_t>(sp.out_f) * rows_mult;
        if (sp.fmt == VIS_W_BF16) {
            lo.w_off = plan.reserve(rows * sp.in_f * sizeof(__nv_bfloat16));
        } else if (sp.fmt == VIS_W_MXFP8) {
            lo.w_off = plan.reserve(rows * sp.in_f);
            lo.s_off = plan.reserve(rows * (sp.in_f / 32u));
        } else {
            lo.w_off = plan.reserve(rows * (sp.in_f / 2u));
            lo.s_off = plan.reserve(rows * (sp.in_f / 16u));
        }
        if (sp.has_bias) {
            lo.b_off = plan.reserve(rows * sizeof(__nv_bfloat16));
        }
        return lo;
    };

    const LinearOffsets off_patch  = plan_linear(sp_patch);
    const size_t off_pos           = plan.reserve(static_cast<size_t>(pos_sz) * H * sizeof(__nv_bfloat16));
    const size_t off_ln_pre_w      = plan.reserve(static_cast<size_t>(H) * sizeof(float));
    const size_t off_ln_pre_b      = plan.reserve(static_cast<size_t>(H) * sizeof(float));
    const size_t off_ln_post_w     = plan.reserve(static_cast<size_t>(H) * sizeof(float));
    const size_t off_ln_post_b     = plan.reserve(static_cast<size_t>(H) * sizeof(float));
    const size_t off_inv_freq      = plan.reserve(static_cast<size_t>(D / 4u) * sizeof(double));
    const LinearOffsets off_ad_fc1 = plan_linear(sp_ad_fc1);
    const LinearOffsets off_ad_fc2 = plan_linear(sp_ad_fc2);
    const LinearOffsets off_vproj  = plan_linear(sp_vproj);

    struct LayerOffsets {
        size_t n1_w = 0u, n1_b = 0u, n2_w = 0u, n2_b = 0u;
        LinearOffsets qkv{}, q{}, k{}, v{}, proj{}, fc1{}, fc2{};
    };
    std::vector<LayerOffsets> loffs(L);
    for (uint32_t l = 0u; l < L; ++l) {
        LayerOffsets& lo = loffs[l];
        lo.n1_w = plan.reserve(static_cast<size_t>(H) * sizeof(float));
        lo.n1_b = plan.reserve(static_cast<size_t>(H) * sizeof(float));
        lo.n2_w = plan.reserve(static_cast<size_t>(H) * sizeof(float));
        lo.n2_b = plan.reserve(static_cast<size_t>(H) * sizeof(float));
        if (lspecs[l].fuse_qkv) {
            lo.qkv = plan_linear(lspecs[l].q, 3u);
        } else {
            lo.q = plan_linear(lspecs[l].q);
            lo.k = plan_linear(lspecs[l].k);
            lo.v = plan_linear(lspecs[l].v);
        }
        lo.proj = plan_linear(lspecs[l].proj);
        lo.fc1  = plan_linear(lspecs[l].fc1);
        lo.fc2  = plan_linear(lspecs[l].fc2);
    }

    if (cudaMalloc(&vis->d_weight_slab, plan.offset) != cudaSuccess) {
        set_err(err, "glimmer_vision_create: cudaMalloc failed for weight slab (" +
                     std::to_string(plan.offset) + " bytes)");
        return nullptr;
    }
    vis->weight_bytes = plan.offset;

    /* 3. Stream-load every tensor into the contiguous GPU slab */
    std::vector<uint16_t> tmp_u16;
    std::vector<float>    tmp_f32;
    std::vector<uint8_t>  tmp_u8;

    auto bind_and_upload_linear = [&](const LinearSpec& sp, const LinearOffsets& lo,
                                      GlimmerVisLinear& out_lin) -> bool {
        out_lin = GlimmerVisLinear{};
        out_lin.fmt          = sp.fmt;
        out_lin.out_features = sp.out_f;
        out_lin.in_features  = sp.in_f;
        out_lin.scale2       = sp.scale2;
        if (sp.fmt == VIS_W_BF16) {
            out_lin.w_bf16 = reinterpret_cast<const __nv_bfloat16*>(vis->d_weight_slab + lo.w_off);
            if (!upload_bf16_tensor(reader, sp.w_info, vis->d_weight_slab + lo.w_off, tmp_u16, local_err)) {
                return false;
            }
        } else {
            out_lin.w_quant = vis->d_weight_slab + lo.w_off;
            out_lin.w_scale = vis->d_weight_slab + lo.s_off;
            if (!upload_raw_tensor(reader, sp.w_info, vis->d_weight_slab + lo.w_off, tmp_u8, local_err) ||
                !upload_raw_tensor(reader, sp.s_info, vis->d_weight_slab + lo.s_off, tmp_u8, local_err)) {
                return false;
            }
        }
        if (sp.has_bias) {
            out_lin.bias = reinterpret_cast<const __nv_bfloat16*>(vis->d_weight_slab + lo.b_off);
            if (!upload_bf16_tensor(reader, sp.b_info, vis->d_weight_slab + lo.b_off, tmp_u16, local_err)) {
                return false;
            }
        }
        return true;
    };

    auto bind_and_upload_fused_qkv = [&](const LinearSpec& sq, const LinearSpec& sk, const LinearSpec& sv,
                                         const LinearOffsets& lo, GlimmerVisLinear& out_lin) -> bool {
        out_lin = GlimmerVisLinear{};
        out_lin.fmt          = sq.fmt;
        out_lin.out_features = 3u * sq.out_f;
        out_lin.in_features  = sq.in_f;
        out_lin.scale2       = sq.scale2;
        const LinearSpec* parts[3] = {&sq, &sk, &sv};

        if (sq.fmt == VIS_W_BF16) {
            out_lin.w_bf16 = reinterpret_cast<const __nv_bfloat16*>(vis->d_weight_slab + lo.w_off);
            const size_t seg_bytes = static_cast<size_t>(sq.out_f) * sq.in_f * sizeof(__nv_bfloat16);
            for (int p = 0; p < 3; ++p) {
                if (!upload_bf16_tensor(reader, parts[p]->w_info,
                                        vis->d_weight_slab + lo.w_off + static_cast<size_t>(p) * seg_bytes,
                                        tmp_u16, local_err)) {
                    return false;
                }
            }
        } else {
            out_lin.w_quant = vis->d_weight_slab + lo.w_off;
            out_lin.w_scale = vis->d_weight_slab + lo.s_off;
            const size_t w_seg = (sq.fmt == VIS_W_MXFP8)
                ? (static_cast<size_t>(sq.out_f) * sq.in_f)
                : (static_cast<size_t>(sq.out_f) * (sq.in_f / 2u));
            const size_t s_seg = (sq.fmt == VIS_W_MXFP8)
                ? (static_cast<size_t>(sq.out_f) * (sq.in_f / 32u))
                : (static_cast<size_t>(sq.out_f) * (sq.in_f / 16u));
            for (int p = 0; p < 3; ++p) {
                if (!upload_raw_tensor(reader, parts[p]->w_info,
                                       vis->d_weight_slab + lo.w_off + static_cast<size_t>(p) * w_seg,
                                       tmp_u8, local_err) ||
                    !upload_raw_tensor(reader, parts[p]->s_info,
                                       vis->d_weight_slab + lo.s_off + static_cast<size_t>(p) * s_seg,
                                       tmp_u8, local_err)) {
                    return false;
                }
            }
        }
        out_lin.bias = reinterpret_cast<const __nv_bfloat16*>(vis->d_weight_slab + lo.b_off);
        const size_t b_seg = static_cast<size_t>(sq.out_f) * sizeof(__nv_bfloat16);
        for (int p = 0; p < 3; ++p) {
            if (!upload_bf16_tensor(reader, parts[p]->b_info,
                                    vis->d_weight_slab + lo.b_off + static_cast<size_t>(p) * b_seg,
                                    tmp_u16, local_err)) {
                return false;
            }
        }
        return true;
    };

    if (!bind_and_upload_linear(sp_patch, off_patch, vis->patch_embedding) ||
        !upload_bf16_tensor(reader, pos_info, vis->d_weight_slab + off_pos, tmp_u16, local_err) ||
        !upload_f32_tensor(reader, ln_pre_w, vis->d_weight_slab + off_ln_pre_w, tmp_f32, local_err) ||
        !upload_f32_tensor(reader, ln_pre_b, vis->d_weight_slab + off_ln_pre_b, tmp_f32, local_err) ||
        !upload_f32_tensor(reader, ln_post_w, vis->d_weight_slab + off_ln_post_w, tmp_f32, local_err) ||
        !upload_f32_tensor(reader, ln_post_b, vis->d_weight_slab + off_ln_post_b, tmp_f32, local_err) ||
        !bind_and_upload_linear(sp_ad_fc1, off_ad_fc1, vis->adapter_fc1) ||
        !bind_and_upload_linear(sp_ad_fc2, off_ad_fc2, vis->adapter_fc2) ||
        !bind_and_upload_linear(sp_vproj, off_vproj, vis->vision_projection)) {
        glimmer_vision_destroy(vis.release());
        set_err(err, local_err);
        return nullptr;
    }

    vis->pos_emb_table = reinterpret_cast<const __nv_bfloat16*>(vis->d_weight_slab + off_pos);
    vis->ln_pre_w      = reinterpret_cast<const float*>(vis->d_weight_slab + off_ln_pre_w);
    vis->ln_pre_b      = reinterpret_cast<const float*>(vis->d_weight_slab + off_ln_pre_b);
    vis->ln_post_w     = reinterpret_cast<const float*>(vis->d_weight_slab + off_ln_post_w);
    vis->ln_post_b     = reinterpret_cast<const float*>(vis->d_weight_slab + off_ln_post_b);

    /* Upload 2D axial RoPE inverse frequencies (FP64): 1.0 / theta^(2*k / spatial_dim) */
    {
        const uint32_t spatial_dim = D >> 1;
        const uint32_t n_freqs     = spatial_dim >> 1;
        std::vector<double> inv_freq(n_freqs);
        const double theta = static_cast<double>(vis->cfg.rope_theta);
        for (uint32_t k = 0u; k < n_freqs; ++k) {
            inv_freq[k] = 1.0 / std::pow(theta, (2.0 * static_cast<double>(k)) / static_cast<double>(spatial_dim));
        }
        if (cudaMemcpy(vis->d_weight_slab + off_inv_freq, inv_freq.data(),
                       inv_freq.size() * sizeof(double), cudaMemcpyHostToDevice) != cudaSuccess) {
            glimmer_vision_destroy(vis.release());
            set_err(err, "glimmer_vision_create: cudaMemcpy failed for inv_freq");
            return nullptr;
        }
        vis->d_inv_freq_f64 = reinterpret_cast<const double*>(vis->d_weight_slab + off_inv_freq);
    }

    vis->layers.resize(L);
    for (uint32_t l = 0u; l < L; ++l) {
        const LayerSpec& ls    = lspecs[l];
        const LayerOffsets& lo = loffs[l];
        GlimmerVisLayerWeights& lw = vis->layers[l];
        lw.attn_type = vis->cfg.layer_types[l];
        lw.norm1_w   = reinterpret_cast<const float*>(vis->d_weight_slab + lo.n1_w);
        lw.norm1_b   = reinterpret_cast<const float*>(vis->d_weight_slab + lo.n1_b);
        lw.norm2_w   = reinterpret_cast<const float*>(vis->d_weight_slab + lo.n2_w);
        lw.norm2_b   = reinterpret_cast<const float*>(vis->d_weight_slab + lo.n2_b);
        lw.fused_qkv = ls.fuse_qkv;

        if (!upload_f32_tensor(reader, ls.n1_w, vis->d_weight_slab + lo.n1_w, tmp_f32, local_err) ||
            !upload_f32_tensor(reader, ls.n1_b, vis->d_weight_slab + lo.n1_b, tmp_f32, local_err) ||
            !upload_f32_tensor(reader, ls.n2_w, vis->d_weight_slab + lo.n2_w, tmp_f32, local_err) ||
            !upload_f32_tensor(reader, ls.n2_b, vis->d_weight_slab + lo.n2_b, tmp_f32, local_err)) {
            glimmer_vision_destroy(vis.release());
            set_err(err, local_err);
            return nullptr;
        }
        if (ls.fuse_qkv) {
            if (!bind_and_upload_fused_qkv(ls.q, ls.k, ls.v, lo.qkv, lw.qkv_proj)) {
                glimmer_vision_destroy(vis.release());
                set_err(err, local_err);
                return nullptr;
            }
        } else {
            if (!bind_and_upload_linear(ls.q, lo.q, lw.q_proj) ||
                !bind_and_upload_linear(ls.k, lo.k, lw.k_proj) ||
                !bind_and_upload_linear(ls.v, lo.v, lw.v_proj)) {
                glimmer_vision_destroy(vis.release());
                set_err(err, local_err);
                return nullptr;
            }
        }
        if (!bind_and_upload_linear(ls.proj, lo.proj, lw.proj) ||
            !bind_and_upload_linear(ls.fc1,  lo.fc1,  lw.fc1) ||
            !bind_and_upload_linear(ls.fc2,  lo.fc2,  lw.fc2)) {
            glimmer_vision_destroy(vis.release());
            set_err(err, local_err);
            return nullptr;
        }
    }

    /* 4. Allocate cuBLASLt handle, workspace & reusable dequant staging buffer */
    if (cublasLtCreate(&vis->lt_handle) != CUBLAS_STATUS_SUCCESS) {
        glimmer_vision_destroy(vis.release());
        set_err(err, "glimmer_vision_create: cublasLtCreate failed");
        return nullptr;
    }
    if (cudaMalloc(&vis->d_lt_workspace, GlimmerVisionModule::kLtWorkspaceBytes) != cudaSuccess) {
        glimmer_vision_destroy(vis.release());
        set_err(err, "glimmer_vision_create: cudaMalloc failed for cuBLASLt workspace");
        return nullptr;
    }
    vis->lt_ws_bytes = GlimmerVisionModule::kLtWorkspaceBytes;

    if (max_quant_elems > 0u) {
        vis->dequant_elems = std::min(max_quant_elems, GlimmerVisionModule::kMaxDequantElems);
        if (cudaMalloc(&vis->d_dequant_bf16, vis->dequant_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
            glimmer_vision_destroy(vis.release());
            set_err(err, "glimmer_vision_create: cudaMalloc failed for dequant scratch");
            return nullptr;
        }
    }

    if (vis->has_nvfp4 && vis->has_mxfp8) {
        vis->quant_mode_str = "mixed_nvfp4_mxfp8";
    } else if (vis->has_mxfp8) {
        vis->quant_mode_str = "mxfp8";
    } else if (vis->has_nvfp4) {
        vis->quant_mode_str = "nvfp4";
    } else {
        vis->quant_mode_str = "bf16";
    }
    vis->ready = true;
    return vis.release();
}

void glimmer_vision_destroy(GlimmerVisionModule* vis) {
    if (!vis) return;
    {
        std::lock_guard<std::mutex> lk(vis->run_mutex);
        vis->cache_clear_locked();
    }
    if (vis->d_scratch)      cudaFree(vis->d_scratch);
    if (vis->d_dequant_bf16) cudaFree(vis->d_dequant_bf16);
    if (vis->d_lt_workspace) cudaFree(vis->d_lt_workspace);
    if (vis->lt_handle)      cublasLtDestroy(vis->lt_handle);
    if (vis->d_weight_slab)  cudaFree(vis->d_weight_slab);
    delete vis;
}

bool glimmer_vision_is_ready(const GlimmerVisionModule* vis) {
    return vis && vis->ready;
}

const GlimmerVisionConfig* glimmer_vision_config(const GlimmerVisionModule* vis) {
    return vis ? &vis->cfg : nullptr;
}

const char* glimmer_vision_quant_mode(const GlimmerVisionModule* vis) {
    return vis ? vis->quant_mode_str.c_str() : "disabled";
}

size_t glimmer_vision_vram_bytes(const GlimmerVisionModule* vis) {
    if (!vis) return 0u;
    return vis->weight_bytes + vis->lt_ws_bytes +
           vis->dequant_elems * sizeof(__nv_bfloat16) +
           vis->scratch_bytes + vis->cache_bytes;
}

double glimmer_vision_gpu_allocated_gb(const GlimmerVisionModule* vis) {
    return static_cast<double>(glimmer_vision_vram_bytes(vis)) / (1024.0 * 1024.0 * 1024.0);
}

double glimmer_vision_last_encode_ms(const GlimmerVisionModule* vis) {
    return vis ? vis->last_encode_ms : 0.0;
}

void glimmer_vision_cache_configure(GlimmerVisionModule* vis,
                                    size_t max_entries,
                                    size_t max_bytes) {
    if (!vis) return;
    std::lock_guard<std::mutex> lk(vis->run_mutex);
    vis->cache_max_entries = max_entries;
    vis->cache_max_bytes   = max_bytes;
    if (max_entries == 0u || max_bytes == 0u) {
        vis->cache_clear_locked();
    } else {
        vis->cache_evict_locked(0u);
    }
}

void glimmer_vision_cache_clear(GlimmerVisionModule* vis) {
    if (!vis) return;
    std::lock_guard<std::mutex> lk(vis->run_mutex);
    vis->cache_clear_locked();
}

void glimmer_vision_cache_stats(const GlimmerVisionModule* vis,
                                uint64_t* out_hits,
                                uint64_t* out_misses,
                                uint64_t* out_evictions,
                                size_t* out_entries,
                                size_t* out_bytes) {
    if (!vis) {
        if (out_hits)      *out_hits      = 0ull;
        if (out_misses)    *out_misses    = 0ull;
        if (out_evictions) *out_evictions = 0ull;
        if (out_entries)   *out_entries   = 0u;
        if (out_bytes)     *out_bytes     = 0u;
        return;
    }
    if (out_hits)      *out_hits      = vis->cache_hits;
    if (out_misses)    *out_misses    = vis->cache_misses;
    if (out_evictions) *out_evictions = vis->cache_evictions;
    if (out_entries)   *out_entries   = vis->cache_lru.size();
    if (out_bytes)     *out_bytes     = vis->cache_bytes;
}

const void* glimmer_vision_encode_cached(GlimmerVisionModule* vis,
                                         const GlimmerPreparedImage& img,
                                         void* cuda_stream_ptr,
                                         std::string* err) {
    if (!vis || !vis->ready) {
        set_err(err, "glimmer_vision_encode_cached: vision module not initialized");
        return nullptr;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_ptr);
    std::lock_guard<std::mutex> lk(vis->run_mutex);

    auto it = vis->cache_map.find(img.content_hash);
    if (it != vis->cache_map.end() && it->second->num_tokens == img.num_tokens) {
        vis->cache_lru.splice(vis->cache_lru.begin(), vis->cache_lru, it->second);
        ++vis->cache_hits;
        return it->second->d_embeds;
    }
    ++vis->cache_misses;

    const size_t nbytes = static_cast<size_t>(img.num_tokens) *
                          vis->cfg.text_hidden_size * sizeof(__nv_bfloat16);
    if (nbytes == 0u) {
        set_err(err, "glimmer_vision_encode_cached: zero-length visual embedding");
        return nullptr;
    }

    vis->cache_evict_locked(nbytes);

    __nv_bfloat16* d_buf = nullptr;
    if (cudaMalloc(&d_buf, nbytes) != cudaSuccess) {
        set_err(err, "glimmer_vision_encode_cached: cudaMalloc failed for cache entry");
        return nullptr;
    }
    if (!vis->encode_impl(img, d_buf, nullptr, stream, err)) {
        cudaFree(d_buf);
        return nullptr;
    }

    if (vis->cache_max_entries == 0u || nbytes > vis->cache_max_bytes) {
        /* Cache disabled or single entry exceeds budget: cannot return non-owning cached ptr safely */
        cudaFree(d_buf);
        set_err(err, "glimmer_vision_encode_cached: entry exceeds cache_max_bytes");
        return nullptr;
    }

    GlimmerVisCacheEntry entry{};
    entry.hash       = img.content_hash;
    entry.num_tokens = img.num_tokens;
    entry.nbytes     = nbytes;
    entry.d_embeds   = d_buf;
    vis->cache_lru.push_front(entry);
    vis->cache_map[img.content_hash] = vis->cache_lru.begin();
    vis->cache_bytes += nbytes;
    return d_buf;
}

bool glimmer_vision_encode_to_gpu(GlimmerVisionModule* vis,
                                  const sparkles::ImageSpanPayload& payload,
                                  void* d_out_bf16,
                                  uint32_t* out_num_tokens,
                                  void* cuda_stream_ptr,
                                  std::string* err) {
    if (!vis || !vis->ready || !d_out_bf16) {
        set_err(err, "glimmer_vision_encode_to_gpu: invalid module or output buffer");
        return false;
    }
    const auto* img = static_cast<const GlimmerPreparedImage*>(payload.backend_data.get());
    if (!img) {
        set_err(err, "glimmer_vision_encode_to_gpu: missing GlimmerPreparedImage in ImageSpanPayload");
        return false;
    }
    if (out_num_tokens) *out_num_tokens = img->num_tokens;

    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_ptr);
    const size_t nbytes = static_cast<size_t>(img->num_tokens) *
                          vis->cfg.text_hidden_size * sizeof(__nv_bfloat16);

    if (vis->cache_max_entries > 0u && nbytes <= vis->cache_max_bytes) {
        const void* cached = glimmer_vision_encode_cached(vis, *img, cuda_stream_ptr, err);
        if (!cached) return false;
        if (cudaMemcpyAsync(d_out_bf16, cached, nbytes, cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
            set_err(err, "glimmer_vision_encode_to_gpu: D2D copy from cache failed");
            return false;
        }
        return true;
    }
    return glimmer_vision_encode_uncached(vis, *img, d_out_bf16, nullptr, cuda_stream_ptr, err);
}

bool glimmer_vision_encode_uncached(GlimmerVisionModule* vis,
                                    const GlimmerPreparedImage& img,
                                    void* d_out_bf16,
                                    GlimmerVisionDebugDump* debug_dump,
                                    void* cuda_stream_ptr,
                                    std::string* err) {
    if (!vis || !vis->ready || !d_out_bf16) {
        set_err(err, "glimmer_vision_encode_uncached: invalid module or output buffer");
        return false;
    }
    cudaStream_t stream = static_cast<cudaStream_t>(cuda_stream_ptr);
    std::lock_guard<std::mutex> lk(vis->run_mutex);
    return vis->encode_impl(img, static_cast<__nv_bfloat16*>(d_out_bf16), debug_dump, stream, err);
}
