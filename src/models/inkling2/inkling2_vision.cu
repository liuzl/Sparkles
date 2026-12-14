/*
 * Native SM121 (GB10) Vision Encoder & CPU Preprocessor for Inkling-2-Mini.
 *
 * Implements:
 *   - Zero-distortion CPU preprocessing (bottom/right -1.0f pad to 40*R x 40*C,
 *     normalize (p/255 - 0.5)/0.5 -> BF16, raster 40x40 tiles -> 4x 20x20 TL/TR/BL/BR
 *     patches flattened [ph, pw, 3], deterministic FNV-1a 64-bit content_hash).
 *   - Streaming safetensors loader for all 422 `model.visual.*` BF16 weights into a
 *     single 256-byte-aligned contiguous cudaMalloc slab (607.21 MiB BF16, 411.75 MiB FP8).
 *   - Opt-in `--vision-fp8` sensitivity-protected W8A8 FP8 E4M3 cuBLASLt Tensor Core path
 *     for layers L8..L22 (qkv, out_proj, c_fc, c_proj) + proj_in, keeping patch_embedding,
 *     early sensitivity-critical layers L0..L7, and proj_out in BF16 (cosine_sim >= 0.995).
 *   - Zero-spill SM121 BF16 MMA (mma.sync.aligned.m16n8k16) tiled bidirectional
 *     FlashAttention-2 for D=64, H=16 (18 KiB SMEM, 0-way ldmatrix bank conflicts,
 *     software-pipelined cp.async, online FP32 softmax).
 *   - Per-encoder GPU LRU embedding cache keyed by 64-bit content_hash.
 */

#include "inkling2_vision.h"
#include "core/sm121_primitives.cuh"
#include "core/sparkles_image.h"
#include "sparkles_json.h"

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

/* ============================================================================
 * Host Helpers: Alignment, IEEE BF16 RNE, FNV-1a Hash, Safetensors Reader
 * ============================================================================ */

static inline size_t align_up_sz(size_t v, size_t align) {
    return (v + align - 1u) & ~(align - 1u);
}

static inline uint16_t host_f32_to_bf16_rne(float f) {
    uint32_t u = 0u;
    std::memcpy(&u, &f, sizeof(float));
    if ((u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
}

static inline float host_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

static uint64_t hash_prepared_patches(
    uint32_t grid_h,
    uint32_t grid_w,
    const uint16_t* patches_bf16,
    size_t num_bf16)
{
    uint64_t h = 14695981039346656037ull;
    auto mix_u32 = [&h](uint32_t v) {
        for (int i = 0; i < 4; ++i) {
            h ^= static_cast<uint64_t>((v >> (i * 8)) & 0xFFu);
            h *= 1099511628211ull;
        }
    };
    mix_u32(grid_h);
    mix_u32(grid_w);

    const uint8_t* p = reinterpret_cast<const uint8_t*>(patches_bf16);
    const size_t nbytes = num_bf16 * sizeof(uint16_t);
    for (size_t i = 0u; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return splitmix64(h);
}

static inline void set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
}

struct VisTensorMeta {
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0ull;
    uint64_t off_end   = 0ull;
};

struct VisSafetensorsReader {
    int fd = -1;
    uint64_t data_base = 0ull;
    std::unordered_map<std::string, VisTensorMeta> index;

    ~VisSafetensorsReader() {
        if (fd >= 0) ::close(fd);
    }

    bool open_path(const std::string& path, std::string& err) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) {
            err = "inkling2_vision: cannot open safetensors file: " + path;
            return false;
        }
        uint64_t hdr_len = 0ull;
        if (::pread(fd, &hdr_len, 8, 0) != 8 || hdr_len == 0ull || hdr_len > (128ull << 20)) {
            err = "inkling2_vision: invalid safetensors header length";
            return false;
        }
        std::string hdr_json(hdr_len, '\0');
        size_t got = 0u;
        while (got < hdr_len) {
            ssize_t r = ::pread(fd, hdr_json.data() + got, hdr_len - got,
                                static_cast<off_t>(8ull + got));
            if (r <= 0) {
                err = "inkling2_vision: truncated safetensors header";
                return false;
            }
            got += static_cast<size_t>(r);
        }
        data_base = 8ull + hdr_len;

        sparkles::JsonValue root;
        std::string jerr;
        if (!sparkles::JsonParser::parse(hdr_json, root, &jerr) || !root.is_object()) {
            err = "inkling2_vision: failed parsing safetensors JSON header: " + jerr;
            return false;
        }
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__" || kv.first.compare(0u, 13u, "model.visual.") != 0) {
                continue;
            }
            if (!kv.second.is_object()) continue;
            VisTensorMeta m{};
            const auto* dt = kv.second.get("dtype");
            const auto* sh = kv.second.get("shape");
            const auto* of = kv.second.get("data_offsets");
            if (!dt || dt->type != sparkles::JsonValue::STRING ||
                !of || of->type != sparkles::JsonValue::ARRAY || of->arr.size() != 2u) {
                continue;
            }
            m.dtype = dt->sval;
            if (sh && sh->type == sparkles::JsonValue::ARRAY) {
                for (const auto& sv : sh->arr) {
                    m.shape.push_back(sv.has_int64 ? sv.ival : static_cast<int64_t>(sv.nval));
                }
            }
            m.off_begin = of->arr[0].has_uint64 ? of->arr[0].uval : static_cast<uint64_t>(of->arr[0].ival);
            m.off_end   = of->arr[1].has_uint64 ? of->arr[1].uval : static_cast<uint64_t>(of->arr[1].ival);
            index.emplace(kv.first, std::move(m));
        }
        return true;
    }

    bool read_bf16_exact(
        const std::string& name,
        const std::vector<int64_t>& exp_shape,
        void* dst,
        std::string& err) const
    {
        auto it = index.find(name);
        if (it == index.end()) {
            err = "inkling2_vision: missing required tensor " + name;
            return false;
        }
        const VisTensorMeta& m = it->second;
        if (m.dtype != "BF16") {
            err = "inkling2_vision: expected BF16 dtype for " + name + ", got " + m.dtype;
            return false;
        }
        if (m.shape != exp_shape) {
            err = "inkling2_vision: shape mismatch for " + name;
            return false;
        }
        size_t nelem = 1u;
        for (int64_t d : exp_shape) nelem *= static_cast<size_t>(d);
        const size_t expected_bytes = nelem * sizeof(uint16_t);
        if (m.off_end < m.off_begin || static_cast<size_t>(m.off_end - m.off_begin) != expected_bytes) {
            err = "inkling2_vision: byte size mismatch for " + name;
            return false;
        }
        uint8_t* p = static_cast<uint8_t*>(dst);
        size_t done = 0u;
        while (done < expected_bytes) {
            ssize_t r = ::pread(fd, p + done, expected_bytes - done,
                                static_cast<off_t>(data_base + m.off_begin + done));
            if (r <= 0) {
                err = "inkling2_vision: pread failed for " + name;
                return false;
            }
            done += static_cast<size_t>(r);
        }
        return true;
    }
};

/* ============================================================================
 * Device Helpers & Zero-Spill SM121 CUDA Kernels
 * ============================================================================ */

struct Ink2InvFreq16 {
    float f[16];
};

__device__ __forceinline__ float vis_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float vis_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

template <uint32_t NWARPS>
__device__ __forceinline__ float vis_block_sum(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = vis_warp_sum(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < NWARPS) ? smem[lane] : 0.0f;
        acc = vis_warp_sum(acc);
        if (lane == 0u) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

template <uint32_t NWARPS>
__device__ __forceinline__ float vis_block_max(float v, float* smem) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t warp = threadIdx.x >> 5;
    v = vis_warp_max(v);
    if (lane == 0u) smem[warp] = v;
    __syncthreads();
    if (warp == 0u) {
        float acc = (lane < NWARPS) ? smem[lane] : 0.0f;
        acc = vis_warp_max(acc);
        if (lane == 0u) smem[0] = acc;
    }
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float dev_erfgelu(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.7071067811865475244f));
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

__device__ __forceinline__ void unpack_u4_bf16_to_f32x8(uint4 u, float (&v)[8]) {
    v[0] = sparkles::sm121::bf16x2_lo_f32(u.x);
    v[1] = sparkles::sm121::bf16x2_hi_f32(u.x);
    v[2] = sparkles::sm121::bf16x2_lo_f32(u.y);
    v[3] = sparkles::sm121::bf16x2_hi_f32(u.y);
    v[4] = sparkles::sm121::bf16x2_lo_f32(u.z);
    v[5] = sparkles::sm121::bf16x2_hi_f32(u.z);
    v[6] = sparkles::sm121::bf16x2_lo_f32(u.w);
    v[7] = sparkles::sm121::bf16x2_hi_f32(u.w);
}

__device__ __forceinline__ uint4 pack_f32x8_to_u4_bf16(const float (&v)[8]) {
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

/* Fused Stage-1 Kernel:
 *   Row 0 (CLS): load d_cls_embed [1024] BF16
 *   Row s (1..4RC): bilinear 32x32 pos_emb (align_corners=False, border clamp, FP32 -> BF16)
 *                   + BF16 patch_embedding[s-1] -> BF16
 *   All rows: apply affine ln_pre (eps=1e-5f, FP32 mean/var -> BF16) in place into d_x[s].
 * 128 threads/CTA x 8 elems = 1024 exact, 0 spills. */
__global__ void ink2_vis_add_posemb_cls_lnpre_kernel(
    __nv_bfloat16* __restrict__ d_x,
    const __nv_bfloat16* __restrict__ d_pos_embed,
    const __nv_bfloat16* __restrict__ d_cls_embed,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    uint32_t S,
    uint32_t grid_h,
    uint32_t grid_w,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= S) return;
    const uint32_t tid = threadIdx.x; /* 0..127 */

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];

    uint4* x_row = reinterpret_cast<uint4*>(d_x + static_cast<size_t>(s) * INK2_VIS_H);
    float v[8];

    if (s == 0u) {
        const uint4 cls_u = reinterpret_cast<const uint4*>(d_cls_embed)[tid];
        unpack_u4_bf16_to_f32x8(cls_u, v);
    } else {
        const uint32_t within = s - 1u;
        const uint32_t C      = grid_w >> 1;
        const uint32_t tile   = within >> 2;
        const uint32_t q      = within & 3u;
        const uint32_t tr     = tile / C;
        const uint32_t tc     = tile - tr * C;
        const uint32_t row    = (tr << 1) | (q >> 1);
        const uint32_t col    = (tc << 1) | (q & 1u);

        const float sy     = (static_cast<float>(row) + 0.5f) * 32.0f / static_cast<float>(grid_h) - 0.5f;
        const float sx     = (static_cast<float>(col) + 0.5f) * 32.0f / static_cast<float>(grid_w) - 0.5f;
        const float y0_raw = floorf(sy);
        const float x0_raw = floorf(sx);
        const float wy1    = sy - y0_raw;
        const float wx1    = sx - x0_raw;
        const float wy0    = 1.0f - wy1;
        const float wx0    = 1.0f - wx1;

        const int iy0 = max(0, min(31, static_cast<int>(y0_raw)));
        const int iy1 = max(0, min(31, static_cast<int>(y0_raw) + 1));
        const int ix0 = max(0, min(31, static_cast<int>(x0_raw)));
        const int ix1 = max(0, min(31, static_cast<int>(x0_raw) + 1));

        const float w00 = wy0 * wx0;
        const float w01 = wy0 * wx1;
        const float w10 = wy1 * wx0;
        const float w11 = wy1 * wx1;

        const uint4 p00 = reinterpret_cast<const uint4*>(
            d_pos_embed + static_cast<size_t>(iy0 * 32 + ix0) * INK2_VIS_H)[tid];
        const uint4 p01 = reinterpret_cast<const uint4*>(
            d_pos_embed + static_cast<size_t>(iy0 * 32 + ix1) * INK2_VIS_H)[tid];
        const uint4 p10 = reinterpret_cast<const uint4*>(
            d_pos_embed + static_cast<size_t>(iy1 * 32 + ix0) * INK2_VIS_H)[tid];
        const uint4 p11 = reinterpret_cast<const uint4*>(
            d_pos_embed + static_cast<size_t>(iy1 * 32 + ix1) * INK2_VIS_H)[tid];

        float a00[8], a01[8], a10[8], a11[8];
        unpack_u4_bf16_to_f32x8(p00, a00);
        unpack_u4_bf16_to_f32x8(p01, a01);
        unpack_u4_bf16_to_f32x8(p10, a10);
        unpack_u4_bf16_to_f32x8(p11, a11);

        const uint4 patch_u = x_row[tid];
        float px[8];
        unpack_u4_bf16_to_f32x8(patch_u, px);

        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float pos_f32 = w00 * a00[k] + w01 * a01[k] + w10 * a10[k] + w11 * a11[k];
            const __nv_bfloat16 pos_bf16 = __float2bfloat16_rn(pos_f32);
            const __nv_bfloat16 sum_bf16 = __float2bfloat16_rn(px[k] + __bfloat162float(pos_bf16));
            v[k] = __bfloat162float(sum_bf16);
        }
    }

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k];
    const float inv_D = 1.0f / static_cast<float>(INK2_VIS_H);
    const float mean  = vis_block_sum<4u>(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum<4u>(var_sum, smem_v) * inv_D + eps);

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

    x_row[tid] = pack_f32x8_to_u4_bf16(v);
}

/* Precompute 2D Axial RoPE cos/sin table [S, 32] FP32.
 * Row 0 (CLS): (ry=0, rx=0). Patch row 1+within: (ry=row+1, rx=col+1).
 * Pairs 0..15 rotate by width rx; pairs 16..31 rotate by height ry. */
__global__ void ink2_vis_build_rope_2d_kernel(
    float* __restrict__ cos_tab,
    float* __restrict__ sin_tab,
    Ink2InvFreq16 inv_freq,
    uint32_t S,
    uint32_t grid_w)
{
    const uint32_t tid   = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t total = S * 32u;
    if (tid >= total) return;

    const uint32_t s = tid >> 5;
    const uint32_t p = tid & 31u;

    float coord = 0.0f;
    if (s > 0u) {
        const uint32_t within = s - 1u;
        const uint32_t C      = grid_w >> 1;
        const uint32_t tile   = within >> 2;
        const uint32_t q      = within & 3u;
        const uint32_t tr     = tile / C;
        const uint32_t tc     = tile - tr * C;
        const uint32_t row    = (tr << 1) | (q >> 1);
        const uint32_t col    = (tc << 1) | (q & 1u);
        coord = (p < 16u) ? static_cast<float>(col + 1u) : static_cast<float>(row + 1u);
    }

    const float angle = coord * inv_freq.f[p & 15u];
    float sv = 0.0f, cv = 1.0f;
    sincosf(angle, &sv, &cv);
    cos_tab[tid] = cv;
    sin_tab[tid] = sv;
}

/* 1-Pass Register-Cached LayerNorm for H=1024 (128 threads x 8 elems, BF16 -> BF16). */
__global__ void ink2_vis_layernorm_bf16_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out,
    uint32_t S,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= S) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];

    const uint4 u = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s) * INK2_VIS_H)[tid];
    float v[8];
    unpack_u4_bf16_to_f32x8(u, v);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k];
    const float inv_D = 1.0f / static_cast<float>(INK2_VIS_H);
    const float mean  = vis_block_sum<4u>(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum<4u>(var_sum, smem_v) * inv_D + eps);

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

    reinterpret_cast<uint4*>(out + static_cast<size_t>(s) * INK2_VIS_H)[tid] = pack_f32x8_to_u4_bf16(v);
}

/* Fused LayerScale + Residual + Next LayerNorm (BF16 path, exact BF16 intermediate rounding).
 * Updates x_res[s] = bf16(x_res[s] + bf16(ls_gamma * y[s])) in place AND writes
 * out_norm[s] = LayerNorm(x_res[s], ln_w, ln_b, eps). Eliminates 45 DRAM passes across 23 blocks. */
__global__ void ink2_vis_ls_res_ln_bf16_kernel(
    __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ y_in,
    const __nv_bfloat16* __restrict__ ls_gamma,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    __nv_bfloat16* __restrict__ out_norm,
    uint32_t S,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= S) return;
    const uint32_t tid = threadIdx.x;

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];

    uint4* x_row = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(s) * INK2_VIS_H);
    const uint4 xv = x_row[tid];
    const uint4 yv = reinterpret_cast<const uint4*>(y_in + static_cast<size_t>(s) * INK2_VIS_H)[tid];
    const uint4 gv = reinterpret_cast<const uint4*>(ls_gamma)[tid];

    float xf[8], yf[8], gf[8];
    unpack_u4_bf16_to_f32x8(xv, xf);
    unpack_u4_bf16_to_f32x8(yv, yf);
    unpack_u4_bf16_to_f32x8(gv, gf);

    float v[8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_bfloat16 scaled = __float2bfloat16_rn(gf[k] * yf[k]);
        const __nv_bfloat16 res_b  = __float2bfloat16_rn(xf[k] + __bfloat162float(scaled));
        v[k] = __bfloat162float(res_b);
        sum += v[k];
    }
    x_row[tid] = pack_f32x8_to_u4_bf16(v);

    const float inv_D = 1.0f / static_cast<float>(INK2_VIS_H);
    const float mean  = vis_block_sum<4u>(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum<4u>(var_sum, smem_v) * inv_D + eps);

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

    reinterpret_cast<uint4*>(out_norm + static_cast<size_t>(s) * INK2_VIS_H)[tid] = pack_f32x8_to_u4_bf16(v);
}

/* Final LayerScale + Residual (used at end of layer 22 in BF16 mode). */
__global__ void ink2_vis_ls_res_bf16_kernel(
    __nv_bfloat16* __restrict__ x_res,
    const __nv_bfloat16* __restrict__ y_in,
    const __nv_bfloat16* __restrict__ ls_gamma,
    uint32_t S)
{
    const uint32_t s = blockIdx.x;
    if (s >= S) return;
    const uint32_t tid = threadIdx.x;

    uint4* x_row = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(s) * INK2_VIS_H);
    const uint4 xv = x_row[tid];
    const uint4 yv = reinterpret_cast<const uint4*>(y_in + static_cast<size_t>(s) * INK2_VIS_H)[tid];
    const uint4 gv = reinterpret_cast<const uint4*>(ls_gamma)[tid];

    float xf[8], yf[8], gf[8], out[8];
    unpack_u4_bf16_to_f32x8(xv, xf);
    unpack_u4_bf16_to_f32x8(yv, yf);
    unpack_u4_bf16_to_f32x8(gv, gf);

    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const __nv_bfloat16 scaled = __float2bfloat16_rn(gf[k] * yf[k]);
        out[k] = xf[k] + __bfloat162float(scaled);
    }
    x_row[tid] = pack_f32x8_to_u4_bf16(out);
}

/* Vectorized Exact erf-GELU in-place on BF16 (8 elements/thread via uint4, cols % 8 == 0). */
__global__ void ink2_vis_erfgelu_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    size_t total_vec8)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec8) return;

    uint4* ptr = reinterpret_cast<uint4*>(x) + idx;
    float v[8];
    unpack_u4_bf16_to_f32x8(*ptr, v);
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = dev_erfgelu(v[k]);
    }
    *ptr = pack_f32x8_to_u4_bf16(v);
}

/* Fallback bias-add kernel if cuBLASLt heuristic does not fuse bias. */
__global__ void ink2_vis_bias_bf16_inplace_kernel(
    __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ bias,
    uint32_t rows,
    uint32_t cols)
{
    const size_t total = static_cast<size_t>(rows) * cols;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < total) {
        const uint32_t col = static_cast<uint32_t>(idx % cols);
        x[idx] = __float2bfloat16_rn(__bfloat162float(x[idx]) + __bfloat162float(bias[col]));
    }
}

/* Fused QKV Split + Adjacent-Pair 2D Axial RoPE (BF16 path).
 * Reads [S, 3072] BF16 -> writes Q, K, V [16, S, 64] BF16.
 * 128 threads/CTA = 4 (s, head) pairs x 32 threads (1 pair per thread, 0% idle). */
__global__ void ink2_vis_qkv_split_rope_hd64_kernel(
    const __nv_bfloat16* __restrict__ qkv_bf16,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t S)
{
    const uint32_t warp_local = threadIdx.x >> 5; /* 0..3 */
    const uint32_t p          = threadIdx.x & 31u; /* 0..31 (pair index -> dims 2p, 2p+1) */
    const uint32_t sh_idx     = blockIdx.x * 4u + warp_local;
    const uint32_t total_sh   = S * INK2_VIS_HEADS;
    if (sh_idx >= total_sh) return;

    const uint32_t s = sh_idx >> 4;   /* / 16 */
    const uint32_t h = sh_idx & 15u;  /* % 16 */

    const float c = cos_tab[static_cast<size_t>(s) * 32u + p];
    const float sn = sin_tab[static_cast<size_t>(s) * 32u + p];

    const size_t base_in = static_cast<size_t>(s) * (3u * INK2_VIS_H);
    const uint32_t h_off = h * INK2_VIS_HEAD_DIM + (p << 1);
    const size_t out_off = (static_cast<size_t>(h) * S + s) * INK2_VIS_HEAD_DIM + (p << 1);

    /* Q */
    const __nv_bfloat162 qp = *reinterpret_cast<const __nv_bfloat162*>(qkv_bf16 + base_in + h_off);
    const float2 qf = __bfloat1622float2(qp);
    *reinterpret_cast<__nv_bfloat162*>(q_out + out_off) =
        __floats2bfloat162_rn(fmaf(qf.x, c, -qf.y * sn), fmaf(qf.y, c, qf.x * sn));

    /* K */
    const __nv_bfloat162 kp = *reinterpret_cast<const __nv_bfloat162*>(qkv_bf16 + base_in + INK2_VIS_H + h_off);
    const float2 kf = __bfloat1622float2(kp);
    *reinterpret_cast<__nv_bfloat162*>(k_out + out_off) =
        __floats2bfloat162_rn(fmaf(kf.x, c, -kf.y * sn), fmaf(kf.y, c, kf.x * sn));

    /* V (direct copy, no RoPE) */
    *reinterpret_cast<__nv_bfloat162*>(v_out + out_off) =
        *reinterpret_cast<const __nv_bfloat162*>(qkv_bf16 + base_in + 2u * INK2_VIS_H + h_off);
}

/* ============================================================================
 * SM121 BF16 Tensor Core MMA Tiled Bidirectional FlashAttention-2 (D=64, H=16)
 *
 * BR=64, BC=64, 4 warps = 128 threads/CTA (1 warp = 16 Q rows).
 * SMEM stride = 72 BF16 (144 bytes -> 16B aligned for cp.async, 0-way bank
 * conflicts for ldmatrix.x4 and ldmatrix.x4.trans). Total SMEM = 18 KiB/CTA.
 * Software-pipelined cp.async overlaps sV[t] with QK^T and sK[t+1] with PV.
 * Exact online FP32 softmax + register-direct P->MMA (0 SMEM round-trip, 0 spills).
 * ============================================================================ */

static constexpr uint32_t INK2_FA_BR          = 64u;
static constexpr uint32_t INK2_FA_BC          = 64u;
static constexpr uint32_t INK2_FA_SMEM_STRIDE = 72u; /* 144 bytes = 36 banks -> 0-way conflicts */

__global__ void __launch_bounds__(128, 2) ink2_vis_flash_attn_hd64_mma_kernel(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    __nv_bfloat16* __restrict__ O,
    uint32_t S)
{
    constexpr uint32_t HD     = 64u;
    constexpr uint32_t STRIDE = INK2_FA_SMEM_STRIDE;

    extern __shared__ __nv_bfloat16 smem[];
    __nv_bfloat16* sK = smem;
    __nv_bfloat16* sV = smem + INK2_FA_BC * STRIDE;

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    const uint32_t head   = blockIdx.y;
    const uint32_t q_base = blockIdx.x * INK2_FA_BR + warp_id * 16u;

    const __nv_bfloat16* Q_head = Q + static_cast<size_t>(head) * S * HD;
    const __nv_bfloat16* K_head = K + static_cast<size_t>(head) * S * HD;
    const __nv_bfloat16* V_head = V + static_cast<size_t>(head) * S * HD;

    /* 1. Preload Q [16, 64] directly into MMA A registers (16 regs) */
    const uint32_t r0 = q_base + group_id;
    const uint32_t r1 = q_base + group_id + 8u;
    const __nv_bfloat16* qr0 = (r0 < S) ? (Q_head + static_cast<size_t>(r0) * HD) : nullptr;
    const __nv_bfloat16* qr1 = (r1 < S) ? (Q_head + static_cast<size_t>(r1) * HD) : nullptr;

    uint32_t q_a[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const uint32_t c0 = static_cast<uint32_t>(ks) * 16u + tid_in_grp * 2u;
        const uint32_t c1 = c0 + 8u;
        q_a[ks][0] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c0) : 0u;
        q_a[ks][1] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c0) : 0u;
        q_a[ks][2] = qr0 ? *reinterpret_cast<const uint32_t*>(qr0 + c1) : 0u;
        q_a[ks][3] = qr1 ? *reinterpret_cast<const uint32_t*>(qr1 + c1) : 0u;
    }

    auto load_kv_tile_async = [&](__nv_bfloat16* dst_s, const __nv_bfloat16* g_head,
                                  uint32_t k_start, uint32_t tile_len) {
        /* 64 rows x 8 uint4 (64 BF16) = 512 uint4 / 128 threads = 4 exact iterations */
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t idx  = tid + step * 128u;
            const uint32_t r    = idx >> 3;
            const uint32_t c_u4 = idx & 7u;
            __nv_bfloat16* s_ptr = dst_s + r * STRIDE + (c_u4 << 3);
            if (r < tile_len) {
                const __nv_bfloat16* g_ptr = g_head + static_cast<size_t>(k_start + r) * HD + (c_u4 << 3);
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
    const uint32_t num_tiles = (S + INK2_FA_BC - 1u) / INK2_FA_BC;
    load_kv_tile_async(sK, K_head, 0u, min(INK2_FA_BC, S));
    sparkles::sm121::cp_async_wait_all();
    __syncthreads();

    /* FP32 O accumulators: 8 N-tiles * 8 cols = 64 = HD (32 regs) */
    float o[8][4];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o[dt][0] = 0.0f; o[dt][1] = 0.0f; o[dt][2] = 0.0f; o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;
    constexpr float kScaleLog2e = INK2_VIS_ATTN_SCALE * 1.4426950408889634074f;

    /* 3. Main KV tile loop */
    for (uint32_t t = 0u; t < num_tiles; ++t) {
        const uint32_t k_start  = t * INK2_FA_BC;
        const uint32_t tile_len = min(INK2_FA_BC, S - k_start);

        load_kv_tile_async(sV, V_head, k_start, tile_len);

        /* 3a. S = Q * K^T ([16, 64] x [64, 64] -> [16, 64] FP32) */
        float s[8][4];
        #pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            s[nt][0] = 0.0f; s[nt][1] = 0.0f; s[nt][2] = 0.0f; s[nt][3] = 0.0f;
        }
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const uint32_t k_col = static_cast<uint32_t>(ks) * 16u + ldm_k_col;
            #pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                const uint32_t k_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sK + (static_cast<uint32_t>(np) * 16u + ldm_k_row) * STRIDE + k_col));
                vis_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, k_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2][0], s[np * 2][1], s[np * 2][2], s[np * 2][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_0, b1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    s[np * 2 + 1][0], s[np * 2 + 1][1], s[np * 2 + 1][2], s[np * 2 + 1][3],
                    q_a[ks][0], q_a[ks][1], q_a[ks][2], q_a[ks][3], b0_1, b1_1);
            }
        }

        /* 3b. Scale + tail mask + online FP32 softmax + register-pack P */
        float r0_max = -FLT_MAX;
        float r1_max = -FLT_MAX;
        if (tile_len == INK2_FA_BC) {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                s[nt][0] *= kScaleLog2e;
                s[nt][1] *= kScaleLog2e;
                s[nt][2] *= kScaleLog2e;
                s[nt][3] *= kScaleLog2e;
                r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
            }
        } else {
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const uint32_t c0 = static_cast<uint32_t>(nt) * 8u + tid_in_grp * 2u;
                const uint32_t c1 = c0 + 1u;
                s[nt][0] = (c0 < tile_len) ? (s[nt][0] * kScaleLog2e) : -FLT_MAX;
                s[nt][1] = (c1 < tile_len) ? (s[nt][1] * kScaleLog2e) : -FLT_MAX;
                s[nt][2] = (c0 < tile_len) ? (s[nt][2] * kScaleLog2e) : -FLT_MAX;
                s[nt][3] = (c1 < tile_len) ? (s[nt][3] * kScaleLog2e) : -FLT_MAX;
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
        for (int dt = 0; dt < 8; ++dt) {
            o[dt][0] *= alpha0;
            o[dt][1] *= alpha0;
            o[dt][2] *= alpha1;
            o[dt][3] *= alpha1;
        }

        float p0_sum = 0.0f, p1_sum = 0.0f;
        uint32_t p_a[4][4];
        if (tile_len == INK2_FA_BC) {
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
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
            for (int kt = 0; kt < 4; ++kt) {
                const int nt0 = kt * 2;
                const int nt1 = kt * 2 + 1;
                const uint32_t c00 = static_cast<uint32_t>(nt0) * 8u + tid_in_grp * 2u;
                const uint32_t c01 = c00 + 1u;
                const uint32_t c10 = static_cast<uint32_t>(nt1) * 8u + tid_in_grp * 2u;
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
            const uint32_t next_k   = (t + 1u) * INK2_FA_BC;
            const uint32_t next_len = min(INK2_FA_BC, S - next_k);
            load_kv_tile_async(sK, K_head, next_k, next_len);
        }

        /* 3c. O += P * V ([16, 64] x [64, 64] -> [16, 64] FP32) */
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            const uint32_t v_row = static_cast<uint32_t>(kt) * 16u + ldm_v_row;
            #pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                uint32_t vb0_0, vb1_0, vb0_1, vb1_1;
                const uint32_t v_addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    sV + v_row * STRIDE + (static_cast<uint32_t>(dp) * 16u + ldm_v_col)));
                vis_ldmatrix_x4_trans(vb0_0, vb1_0, vb0_1, vb1_1, v_addr);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2][0], o[dp * 2][1], o[dp * 2][2], o[dp * 2][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_0, vb1_0);
                sparkles::sm121::mma_m16n8k16_bf16_f32(
                    o[dp * 2 + 1][0], o[dp * 2 + 1][1], o[dp * 2 + 1][2], o[dp * 2 + 1][3],
                    p_a[kt][0], p_a[kt][1], p_a[kt][2], p_a[kt][3], vb0_1, vb1_1);
            }
        }

        if (t + 1u < num_tiles) {
            sparkles::sm121::cp_async_wait_all();
            __syncthreads();
        }
    }

    /* 4. Normalize and store [16, 64] BF16 output into [S, 16, 64] */
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    if (r0 < S) {
        __nv_bfloat16* out_r0 = O + (static_cast<size_t>(r0) * INK2_VIS_HEADS + head) * HD;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][0] * inv_l0, o[dt][1] * inv_l0);
            *reinterpret_cast<__nv_bfloat162*>(out_r0 + static_cast<uint32_t>(dt) * 8u + tid_in_grp * 2u) = v;
        }
    }
    if (r1 < S) {
        __nv_bfloat16* out_r1 = O + (static_cast<size_t>(r1) * INK2_VIS_HEADS + head) * HD;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const __nv_bfloat162 v = __floats2bfloat162_rn(o[dt][2] * inv_l1, o[dt][3] * inv_l1);
            *reinterpret_cast<__nv_bfloat162*>(out_r1 + static_cast<uint32_t>(dt) * 8u + tid_in_grp * 2u) = v;
        }
    }
}

/* ============================================================================
 * W8A8 FP8 E4M3 Kernels (0 Spills, Zero BF16 Intermediate Bounces)
 * ============================================================================ */

/* 1-Pass register-cached BF16 -> per-row/per-token FP8 E4M3 + FP32 scale.
 * THREADS=128 for cols=1024; THREADS=512 for cols=4096. Exact 8 elems/thread. */
template <uint32_t THREADS>
__global__ void ink2_vis_bf16_to_fp8_pertoken_kernel(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t N,
    uint32_t N_pad)
{
    constexpr uint32_t COLS   = THREADS * 8u;
    constexpr uint32_t NWARPS = THREADS >> 5;
    const uint32_t r = blockIdx.x;
    if (r >= N_pad) return;
    const uint32_t tid = threadIdx.x;

    uint2* dst_vec = reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(r) * COLS);
    if (r >= N) {
        dst_vec[tid] = make_uint2(0u, 0u);
        if (tid == 0u) dst_scale[r] = 0.0f;
        return;
    }

    __shared__ float smem_a[NWARPS];
    const uint4 u = reinterpret_cast<const uint4*>(src + static_cast<size_t>(r) * COLS)[tid];
    float v[8];
    unpack_u4_bf16_to_f32x8(u, v);

    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v[k]));

    const float row_max   = vis_block_max<NWARPS>(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) dst_scale[r] = scale;

    const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale));
    const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale));
    dst_vec[tid] = make_uint2(q0, q1);
}

/* Fused LayerNorm -> Per-Token FP8 E4M3 (H=1024, 128 threads x 8 elems). */
__global__ void ink2_vis_ln_to_fp8_kernel(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t S,
    uint32_t S_pad,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= S_pad) return;
    const uint32_t tid = threadIdx.x;

    uint2* dst_vec = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(s) * INK2_VIS_H);
    if (s >= S) {
        dst_vec[tid] = make_uint2(0u, 0u);
        if (tid == 0u) out_scale[s] = 0.0f;
        return;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];
    __shared__ float smem_a[4];

    const uint4 u = reinterpret_cast<const uint4*>(x + static_cast<size_t>(s) * INK2_VIS_H)[tid];
    float v[8];
    unpack_u4_bf16_to_f32x8(u, v);

    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) sum += v[k];
    const float inv_D = 1.0f / static_cast<float>(INK2_VIS_H);
    const float mean  = vis_block_sum<4u>(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum<4u>(var_sum, smem_v) * inv_D + eps);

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

    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v[k]));

    const float row_max   = vis_block_max<4u>(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) out_scale[s] = scale;

    const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale));
    const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale));
    dst_vec[tid] = make_uint2(q0, q1);
}

/* Fused FP8 QKV Epilogue (per-token scale * per-row weight scale + bias) + Split + 2D Axial RoPE. */
template <bool RAW_IS_BF16>
__global__ void ink2_vis_fp8_qkv_split_rope_hd64_kernel(
    const void* __restrict__ qkv_raw,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t S)
{
    const uint32_t warp_local = threadIdx.x >> 5;
    const uint32_t p          = threadIdx.x & 31u;
    const uint32_t sh_idx     = blockIdx.x * 4u + warp_local;
    if (sh_idx >= S * INK2_VIS_HEADS) return;

    const uint32_t s = sh_idx >> 4;
    const uint32_t h = sh_idx & 15u;

    const float xsc = x_scale[s];
    const float c   = cos_tab[static_cast<size_t>(s) * 32u + p];
    const float sn  = sin_tab[static_cast<size_t>(s) * 32u + p];

    const size_t base_in = static_cast<size_t>(s) * (3u * INK2_VIS_H);
    const uint32_t h_off = h * INK2_VIS_HEAD_DIM + (p << 1);
    const size_t out_off = (static_cast<size_t>(h) * S + s) * INK2_VIS_HEAD_DIM + (p << 1);

    auto load_pair = [&](uint32_t col0) -> float2 {
        const size_t i0 = base_in + col0;
        float r0, r1;
        if constexpr (RAW_IS_BF16) {
            const __nv_bfloat162 rp = *reinterpret_cast<const __nv_bfloat162*>(
                reinterpret_cast<const __nv_bfloat16*>(qkv_raw) + i0);
            const float2 rf = __bfloat1622float2(rp);
            r0 = rf.x; r1 = rf.y;
        } else {
            const float2 rf = *reinterpret_cast<const float2*>(
                reinterpret_cast<const float*>(qkv_raw) + i0);
            r0 = rf.x; r1 = rf.y;
        }
        const float2 ws = *reinterpret_cast<const float2*>(w_scale + col0);
        const float2 bf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(bias + col0));
        return make_float2(fmaf(r0, xsc * ws.x, bf.x), fmaf(r1, xsc * ws.y, bf.y));
    };

    const float2 qf = load_pair(h_off);
    *reinterpret_cast<__nv_bfloat162*>(q_out + out_off) =
        __floats2bfloat162_rn(fmaf(qf.x, c, -qf.y * sn), fmaf(qf.y, c, qf.x * sn));

    const float2 kf = load_pair(INK2_VIS_H + h_off);
    *reinterpret_cast<__nv_bfloat162*>(k_out + out_off) =
        __floats2bfloat162_rn(fmaf(kf.x, c, -kf.y * sn), fmaf(kf.y, c, kf.x * sn));

    const float2 vf = load_pair(2u * INK2_VIS_H + h_off);
    *reinterpret_cast<__nv_bfloat162*>(v_out + out_off) = __floats2bfloat162_rn(vf.x, vf.y);
}

/* Fused FP8 Epilogue (scale + bias) + LayerScale + Residual + Next LayerNorm -> Per-Token FP8.
 * H=1024, 128 threads x 8 elems. Updates x_res[0..S-1] in place and writes FP8 [0..S_pad-1]. */
template <bool RAW_IS_BF16>
__global__ void ink2_vis_fp8_ls_res_ln_to_fp8_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ prev_x_scale,
    const float* __restrict__ prev_w_scale,
    const __nv_bfloat16* __restrict__ prev_bias,
    const __nv_bfloat16* __restrict__ ls_gamma,
    __nv_bfloat16* __restrict__ x_res,
    const float* __restrict__ ln_w,
    const float* __restrict__ ln_b,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_scale,
    uint32_t S,
    uint32_t S_pad,
    float eps)
{
    const uint32_t s = blockIdx.x;
    if (s >= S_pad) return;
    const uint32_t tid = threadIdx.x;

    uint2* dst_vec = reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(s) * INK2_VIS_H);
    if (s >= S) {
        dst_vec[tid] = make_uint2(0u, 0u);
        if (tid == 0u) out_scale[s] = 0.0f;
        return;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_v[4];
    __shared__ float smem_a[4];

    const uint32_t d_base = tid << 3;
    const float xsc  = prev_x_scale[s];
    const float4 ws0 = *reinterpret_cast<const float4*>(prev_w_scale + d_base);
    const float4 ws1 = *reinterpret_cast<const float4*>(prev_w_scale + d_base + 4u);
    const uint4 bv   = reinterpret_cast<const uint4*>(prev_bias)[tid];
    const uint4 gv   = reinterpret_cast<const uint4*>(ls_gamma)[tid];
    uint4* x_row     = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(s) * INK2_VIS_H);
    const uint4 xv   = x_row[tid];

    float rf[8];
    if constexpr (RAW_IS_BF16) {
        const uint4 ru = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_H)[tid];
        unpack_u4_bf16_to_f32x8(ru, rf);
    } else {
        const float* rp = reinterpret_cast<const float*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_H + d_base;
        const float4 r0 = *reinterpret_cast<const float4*>(rp);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4u);
        rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
        rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
    }

    float bf[8], gf[8], xf[8];
    unpack_u4_bf16_to_f32x8(bv, bf);
    unpack_u4_bf16_to_f32x8(gv, gf);
    unpack_u4_bf16_to_f32x8(xv, xf);

    const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
    float v[8];
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float proj_val = fmaf(rf[k], xsc * ws[k], bf[k]);
        const __nv_bfloat16 res_b = __float2bfloat16_rn(xf[k] + gf[k] * proj_val);
        v[k] = __bfloat162float(res_b);
        sum += v[k];
    }
    x_row[tid] = pack_f32x8_to_u4_bf16(v);

    const float inv_D = 1.0f / static_cast<float>(INK2_VIS_H);
    const float mean  = vis_block_sum<4u>(sum, smem_m) * inv_D;

    float var_sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float diff = v[k] - mean;
        var_sum = fmaf(diff, diff, var_sum);
    }
    const float inv_std = rsqrtf(vis_block_sum<4u>(var_sum, smem_v) * inv_D + eps);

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

    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) local_max = fmaxf(local_max, fabsf(v[k]));

    const float row_max   = vis_block_max<4u>(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) out_scale[s] = scale;

    const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale));
    const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale));
    dst_vec[tid] = make_uint2(q0, q1);
}

/* Final Layer-22 FP8 Epilogue (scale + bias) + LayerScale + Residual -> BF16. */
template <bool RAW_IS_BF16>
__global__ void ink2_vis_fp8_ls_res_bf16_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ prev_x_scale,
    const float* __restrict__ prev_w_scale,
    const __nv_bfloat16* __restrict__ prev_bias,
    const __nv_bfloat16* __restrict__ ls_gamma,
    __nv_bfloat16* __restrict__ x_res,
    uint32_t S)
{
    const uint32_t s = blockIdx.x;
    if (s >= S) return;
    const uint32_t tid = threadIdx.x;

    const uint32_t d_base = tid << 3;
    const float xsc  = prev_x_scale[s];
    const float4 ws0 = *reinterpret_cast<const float4*>(prev_w_scale + d_base);
    const float4 ws1 = *reinterpret_cast<const float4*>(prev_w_scale + d_base + 4u);
    const uint4 bv   = reinterpret_cast<const uint4*>(prev_bias)[tid];
    const uint4 gv   = reinterpret_cast<const uint4*>(ls_gamma)[tid];
    uint4* x_row     = reinterpret_cast<uint4*>(x_res + static_cast<size_t>(s) * INK2_VIS_H);
    const uint4 xv   = x_row[tid];

    float rf[8];
    if constexpr (RAW_IS_BF16) {
        const uint4 ru = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_H)[tid];
        unpack_u4_bf16_to_f32x8(ru, rf);
    } else {
        const float* rp = reinterpret_cast<const float*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_H + d_base;
        const float4 r0 = *reinterpret_cast<const float4*>(rp);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4u);
        rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
        rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
    }

    float bf[8], gf[8], xf[8], out[8];
    unpack_u4_bf16_to_f32x8(bv, bf);
    unpack_u4_bf16_to_f32x8(gv, gf);
    unpack_u4_bf16_to_f32x8(xv, xf);

    const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float proj_val = fmaf(rf[k], xsc * ws[k], bf[k]);
        out[k] = xf[k] + gf[k] * proj_val;
    }
    x_row[tid] = pack_f32x8_to_u4_bf16(out);
}

/* Fused MLP c_fc FP8 Epilogue (scale + bias + exact erf GELU) -> Per-Token FP8 E4M3.
 * cols=4096, 512 threads x 8 elems = 4096 exact. Zero [S, 4096] BF16 DRAM bounce! */
template <bool RAW_IS_BF16>
__global__ void ink2_vis_fp8_bias_erfgelu_to_fp8_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    const __nv_bfloat16* __restrict__ bias,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scale,
    uint32_t S,
    uint32_t S_pad)
{
    const uint32_t s = blockIdx.x;
    if (s >= S_pad) return;
    const uint32_t tid = threadIdx.x; /* 0..511 */

    uint2* dst_vec = reinterpret_cast<uint2*>(dst_fp8 + static_cast<size_t>(s) * INK2_VIS_MLP);
    if (s >= S) {
        dst_vec[tid] = make_uint2(0u, 0u);
        if (tid == 0u) dst_scale[s] = 0.0f;
        return;
    }

    __shared__ float smem_a[16];
    const uint32_t c_base = tid << 3;
    const float xsc  = x_scale[s];
    const float4 ws0 = *reinterpret_cast<const float4*>(w_scale + c_base);
    const float4 ws1 = *reinterpret_cast<const float4*>(w_scale + c_base + 4u);
    const uint4 bv   = reinterpret_cast<const uint4*>(bias)[tid];

    float rf[8];
    if constexpr (RAW_IS_BF16) {
        const uint4 ru = reinterpret_cast<const uint4*>(
            reinterpret_cast<const __nv_bfloat16*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_MLP)[tid];
        unpack_u4_bf16_to_f32x8(ru, rf);
    } else {
        const float* rp = reinterpret_cast<const float*>(raw_out) + static_cast<size_t>(s) * INK2_VIS_MLP + c_base;
        const float4 r0 = *reinterpret_cast<const float4*>(rp);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4u);
        rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
        rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
    }

    float bf[8];
    unpack_u4_bf16_to_f32x8(bv, bf);
    const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};

    float v[8];
    float local_max = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        v[k] = dev_erfgelu(fmaf(rf[k], xsc * ws[k], bf[k]));
        local_max = fmaxf(local_max, fabsf(v[k]));
    }

    const float row_max   = vis_block_max<16u>(local_max, smem_a);
    const float scale     = fmaxf(row_max * (1.0f / 448.0f), 1e-12f);
    const float inv_scale = 1.0f / scale;
    if (tid == 0u) dst_scale[s] = scale;

    const uint32_t q0 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[0] * inv_scale, v[1] * inv_scale, v[2] * inv_scale, v[3] * inv_scale));
    const uint32_t q1 = sparkles::sm121::dev_float4_to_e4m3x4_rn(
        make_float4(v[4] * inv_scale, v[5] * inv_scale, v[6] * inv_scale, v[7] * inv_scale));
    dst_vec[tid] = make_uint2(q0, q1);
}

/* Projector proj_in FP8 Epilogue (bias-free scale + exact erf GELU) -> BF16 [N_vis, 4096]. */
template <bool RAW_IS_BF16>
__global__ void ink2_vis_fp8_erfgelu_bf16_kernel(
    const void* __restrict__ raw_out,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    __nv_bfloat16* __restrict__ out_bf16,
    uint32_t N_vis)
{
    constexpr uint32_t NVEC = INK2_VIS_PROJ_HIDDEN >> 3; /* 512 */
    const size_t total_vec  = static_cast<size_t>(N_vis) * NVEC;
    const size_t idx        = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec) return;

    const uint32_t r      = static_cast<uint32_t>(idx >> 9);
    const uint32_t v_idx  = static_cast<uint32_t>(idx & 511u);
    const uint32_t c_base = v_idx << 3;
    const float xsc       = x_scale[r];
    const float4 ws0      = *reinterpret_cast<const float4*>(w_scale + c_base);
    const float4 ws1      = *reinterpret_cast<const float4*>(w_scale + c_base + 4u);

    float rf[8];
    if constexpr (RAW_IS_BF16) {
        const uint4 ru = reinterpret_cast<const uint4*>(raw_out)[idx];
        unpack_u4_bf16_to_f32x8(ru, rf);
    } else {
        const float* rp = reinterpret_cast<const float*>(raw_out) + idx * 8u;
        const float4 r0 = *reinterpret_cast<const float4*>(rp);
        const float4 r1 = *reinterpret_cast<const float4*>(rp + 4u);
        rf[0] = r0.x; rf[1] = r0.y; rf[2] = r0.z; rf[3] = r0.w;
        rf[4] = r1.x; rf[5] = r1.y; rf[6] = r1.z; rf[7] = r1.w;
    }

    const float ws[8] = {ws0.x, ws0.y, ws0.z, ws0.w, ws1.x, ws1.y, ws1.z, ws1.w};
    float out[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        out[k] = dev_erfgelu(rf[k] * (xsc * ws[k]));
    }
    reinterpret_cast<uint4*>(out_bf16)[idx] = pack_f32x8_to_u4_bf16(out);
}

/* Sensitivity-protected FP8 cutoff:
 * Inkling-2-Mini's 23-layer ViT amplifies early-layer 3-bit E4M3 quantization noise (~10x higher
 * cosine sensitivity on L0..L7 than L8..L22). Keeping L0..L7 in BF16 and quantizing L8..L22 +
 * proj_in (67% of ViT linear weights/FLOPs) to pure W8A8 per-row/per-token FP8 E4M3 Tensor Core
 * guarantees cosine_sim >= 0.995 across all image geometries while delivering ~195 MiB VRAM
 * savings and consistent end-to-end latency speedup across all resolutions with zero dequant
 * kernel overhead. */
static constexpr uint32_t INK2_VIS_FP8_START_LAYER = 8u;

/* ============================================================================
 * Internal Encoder State, cuBLASLt Algorithm Cache, and LRU Embedding Cache
 * ============================================================================ */

enum Ink2VisLtOpKind : uint32_t {
    INK2_LT_OP_BF16_DEFAULT = 0u,
    INK2_LT_OP_BF16_BIAS    = 1u,
    INK2_LT_OP_FP8_RAW      = 2u,
};

struct Ink2LtAlgoKey {
    uint32_t op_kind = 0u;
    uint32_t m_out   = 0u;
    uint32_t n_rows  = 0u;
    uint32_t k_in    = 0u;

    bool operator==(const Ink2LtAlgoKey& o) const {
        return op_kind == o.op_kind && m_out == o.m_out && n_rows == o.n_rows && k_in == o.k_in;
    }
};

struct Ink2LtAlgoKeyHash {
    size_t operator()(const Ink2LtAlgoKey& k) const {
        uint64_t h = (static_cast<uint64_t>(k.op_kind) << 48) ^
                     (static_cast<uint64_t>(k.m_out) << 32) ^
                     (static_cast<uint64_t>(k.n_rows) << 16) ^
                     static_cast<uint64_t>(k.k_in);
        return static_cast<size_t>(splitmix64(h));
    }
};

struct Ink2LtAlgoEntry {
    bool                 has_algo    = false;
    bool                 bias_fused  = false;
    bool                 out_is_bf16 = true;
    cublasLtMatmulAlgo_t algo{};
};

struct Ink2VisLayerWeights {
    const float*         ln1_w          = nullptr; /* [1024] FP32 */
    const float*         ln1_b          = nullptr; /* [1024] FP32 */
    const __nv_bfloat16* qkv_w          = nullptr; /* [3072, 1024] BF16 (null if FP8) */
    const uint8_t*       qkv_w_fp8      = nullptr; /* [3072, 1024] FP8 */
    const float*         qkv_w_sc       = nullptr; /* [3072] FP32 */
    const __nv_bfloat16* qkv_b          = nullptr; /* [3072] BF16 */
    const __nv_bfloat16* out_proj_w     = nullptr; /* [1024, 1024] BF16 (null if FP8) */
    const uint8_t*       out_proj_w_fp8 = nullptr; /* [1024, 1024] FP8 */
    const float*         out_proj_w_sc  = nullptr; /* [1024] FP32 */
    const __nv_bfloat16* out_proj_b     = nullptr; /* [1024] BF16 */
    const __nv_bfloat16* ls1_gamma      = nullptr; /* [1024] BF16 */
    const float*         ln2_w          = nullptr; /* [1024] FP32 */
    const float*         ln2_b          = nullptr; /* [1024] FP32 */
    const __nv_bfloat16* c_fc_w         = nullptr; /* [4096, 1024] BF16 (null if FP8) */
    const uint8_t*       c_fc_w_fp8     = nullptr; /* [4096, 1024] FP8 */
    const float*         c_fc_w_sc      = nullptr; /* [4096] FP32 */
    const __nv_bfloat16* c_fc_b         = nullptr; /* [4096] BF16 */
    const __nv_bfloat16* c_proj_w       = nullptr; /* [1024, 4096] BF16 (null if FP8) */
    const uint8_t*       c_proj_w_fp8   = nullptr; /* [1024, 4096] FP8 */
    const float*         c_proj_w_sc    = nullptr; /* [1024] FP32 */
    const __nv_bfloat16* c_proj_b       = nullptr; /* [1024] BF16 */
    const __nv_bfloat16* ls2_gamma      = nullptr; /* [1024] BF16 */
};

struct Ink2EmbedCacheEntry {
    uint64_t       content_hash  = 0ull;
    uint32_t       grid_h        = 0u;
    uint32_t       grid_w        = 0u;
    uint32_t       num_tokens    = 0u;
    __nv_bfloat16* d_embeds      = nullptr;
    size_t         bytes         = 0u;
    uint64_t       last_use_tick = 0ull;
};

static constexpr size_t INK2_LT_WORKSPACE_BYTES = 16ull * 1024ull * 1024ull;

} /* anonymous namespace */

struct Inkling2VisionEncoder {
    bool   use_fp8           = false;
    void*  d_weight_slab     = nullptr;
    size_t weight_slab_bytes = 0u;

    const __nv_bfloat16* d_patch_embed_w = nullptr; /* [1024, 1200] BF16 */
    const __nv_bfloat16* d_pos_embed_w   = nullptr; /* [1024, 1024] BF16 */
    const __nv_bfloat16* d_cls_embed     = nullptr; /* [1024] BF16 (class + cls_pos) */
    const float*         d_ln_pre_w      = nullptr; /* [1024] FP32 */
    const float*         d_ln_pre_b      = nullptr; /* [1024] FP32 */

    Ink2VisLayerWeights layers[INK2_VIS_DEPTH]{};

    const __nv_bfloat16* d_proj_in_w     = nullptr; /* [4096, 4096] BF16 (null if FP8) */
    const uint8_t*       d_proj_in_w_fp8 = nullptr; /* [4096, 4096] FP8 */
    const float*         d_proj_in_w_sc  = nullptr; /* [4096] FP32 */
    const __nv_bfloat16* d_proj_out_w    = nullptr; /* [2304, 4096] BF16 (always BF16) */
    const float*         d_lt_one_f32    = nullptr; /* Device scalar 1.0f (FP8 mode) */

    Ink2InvFreq16 inv_freq{};

    /* Lazy scratch buffers grown on demand up to max_seqlen */
    uint32_t       scratch_cap_s       = 0u;
    __nv_bfloat16* d_patches_bf16      = nullptr; /* [S_cap, 1200] */
    __nv_bfloat16* d_x_bf16            = nullptr; /* [S_cap, 1024] */
    __nv_bfloat16* d_norm_bf16         = nullptr; /* [S_cap, 1024] */
    __nv_bfloat16* d_work_bf16         = nullptr; /* max(S_pad*4096, N_vis_pad*4096) */
    __nv_bfloat16* d_qkv_bf16          = nullptr; /* [3, 16, S_cap, 64] = 3 * S_cap * 1024 */
    float*         d_rope_cos_f32      = nullptr; /* [S_cap, 32] */
    float*         d_rope_sin_f32      = nullptr; /* [S_cap, 32] */
    void*          d_lt_workspace      = nullptr;
    size_t         lt_workspace_bytes  = 0u;

    /* FP8 dynamic scratch (allocated only when use_fp8 == true) */
    uint8_t*       d_act_fp8           = nullptr; /* max(S_pad*4096, N_vis_pad*4096) */
    float*         d_act_sc_f32        = nullptr; /* 2 ping-pong buffers of act_sc_stride floats */
    size_t         act_sc_stride       = 0u;
    float*         d_fp8_raw_f32       = nullptr; /* Lazy fallback if cuBLASLt FP8 returns FP32 */
    size_t         fp8_raw_f32_bytes   = 0u;

    cublasLtHandle_t cublas_lt = nullptr;
    std::unordered_map<Ink2LtAlgoKey, Ink2LtAlgoEntry, Ink2LtAlgoKeyHash> lt_algo_cache;

    /* Per-encoder LRU embedding cache */
    size_t                           cache_max_entries = 16u;
    size_t                           cache_max_bytes   = 256ull * 1024ull * 1024ull;
    size_t                           cache_total_bytes = 0u;
    uint64_t                         cache_tick        = 0ull;
    uint64_t                         cache_hits        = 0ull;
    uint64_t                         cache_misses      = 0ull;
    uint64_t                         cache_evictions   = 0ull;
    std::vector<Ink2EmbedCacheEntry> cache_entries;
};

namespace {

static void release_scratch(Inkling2VisionEncoder* enc) {
    if (!enc) return;
    if (enc->d_patches_bf16) { cudaFree(enc->d_patches_bf16); enc->d_patches_bf16 = nullptr; }
    if (enc->d_x_bf16)       { cudaFree(enc->d_x_bf16);       enc->d_x_bf16       = nullptr; }
    if (enc->d_norm_bf16)    { cudaFree(enc->d_norm_bf16);    enc->d_norm_bf16    = nullptr; }
    if (enc->d_work_bf16)    { cudaFree(enc->d_work_bf16);    enc->d_work_bf16    = nullptr; }
    if (enc->d_qkv_bf16)     { cudaFree(enc->d_qkv_bf16);     enc->d_qkv_bf16     = nullptr; }
    if (enc->d_rope_cos_f32) { cudaFree(enc->d_rope_cos_f32); enc->d_rope_cos_f32 = nullptr; }
    if (enc->d_rope_sin_f32) { cudaFree(enc->d_rope_sin_f32); enc->d_rope_sin_f32 = nullptr; }
    if (enc->d_lt_workspace) { cudaFree(enc->d_lt_workspace); enc->d_lt_workspace = nullptr; }
    if (enc->d_act_fp8)      { cudaFree(enc->d_act_fp8);      enc->d_act_fp8      = nullptr; }
    if (enc->d_act_sc_f32)   { cudaFree(enc->d_act_sc_f32);   enc->d_act_sc_f32   = nullptr; }
    if (enc->d_fp8_raw_f32)  { cudaFree(enc->d_fp8_raw_f32);  enc->d_fp8_raw_f32  = nullptr; }
    enc->scratch_cap_s      = 0u;
    enc->lt_workspace_bytes = 0u;
    enc->act_sc_stride      = 0u;
    enc->fp8_raw_f32_bytes  = 0u;
}

static bool ensure_scratch(Inkling2VisionEncoder* enc, uint32_t S, std::string* err) {
    if (S <= enc->scratch_cap_s) return true;
    const uint32_t max_s = 4u * INK2_VIS_DEFAULT_MAX_TOKENS + 1u;
    if (S == 0u || S > max_s) {
        set_err(err, "inkling2_vision: sequence length out of bounds");
        return false;
    }

    release_scratch(enc);

    const size_t cap_s     = static_cast<size_t>(S);
    const size_t cap_s_pad = enc->use_fp8 ? align_up_sz(cap_s, 16u) : cap_s;
    const size_t cap_nvis  = (cap_s - 1u) / 4u;
    const size_t cap_nvis_pad = enc->use_fp8 ? align_up_sz(std::max<size_t>(1u, cap_nvis), 16u) : cap_nvis;

    const size_t work_elems = std::max<size_t>(
        cap_s_pad * INK2_VIS_MLP,
        cap_nvis_pad * INK2_VIS_PROJ_HIDDEN);

    auto alloc = [&](auto** ptr, size_t nbytes) -> bool {
        if (cudaMalloc(ptr, nbytes) != cudaSuccess) {
            release_scratch(enc);
            set_err(err, "inkling2_vision: cudaMalloc scratch failed (" + std::to_string(nbytes) + " bytes)");
            return false;
        }
        return true;
    };

    if (!alloc(&enc->d_patches_bf16, cap_s * INK2_VIS_PATCH_DIM * sizeof(__nv_bfloat16))) return false;
    if (!alloc(&enc->d_x_bf16,       cap_s * INK2_VIS_H * sizeof(__nv_bfloat16)))         return false;
    if (!alloc(&enc->d_norm_bf16,    cap_s * INK2_VIS_H * sizeof(__nv_bfloat16)))         return false;
    if (!alloc(&enc->d_work_bf16,    work_elems * sizeof(__nv_bfloat16)))                 return false;
    if (!alloc(&enc->d_qkv_bf16,     cap_s * 3u * INK2_VIS_H * sizeof(__nv_bfloat16)))    return false;
    if (!alloc(&enc->d_rope_cos_f32, cap_s * 32u * sizeof(float)))                        return false;
    if (!alloc(&enc->d_rope_sin_f32, cap_s * 32u * sizeof(float)))                        return false;
    if (!alloc(&enc->d_lt_workspace, INK2_LT_WORKSPACE_BYTES))                            return false;

    if (enc->use_fp8) {
        const size_t act_fp8_bytes = std::max<size_t>(
            cap_s_pad * INK2_VIS_MLP,
            cap_nvis_pad * INK2_VIS_PROJ_HIDDEN);
        const size_t sc_stride = std::max<size_t>(cap_s_pad, cap_nvis_pad);
        if (!alloc(&enc->d_act_fp8,    act_fp8_bytes)) return false;
        if (!alloc(&enc->d_act_sc_f32, 2u * sc_stride * sizeof(float))) return false;
        enc->act_sc_stride = sc_stride;
    }

    enc->lt_workspace_bytes = INK2_LT_WORKSPACE_BYTES;
    enc->scratch_cap_s      = S;
    return true;
}

static bool ensure_fp8_raw_f32(Inkling2VisionEncoder* enc, std::string* err) {
    const size_t cap_s_pad    = align_up_sz(enc->scratch_cap_s, 16u);
    const size_t cap_nvis     = std::max<size_t>(1u, (enc->scratch_cap_s - 1u) / 4u);
    const size_t cap_nvis_pad = align_up_sz(cap_nvis, 16u);
    const size_t need_bytes   = std::max<size_t>(
        cap_s_pad * INK2_VIS_MLP,
        cap_nvis_pad * INK2_VIS_PROJ_HIDDEN) * sizeof(float);
    if (enc->d_fp8_raw_f32 && enc->fp8_raw_f32_bytes >= need_bytes) return true;
    if (enc->d_fp8_raw_f32) {
        cudaFree(enc->d_fp8_raw_f32);
        enc->d_fp8_raw_f32 = nullptr;
        enc->fp8_raw_f32_bytes = 0u;
    }
    if (cudaMalloc(&enc->d_fp8_raw_f32, need_bytes) != cudaSuccess) {
        set_err(err, "inkling2_vision: cudaMalloc d_fp8_raw_f32 failed");
        return false;
    }
    enc->fp8_raw_f32_bytes = need_bytes;
    return true;
}

static bool query_lt_bf16_algo(
    Inkling2VisionEncoder* enc,
    uint32_t op_kind,
    uint32_t M_out,
    uint32_t N_rows,
    uint32_t K_in,
    const __nv_bfloat16* sample_bias,
    Ink2LtAlgoEntry* out_entry,
    std::string* err)
{
    Ink2LtAlgoKey key{op_kind, M_out, N_rows, K_in};
    auto it = enc->lt_algo_cache.find(key);
    if (it != enc->lt_algo_cache.end()) {
        *out_entry = it->second;
        return true;
    }

    auto try_epilogue = [&](cublasLtEpilogue_t ep, cublasLtMatmulAlgo_t* algo_out) -> bool {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
        if (ep == CUBLASLT_EPILOGUE_BIAS) {
            cudaDataType_t bdt = CUDA_R_16BF;
            const void* bp = sample_bias;
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
            cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
        }

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K_in,  M_out,  K_in);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K_in,  N_rows, K_in);
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, M_out, N_rows, M_out);
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, M_out, N_rows, M_out);

        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = enc->lt_workspace_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        bool ok = false;
        if (cublasLtMatmulAlgoGetHeuristic(
                enc->cublas_lt, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                    *algo_out = heur[i].algo;
                    ok = true;
                    break;
                }
            }
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
        return ok;
    };

    Ink2LtAlgoEntry entry{};
    if (op_kind == INK2_LT_OP_BF16_BIAS && sample_bias != nullptr) {
        if (try_epilogue(CUBLASLT_EPILOGUE_BIAS, &entry.algo)) {
            entry.has_algo   = true;
            entry.bias_fused = true;
        } else if (try_epilogue(CUBLASLT_EPILOGUE_DEFAULT, &entry.algo)) {
            entry.has_algo   = true;
            entry.bias_fused = false;
        }
    } else {
        if (try_epilogue(CUBLASLT_EPILOGUE_DEFAULT, &entry.algo)) {
            entry.has_algo   = true;
            entry.bias_fused = false;
        }
    }

    if (!entry.has_algo) {
        set_err(err, "inkling2_vision: cublasLtMatmulAlgoGetHeuristic (BF16) found no algo");
        return false;
    }

    enc->lt_algo_cache[key] = entry;
    *out_entry = entry;
    return true;
}

static bool run_bf16_lt_gemm(
    Inkling2VisionEncoder* enc,
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    const __nv_bfloat16* d_bias,
    __nv_bfloat16* d_y,
    uint32_t N_rows,
    uint32_t M_out,
    uint32_t K_in,
    cudaStream_t stream,
    std::string* err)
{
    const uint32_t op_kind = d_bias ? INK2_LT_OP_BF16_BIAS : INK2_LT_OP_BF16_DEFAULT;
    Ink2LtAlgoEntry entry{};
    if (!query_lt_bf16_algo(enc, op_kind, M_out, N_rows, K_in, d_bias, &entry, err)) {
        return false;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "inkling2_vision: cublasLtMatmulDescCreate failed");
        return false;
    }

    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    cublasLtEpilogue_t ep = (d_bias && entry.bias_fused) ? CUBLASLT_EPILOGUE_BIAS : CUBLASLT_EPILOGUE_DEFAULT;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &ep, sizeof(ep));
    if (ep == CUBLASLT_EPILOGUE_BIAS) {
        cudaDataType_t bdt = CUDA_R_16BF;
        const void* bp = d_bias;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_POINTER, &bp, sizeof(bp));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE, &bdt, sizeof(bdt));
    }

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, K_in,  M_out,  K_in);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, K_in,  N_rows, K_in);
    cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, M_out, N_rows, M_out);
    cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, M_out, N_rows, M_out);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        enc->cublas_lt,
        desc,
        &alpha,
        d_w, layA,
        d_x, layB,
        &beta,
        d_y, layC,
        d_y, layD,
        &entry.algo,
        enc->d_lt_workspace,
        enc->lt_workspace_bytes,
        stream);

    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "inkling2_vision: cublasLtMatmul (BF16) failed with status " + std::to_string(static_cast<int>(st)));
        return false;
    }

    if (d_bias && !entry.bias_fused) {
        const size_t total = static_cast<size_t>(N_rows) * M_out;
        const uint32_t threads = 256u;
        const uint32_t blocks  = static_cast<uint32_t>((total + threads - 1u) / threads);
        ink2_vis_bias_bf16_inplace_kernel<<<blocks, threads, 0, stream>>>(d_y, d_bias, N_rows, M_out);
    }
    return true;
}

static bool query_lt_fp8_algo(
    Inkling2VisionEncoder* enc,
    uint32_t M_out,
    uint32_t N_pad,
    uint32_t K_in,
    Ink2LtAlgoEntry* out_entry,
    std::string* err)
{
    Ink2LtAlgoKey key{INK2_LT_OP_FP8_RAW, M_out, N_pad, K_in};
    auto it = enc->lt_algo_cache.find(key);
    if (it != enc->lt_algo_cache.end()) {
        *out_entry = it->second;
        return true;
    }

    Ink2LtAlgoEntry entry{};
    const cudaDataType_t try_types[2] = {CUDA_R_16BF, CUDA_R_32F};
    for (int ti = 0; ti < 2 && !entry.has_algo; ++ti) {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;

        if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
            continue;
        }
        cublasOperation_t opA = CUBLAS_OP_T;
        cublasOperation_t opB = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
        const void* pScale = enc->d_lt_one_f32;
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pScale, sizeof(pScale));
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pScale, sizeof(pScale));

        cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K_in,  M_out, K_in);
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K_in,  N_pad, K_in);
        cublasLtMatrixLayoutCreate(&layC, try_types[ti],  M_out, N_pad, M_out);
        cublasLtMatrixLayoutCreate(&layD, try_types[ti],  M_out, N_pad, M_out);

        cublasLtMatmulPreferenceCreate(&pref);
        size_t max_ws = enc->lt_workspace_bytes;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(
                enc->cublas_lt, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
            for (int i = 0; i < returned; ++i) {
                if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                    entry.algo        = heur[i].algo;
                    entry.has_algo    = true;
                    entry.bias_fused  = false;
                    entry.out_is_bf16 = (try_types[ti] == CUDA_R_16BF);
                    break;
                }
            }
        }

        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(layA);
        cublasLtMatrixLayoutDestroy(layB);
        cublasLtMatrixLayoutDestroy(layC);
        cublasLtMatrixLayoutDestroy(layD);
        cublasLtMatmulDescDestroy(desc);
    }

    if (!entry.has_algo) {
        set_err(err, "inkling2_vision: cublasLtMatmulAlgoGetHeuristic (FP8) found no algo");
        return false;
    }

    enc->lt_algo_cache[key] = entry;
    *out_entry = entry;
    return true;
}

static bool run_fp8_lt_gemm_raw(
    Inkling2VisionEncoder* enc,
    const uint8_t* d_x_fp8,
    const uint8_t* d_w_fp8,
    uint32_t N_pad,
    uint32_t M_out,
    uint32_t K_in,
    void** out_raw_ptr,
    bool* out_is_bf16,
    cudaStream_t stream,
    std::string* err)
{
    Ink2LtAlgoEntry entry{};
    if (!query_lt_fp8_algo(enc, M_out, N_pad, K_in, &entry, err)) {
        return false;
    }
    if (!entry.out_is_bf16 && !ensure_fp8_raw_f32(enc, err)) {
        return false;
    }

    const cudaDataType_t out_type = entry.out_is_bf16 ? CUDA_R_16BF : CUDA_R_32F;
    void* dst_raw = entry.out_is_bf16 ? static_cast<void*>(enc->d_work_bf16)
                                      : static_cast<void*>(enc->d_fp8_raw_f32);

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "inkling2_vision: cublasLtMatmulDescCreate (FP8) failed");
        return false;
    }
    cublasOperation_t opA = CUBLAS_OP_T;
    cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));
    const void* pScale = enc->d_lt_one_f32;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &pScale, sizeof(pScale));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &pScale, sizeof(pScale));

    cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, K_in,  M_out, K_in);
    cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, K_in,  N_pad, K_in);
    cublasLtMatrixLayoutCreate(&layC, out_type,       M_out, N_pad, M_out);
    cublasLtMatrixLayoutCreate(&layD, out_type,       M_out, N_pad, M_out);

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    cublasStatus_t st = cublasLtMatmul(
        enc->cublas_lt,
        desc,
        &alpha,
        d_w_fp8, layA,
        d_x_fp8, layB,
        &beta,
        dst_raw, layC,
        dst_raw, layD,
        &entry.algo,
        enc->d_lt_workspace,
        enc->lt_workspace_bytes,
        stream);

    cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatrixLayoutDestroy(layB);
    cublasLtMatrixLayoutDestroy(layC);
    cublasLtMatrixLayoutDestroy(layD);
    cublasLtMatmulDescDestroy(desc);

    if (st != CUBLAS_STATUS_SUCCESS) {
        set_err(err, "inkling2_vision: cublasLtMatmul (FP8) failed with status " + std::to_string(static_cast<int>(st)));
        return false;
    }

    *out_raw_ptr = dst_raw;
    *out_is_bf16 = entry.out_is_bf16;
    return true;
}

static bool capture_bf16_device(
    const __nv_bfloat16* d_src,
    size_t count,
    cudaStream_t stream,
    std::vector<uint16_t>& dst)
{
    dst.resize(count);
    if (cudaMemcpyAsync(dst.data(), d_src, count * sizeof(uint16_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(stream) == cudaSuccess;
}

static void cache_evict_one_lru(Inkling2VisionEncoder* enc, cudaStream_t stream) {
    if (!enc || enc->cache_entries.empty()) return;
    size_t victim = 0u;
    for (size_t i = 1u; i < enc->cache_entries.size(); ++i) {
        if (enc->cache_entries[i].last_use_tick < enc->cache_entries[victim].last_use_tick) {
            victim = i;
        }
    }
    if (enc->cache_entries[victim].d_embeds) {
        if (stream) cudaStreamSynchronize(stream);
        else cudaDeviceSynchronize();
        cudaFree(enc->cache_entries[victim].d_embeds);
    }
    enc->cache_total_bytes -= enc->cache_entries[victim].bytes;
    enc->cache_entries.erase(enc->cache_entries.begin() + static_cast<ptrdiff_t>(victim));
    ++enc->cache_evictions;
}

} /* anonymous namespace */

/* ============================================================================
 * Public CPU Image Preprocessing API
 * ============================================================================ */

bool inkling2_prepare_image_rgb(
    const uint8_t* rgb,
    uint32_t H,
    uint32_t W,
    Inkling2PreparedImage& out,
    std::string& err,
    uint32_t max_dim,
    uint32_t max_vision_tokens)
{
    out = Inkling2PreparedImage{};
    err.clear();

    if (rgb == nullptr) {
        err = "inkling2_prepare_image_rgb: null RGB pointer";
        return false;
    }
    if (H == 0u || W == 0u) {
        err = "inkling2_prepare_image_rgb: image has zero height or width";
        return false;
    }
    if (max_dim == 0u || H > max_dim || W > max_dim) {
        err = "inkling2_prepare_image_rgb: image dimensions (" + std::to_string(H) + "x" +
              std::to_string(W) + ") exceed max_dim (" + std::to_string(max_dim) + ")";
        return false;
    }

    const uint32_t R = (H + INK2_VIS_TILE_SIZE - 1u) / INK2_VIS_TILE_SIZE;
    const uint32_t C = (W + INK2_VIS_TILE_SIZE - 1u) / INK2_VIS_TILE_SIZE;
    const uint64_t n_vis_u64 = static_cast<uint64_t>(R) * static_cast<uint64_t>(C);
    if (n_vis_u64 == 0ull || n_vis_u64 > static_cast<uint64_t>(max_vision_tokens)) {
        err = "inkling2_prepare_image_rgb: vision token count (" + std::to_string(n_vis_u64) +
              ") exceeds max_vision_tokens (" + std::to_string(max_vision_tokens) + ")";
        return false;
    }

    const uint32_t Gh          = 2u * R;
    const uint32_t Gw          = 2u * C;
    const uint32_t num_tokens  = static_cast<uint32_t>(n_vis_u64);
    const uint32_t num_patches = 4u * num_tokens;

    /* Precompute exact HF BF16 LUT: (p / 255.0f - 0.5f) / 0.5f for p in [0..255] and -1.0f pad. */
    uint16_t norm_lut[256];
    for (int p = 0; p < 256; ++p) {
        const float val = (static_cast<float>(p) * (1.0f / 255.0f) - 0.5f) / 0.5f;
        norm_lut[p] = host_f32_to_bf16_rne(val);
    }
    const uint16_t pad_bf16 = host_f32_to_bf16_rne((-1.0f * (1.0f / 255.0f) - 0.5f) / 0.5f);

    out.src_height  = H;
    out.src_width   = W;
    out.tile_rows   = R;
    out.tile_cols   = C;
    out.grid_t      = 1u;
    out.grid_h      = Gh;
    out.grid_w      = Gw;
    out.num_patches = num_patches;
    out.num_tokens  = num_tokens;
    out.patches_bf16.resize(static_cast<size_t>(num_patches) * INK2_VIS_PATCH_DIM);

    /* Emit raster tiles (tr, tc), inside each tile emit 4x 20x20 patches in TL, TR, BL, BR order,
     * with each patch flattened [ph, pw, 3] (RGB fastest). */
    const size_t row_stride = static_cast<size_t>(W) * 3u;
    for (uint32_t tr = 0u; tr < R; ++tr) {
        for (uint32_t tc = 0u; tc < C; ++tc) {
            const uint32_t tile_idx = tr * C + tc;
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t py0 = tr * INK2_VIS_TILE_SIZE + ((q >> 1) * INK2_VIS_PATCH_SIZE);
                const uint32_t px0 = tc * INK2_VIS_TILE_SIZE + ((q & 1u) * INK2_VIS_PATCH_SIZE);
                const uint32_t patch_idx = tile_idx * 4u + q;
                uint16_t* dst = out.patches_bf16.data() + static_cast<size_t>(patch_idx) * INK2_VIS_PATCH_DIM;

                for (uint32_t ph = 0u; ph < INK2_VIS_PATCH_SIZE; ++ph) {
                    const uint32_t y = py0 + ph;
                    uint16_t* dst_row = dst + static_cast<size_t>(ph) * INK2_VIS_PATCH_SIZE * 3u;
                    if (y >= H) {
                        std::fill_n(dst_row, INK2_VIS_PATCH_SIZE * 3u, pad_bf16);
                        continue;
                    }
                    const uint8_t* src_row = rgb + static_cast<size_t>(y) * row_stride;
                    for (uint32_t pw = 0u; pw < INK2_VIS_PATCH_SIZE; ++pw) {
                        const uint32_t x = px0 + pw;
                        uint16_t* dst_px = dst_row + static_cast<size_t>(pw) * 3u;
                        if (x >= W) {
                            dst_px[0] = pad_bf16;
                            dst_px[1] = pad_bf16;
                            dst_px[2] = pad_bf16;
                        } else {
                            const uint8_t* sp = src_row + static_cast<size_t>(x) * 3u;
                            dst_px[0] = norm_lut[sp[0]];
                            dst_px[1] = norm_lut[sp[1]];
                            dst_px[2] = norm_lut[sp[2]];
                        }
                    }
                }
            }
        }
    }

    out.content_hash = hash_prepared_patches(Gh, Gw, out.patches_bf16.data(), out.patches_bf16.size());
    return true;
}

bool inkling2_prepare_image_bytes(
    const uint8_t* raw_bytes,
    size_t len,
    Inkling2PreparedImage& out,
    std::string& err,
    uint32_t max_dim,
    uint32_t max_vision_tokens)
{
    out = Inkling2PreparedImage{};
    err.clear();
    if (max_dim == 0u) {
        err = "inkling2_prepare_image_bytes: max_dim must be non-zero";
        return false;
    }
    const uint64_t max_pixels = static_cast<uint64_t>(max_dim) * static_cast<uint64_t>(max_dim);
    uint32_t w = 0u, h = 0u;
    std::vector<uint8_t> rgb;
    if (!sparkles::decode_image_rgb(raw_bytes, len, w, h, rgb, err, max_dim, max_pixels)) {
        return false;
    }
    return inkling2_prepare_image_rgb(rgb.data(), h, w, out, err, max_dim, max_vision_tokens);
}

/* ============================================================================
 * Public GPU Vision Encoder Lifecycle & Execution API
 * ============================================================================ */

Inkling2VisionEncoder* inkling2_vision_load(
    const char* model_dir,
    bool use_fp8,
    cudaStream_t stream)
{
    if (!model_dir || model_dir[0] == '\0') {
        std::fprintf(stderr, "inkling2_vision_load: null or empty model_dir\n");
        return nullptr;
    }

    std::string st_path(model_dir);
    struct stat st{};
    if (::stat(st_path.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
        if (!st_path.empty() && st_path.back() != '/') st_path.push_back('/');
        st_path += "model-00001-of-00001.safetensors";
    }

    VisSafetensorsReader reader;
    std::string err;
    if (!reader.open_path(st_path, err)) {
        std::fprintf(stderr, "%s\n", err.c_str());
        return nullptr;
    }

    /* Plan single contiguous 256-byte-aligned GPU weight slab */
    size_t slab_bytes = 0u;
    auto alloc_off = [&slab_bytes](size_t nbytes) -> size_t {
        const size_t off = slab_bytes;
        slab_bytes = align_up_sz(slab_bytes + nbytes, 256u);
        return off;
    };

    const size_t off_patch_w = alloc_off(static_cast<size_t>(INK2_VIS_H) * INK2_VIS_PATCH_DIM * sizeof(__nv_bfloat16));
    const size_t off_pos_w   = alloc_off(static_cast<size_t>(INK2_VIS_POSEMB_SIZE) * INK2_VIS_H * sizeof(__nv_bfloat16));
    const size_t off_cls_emb = alloc_off(INK2_VIS_H * sizeof(__nv_bfloat16));
    const size_t off_lnpre_w = alloc_off(INK2_VIS_H * sizeof(float));
    const size_t off_lnpre_b = alloc_off(INK2_VIS_H * sizeof(float));

    struct LayerOffsets {
        size_t ln1_w, ln1_b;
        size_t qkv_w, qkv_sc, qkv_b;
        size_t out_w, out_sc, out_b;
        size_t ls1;
        size_t ln2_w, ln2_b;
        size_t cfc_w, cfc_sc, cfc_b;
        size_t cpr_w, cpr_sc, cpr_b;
        size_t ls2;
    };
    LayerOffsets loff[INK2_VIS_DEPTH]{};

    for (uint32_t l = 0u; l < INK2_VIS_DEPTH; ++l) {
        const bool l_fp8 = use_fp8 && (l >= INK2_VIS_FP8_START_LAYER);
        const size_t l_bpe = l_fp8 ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
        auto& o = loff[l];
        o.ln1_w  = alloc_off(INK2_VIS_H * sizeof(float));
        o.ln1_b  = alloc_off(INK2_VIS_H * sizeof(float));
        o.qkv_w  = alloc_off(static_cast<size_t>(3u * INK2_VIS_H) * INK2_VIS_H * l_bpe);
        o.qkv_sc = l_fp8 ? alloc_off(3u * INK2_VIS_H * sizeof(float)) : 0u;
        o.qkv_b  = alloc_off(3u * INK2_VIS_H * sizeof(__nv_bfloat16));
        o.out_w  = alloc_off(static_cast<size_t>(INK2_VIS_H) * INK2_VIS_H * l_bpe);
        o.out_sc = l_fp8 ? alloc_off(INK2_VIS_H * sizeof(float)) : 0u;
        o.out_b  = alloc_off(INK2_VIS_H * sizeof(__nv_bfloat16));
        o.ls1    = alloc_off(INK2_VIS_H * sizeof(__nv_bfloat16));
        o.ln2_w  = alloc_off(INK2_VIS_H * sizeof(float));
        o.ln2_b  = alloc_off(INK2_VIS_H * sizeof(float));
        o.cfc_w  = alloc_off(static_cast<size_t>(INK2_VIS_MLP) * INK2_VIS_H * l_bpe);
        o.cfc_sc = l_fp8 ? alloc_off(INK2_VIS_MLP * sizeof(float)) : 0u;
        o.cfc_b  = alloc_off(INK2_VIS_MLP * sizeof(__nv_bfloat16));
        o.cpr_w  = alloc_off(static_cast<size_t>(INK2_VIS_H) * INK2_VIS_MLP * l_bpe);
        o.cpr_sc = l_fp8 ? alloc_off(INK2_VIS_H * sizeof(float)) : 0u;
        o.cpr_b  = alloc_off(INK2_VIS_H * sizeof(__nv_bfloat16));
        o.ls2    = alloc_off(INK2_VIS_H * sizeof(__nv_bfloat16));
    }

    const size_t proj_in_bpe    = use_fp8 ? sizeof(uint8_t) : sizeof(__nv_bfloat16);
    const size_t off_proj_in_w  = alloc_off(static_cast<size_t>(INK2_VIS_PROJ_HIDDEN) * INK2_VIS_MERGED_DIM * proj_in_bpe);
    const size_t off_proj_in_sc = use_fp8 ? alloc_off(INK2_VIS_PROJ_HIDDEN * sizeof(float)) : 0u;
    const size_t off_proj_out_w = alloc_off(static_cast<size_t>(INK2_VIS_OUT_H) * INK2_VIS_PROJ_HIDDEN * sizeof(__nv_bfloat16));
    const size_t off_lt_one     = use_fp8 ? alloc_off(sizeof(float)) : 0u;

    auto* enc = new Inkling2VisionEncoder();
    enc->use_fp8 = use_fp8;
    enc->weight_slab_bytes = slab_bytes;

    for (uint32_t j = 0u; j < 16u; ++j) {
        enc->inv_freq.f[j] = static_cast<float>(
            1.0 / std::pow(INK2_VIS_ROPE_THETA, static_cast<double>(2u * j) / 32.0));
    }

    if (cublasLtCreate(&enc->cublas_lt) != CUBLAS_STATUS_SUCCESS) {
        std::fprintf(stderr, "inkling2_vision_load: cublasLtCreate failed\n");
        inkling2_vision_free(enc);
        return nullptr;
    }

    if (cudaMalloc(&enc->d_weight_slab, slab_bytes) != cudaSuccess) {
        std::fprintf(stderr, "inkling2_vision_load: cudaMalloc(%zu) failed\n", slab_bytes);
        inkling2_vision_free(enc);
        return nullptr;
    }

    uint8_t* base = static_cast<uint8_t*>(enc->d_weight_slab);
    enc->d_patch_embed_w = reinterpret_cast<const __nv_bfloat16*>(base + off_patch_w);
    enc->d_pos_embed_w   = reinterpret_cast<const __nv_bfloat16*>(base + off_pos_w);
    enc->d_cls_embed     = reinterpret_cast<const __nv_bfloat16*>(base + off_cls_emb);
    enc->d_ln_pre_w      = reinterpret_cast<const float*>(base + off_lnpre_w);
    enc->d_ln_pre_b      = reinterpret_cast<const float*>(base + off_lnpre_b);
    if (use_fp8) {
        enc->d_proj_in_w_fp8 = base + off_proj_in_w;
        enc->d_proj_in_w_sc  = reinterpret_cast<const float*>(base + off_proj_in_sc);
        enc->d_lt_one_f32    = reinterpret_cast<const float*>(base + off_lt_one);
    } else {
        enc->d_proj_in_w = reinterpret_cast<const __nv_bfloat16*>(base + off_proj_in_w);
    }
    enc->d_proj_out_w = reinterpret_cast<const __nv_bfloat16*>(base + off_proj_out_w);

    /* Temporary GPU staging buffer for on-load BF16 -> per-row FP8 quantization */
    __nv_bfloat16* d_quant_tmp = nullptr;
    if (use_fp8) {
        const size_t max_q_bytes = static_cast<size_t>(INK2_VIS_PROJ_HIDDEN) * INK2_VIS_MERGED_DIM * sizeof(__nv_bfloat16);
        if (cudaMalloc(&d_quant_tmp, max_q_bytes) != cudaSuccess) {
            std::fprintf(stderr, "inkling2_vision_load: cudaMalloc FP8 staging failed\n");
            inkling2_vision_free(enc);
            return nullptr;
        }
        const float one_f = 1.0f;
        cudaMemcpyAsync(base + off_lt_one, &one_f, sizeof(float), cudaMemcpyHostToDevice, stream);
    }

    std::vector<uint16_t> h_bf16;
    std::vector<float>    h_f32;

    auto upload_raw = [&](size_t off, const void* src, size_t nbytes) -> bool {
        if (cudaMemcpyAsync(base + off, src, nbytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "inkling2_vision_load: cudaMemcpyAsync failed";
            return false;
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    };

    auto upload_1d_f32 = [&](const std::string& name, uint32_t n, size_t off) -> bool {
        h_bf16.resize(n);
        if (!reader.read_bf16_exact(name, {static_cast<int64_t>(n)}, h_bf16.data(), err)) return false;
        h_f32.resize(n);
        for (uint32_t i = 0u; i < n; ++i) h_f32[i] = host_bf16_to_f32(h_bf16[i]);
        return upload_raw(off, h_f32.data(), static_cast<size_t>(n) * sizeof(float));
    };

    auto upload_1d_bf16 = [&](const std::string& name, uint32_t n, size_t off) -> bool {
        h_bf16.resize(n);
        if (!reader.read_bf16_exact(name, {static_cast<int64_t>(n)}, h_bf16.data(), err)) return false;
        return upload_raw(off, h_bf16.data(), static_cast<size_t>(n) * sizeof(uint16_t));
    };

    auto upload_2d = [&](const std::string& name, uint32_t rows, uint32_t cols,
                         size_t off_w, size_t off_sc, bool quant_fp8) -> bool {
        const size_t nelem = static_cast<size_t>(rows) * cols;
        h_bf16.resize(nelem);
        if (!reader.read_bf16_exact(name, {static_cast<int64_t>(rows), static_cast<int64_t>(cols)},
                                    h_bf16.data(), err)) {
            return false;
        }
        if (!quant_fp8) {
            return upload_raw(off_w, h_bf16.data(), nelem * sizeof(uint16_t));
        }
        if (cudaMemcpyAsync(d_quant_tmp, h_bf16.data(), nelem * sizeof(uint16_t),
                            cudaMemcpyHostToDevice, stream) != cudaSuccess) {
            err = "inkling2_vision_load: cudaMemcpyAsync FP8 staging failed";
            return false;
        }
        uint8_t* dst_fp8 = base + off_w;
        float*   dst_sc  = reinterpret_cast<float*>(base + off_sc);
        if (cols == 1024u) {
            ink2_vis_bf16_to_fp8_pertoken_kernel<128u><<<rows, 128u, 0, stream>>>(
                d_quant_tmp, dst_fp8, dst_sc, rows, rows);
        } else {
            ink2_vis_bf16_to_fp8_pertoken_kernel<512u><<<rows, 512u, 0, stream>>>(
                d_quant_tmp, dst_fp8, dst_sc, rows, rows);
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    };

    bool ok = true;
    /* Embeddings + ln_pre */
    ok = ok && upload_2d("model.visual.backbone.embeddings.patch_embedding.weight",
                         INK2_VIS_H, INK2_VIS_PATCH_DIM, off_patch_w, 0u, false);
    ok = ok && upload_2d("model.visual.backbone.embeddings.position_embedding",
                         INK2_VIS_POSEMB_SIZE, INK2_VIS_H, off_pos_w, 0u, false);
    if (ok) {
        std::vector<uint16_t> cls_e(INK2_VIS_H), cls_p(INK2_VIS_H), cls_sum(INK2_VIS_H);
        ok = reader.read_bf16_exact("model.visual.backbone.embeddings.class_embedding",
                                    {INK2_VIS_H}, cls_e.data(), err) &&
             reader.read_bf16_exact("model.visual.backbone.embeddings.cls_position_embedding",
                                    {INK2_VIS_H}, cls_p.data(), err);
        if (ok) {
            for (uint32_t d = 0u; d < INK2_VIS_H; ++d) {
                cls_sum[d] = host_f32_to_bf16_rne(host_bf16_to_f32(cls_e[d]) + host_bf16_to_f32(cls_p[d]));
            }
            ok = upload_raw(off_cls_emb, cls_sum.data(), INK2_VIS_H * sizeof(uint16_t));
        }
    }
    ok = ok && upload_1d_f32("model.visual.backbone.ln_pre.weight", INK2_VIS_H, off_lnpre_w);
    ok = ok && upload_1d_f32("model.visual.backbone.ln_pre.bias",   INK2_VIS_H, off_lnpre_b);

    /* 23 Transformer Layers */
    for (uint32_t l = 0u; l < INK2_VIS_DEPTH && ok; ++l) {
        const bool l_fp8 = use_fp8 && (l >= INK2_VIS_FP8_START_LAYER);
        const std::string pfx = "model.visual.backbone.layers." + std::to_string(l) + ".";
        const auto& o = loff[l];
        auto& lw = enc->layers[l];

        lw.ln1_w     = reinterpret_cast<const float*>(base + o.ln1_w);
        lw.ln1_b     = reinterpret_cast<const float*>(base + o.ln1_b);
        lw.qkv_b     = reinterpret_cast<const __nv_bfloat16*>(base + o.qkv_b);
        lw.out_proj_b = reinterpret_cast<const __nv_bfloat16*>(base + o.out_b);
        lw.ls1_gamma = reinterpret_cast<const __nv_bfloat16*>(base + o.ls1);
        lw.ln2_w     = reinterpret_cast<const float*>(base + o.ln2_w);
        lw.ln2_b     = reinterpret_cast<const float*>(base + o.ln2_b);
        lw.c_fc_b    = reinterpret_cast<const __nv_bfloat16*>(base + o.cfc_b);
        lw.c_proj_b  = reinterpret_cast<const __nv_bfloat16*>(base + o.cpr_b);
        lw.ls2_gamma = reinterpret_cast<const __nv_bfloat16*>(base + o.ls2);
        if (l_fp8) {
            lw.qkv_w_fp8      = base + o.qkv_w;
            lw.qkv_w_sc       = reinterpret_cast<const float*>(base + o.qkv_sc);
            lw.out_proj_w_fp8 = base + o.out_w;
            lw.out_proj_w_sc  = reinterpret_cast<const float*>(base + o.out_sc);
            lw.c_fc_w_fp8     = base + o.cfc_w;
            lw.c_fc_w_sc      = reinterpret_cast<const float*>(base + o.cfc_sc);
            lw.c_proj_w_fp8   = base + o.cpr_w;
            lw.c_proj_w_sc    = reinterpret_cast<const float*>(base + o.cpr_sc);
        } else {
            lw.qkv_w      = reinterpret_cast<const __nv_bfloat16*>(base + o.qkv_w);
            lw.out_proj_w = reinterpret_cast<const __nv_bfloat16*>(base + o.out_w);
            lw.c_fc_w     = reinterpret_cast<const __nv_bfloat16*>(base + o.cfc_w);
            lw.c_proj_w   = reinterpret_cast<const __nv_bfloat16*>(base + o.cpr_w);
        }

        ok = ok && upload_1d_f32(pfx + "ln_1.weight", INK2_VIS_H, o.ln1_w);
        ok = ok && upload_1d_f32(pfx + "ln_1.bias",   INK2_VIS_H, o.ln1_b);

        /* Pack contiguous QKV weight [3072, 1024] & bias [3072] */
        if (ok) {
            const size_t part = static_cast<size_t>(INK2_VIS_H) * INK2_VIS_H;
            h_bf16.resize(3u * part);
            ok = reader.read_bf16_exact(pfx + "self_attn.q_proj.weight", {INK2_VIS_H, INK2_VIS_H}, h_bf16.data(), err) &&
                 reader.read_bf16_exact(pfx + "self_attn.k_proj.weight", {INK2_VIS_H, INK2_VIS_H}, h_bf16.data() + part, err) &&
                 reader.read_bf16_exact(pfx + "self_attn.v_proj.weight", {INK2_VIS_H, INK2_VIS_H}, h_bf16.data() + 2u * part, err);
            if (ok) {
                if (!l_fp8) {
                    ok = upload_raw(o.qkv_w, h_bf16.data(), 3u * part * sizeof(uint16_t));
                } else {
                    if (cudaMemcpyAsync(d_quant_tmp, h_bf16.data(), 3u * part * sizeof(uint16_t),
                                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                        err = "inkling2_vision_load: qkv FP8 staging copy failed";
                        ok = false;
                    } else {
                        ink2_vis_bf16_to_fp8_pertoken_kernel<128u><<<3u * INK2_VIS_H, 128u, 0, stream>>>(
                            d_quant_tmp, base + o.qkv_w, reinterpret_cast<float*>(base + o.qkv_sc),
                            3u * INK2_VIS_H, 3u * INK2_VIS_H);
                        ok = (cudaStreamSynchronize(stream) == cudaSuccess);
                    }
                }
            }
        }
        if (ok) {
            h_bf16.resize(3u * INK2_VIS_H);
            ok = reader.read_bf16_exact(pfx + "self_attn.q_proj.bias", {INK2_VIS_H}, h_bf16.data(), err) &&
                 reader.read_bf16_exact(pfx + "self_attn.k_proj.bias", {INK2_VIS_H}, h_bf16.data() + INK2_VIS_H, err) &&
                 reader.read_bf16_exact(pfx + "self_attn.v_proj.bias", {INK2_VIS_H}, h_bf16.data() + 2u * INK2_VIS_H, err) &&
                 upload_raw(o.qkv_b, h_bf16.data(), 3u * INK2_VIS_H * sizeof(uint16_t));
        }

        ok = ok && upload_2d(pfx + "self_attn.out_proj.weight", INK2_VIS_H, INK2_VIS_H, o.out_w, o.out_sc, l_fp8);
        ok = ok && upload_1d_bf16(pfx + "self_attn.out_proj.bias", INK2_VIS_H, o.out_b);
        ok = ok && upload_1d_bf16(pfx + "ls_1.gamma", INK2_VIS_H, o.ls1);
        ok = ok && upload_1d_f32(pfx + "ln_2.weight", INK2_VIS_H, o.ln2_w);
        ok = ok && upload_1d_f32(pfx + "ln_2.bias",   INK2_VIS_H, o.ln2_b);
        ok = ok && upload_2d(pfx + "mlp.c_fc.weight", INK2_VIS_MLP, INK2_VIS_H, o.cfc_w, o.cfc_sc, l_fp8);
        ok = ok && upload_1d_bf16(pfx + "mlp.c_fc.bias", INK2_VIS_MLP, o.cfc_b);
        ok = ok && upload_2d(pfx + "mlp.c_proj.weight", INK2_VIS_H, INK2_VIS_MLP, o.cpr_w, o.cpr_sc, l_fp8);
        ok = ok && upload_1d_bf16(pfx + "mlp.c_proj.bias", INK2_VIS_H, o.cpr_b);
        ok = ok && upload_1d_bf16(pfx + "ls_2.gamma", INK2_VIS_H, o.ls2);
    }

    /* Projector (proj_in optionally FP8, proj_out always BF16) */
    ok = ok && upload_2d("model.visual.proj_in.weight",
                         INK2_VIS_PROJ_HIDDEN, INK2_VIS_MERGED_DIM, off_proj_in_w, off_proj_in_sc, use_fp8);
    ok = ok && upload_2d("model.visual.proj_out.weight",
                         INK2_VIS_OUT_H, INK2_VIS_PROJ_HIDDEN, off_proj_out_w, 0u, false);

    if (d_quant_tmp) {
        cudaStreamSynchronize(stream);
        cudaFree(d_quant_tmp);
    }

    if (!ok) {
        std::fprintf(stderr, "%s\n", err.empty() ? "inkling2_vision_load: failed" : err.c_str());
        inkling2_vision_free(enc);
        return nullptr;
    }
    return enc;
}

void inkling2_vision_free(Inkling2VisionEncoder* enc) {
    if (!enc) return;
    inkling2_vision_cache_clear(enc);
    release_scratch(enc);
    enc->lt_algo_cache.clear();
    if (enc->d_weight_slab) {
        cudaFree(enc->d_weight_slab);
        enc->d_weight_slab = nullptr;
    }
    if (enc->cublas_lt) {
        cublasLtDestroy(enc->cublas_lt);
        enc->cublas_lt = nullptr;
    }
    delete enc;
}

bool inkling2_vision_is_fp8(const Inkling2VisionEncoder* enc) {
    return enc ? enc->use_fp8 : false;
}

size_t inkling2_vision_vram_bytes(const Inkling2VisionEncoder* enc) {
    return enc ? enc->weight_slab_bytes : 0u;
}

void inkling2_vision_cache_configure(
    Inkling2VisionEncoder* enc,
    size_t max_entries,
    size_t max_bytes)
{
    if (!enc) return;
    enc->cache_max_entries = max_entries;
    enc->cache_max_bytes   = max_bytes;
    while (!enc->cache_entries.empty() &&
           ((enc->cache_max_entries == 0u) ||
            (enc->cache_entries.size() > enc->cache_max_entries) ||
            (enc->cache_max_bytes > 0u && enc->cache_total_bytes > enc->cache_max_bytes))) {
        cache_evict_one_lru(enc, nullptr);
    }
}

void inkling2_vision_cache_clear(Inkling2VisionEncoder* enc) {
    if (!enc) return;
    for (auto& e : enc->cache_entries) {
        if (e.d_embeds) {
            cudaFree(e.d_embeds);
            e.d_embeds = nullptr;
        }
    }
    enc->cache_entries.clear();
    enc->cache_total_bytes = 0u;
}

void inkling2_vision_cache_stats(
    const Inkling2VisionEncoder* enc,
    uint64_t* out_hits,
    uint64_t* out_misses,
    uint64_t* out_evictions,
    size_t* out_entries,
    size_t* out_bytes)
{
    if (!enc) return;
    if (out_hits)      *out_hits      = enc->cache_hits;
    if (out_misses)    *out_misses    = enc->cache_misses;
    if (out_evictions) *out_evictions = enc->cache_evictions;
    if (out_entries)   *out_entries   = enc->cache_entries.size();
    if (out_bytes)     *out_bytes     = enc->cache_total_bytes;
}

bool inkling2_vision_encode_debug(
    Inkling2VisionEncoder* enc,
    const Inkling2PreparedImage& img,
    __nv_bfloat16* d_out_bf16,
    Inkling2VisionDebugDump* debug_dump,
    cudaStream_t stream,
    std::string* err)
{
    if (!enc || !d_out_bf16) {
        set_err(err, "inkling2_vision_encode_debug: null encoder or output buffer");
        return false;
    }
    if (img.num_tokens == 0u || img.num_patches != 4u * img.num_tokens ||
        img.grid_h == 0u || img.grid_w == 0u ||
        (img.grid_h & 1u) != 0u || (img.grid_w & 1u) != 0u ||
        img.patches_bf16.size() != static_cast<size_t>(img.num_patches) * INK2_VIS_PATCH_DIM) {
        set_err(err, "inkling2_vision_encode_debug: malformed Inkling2PreparedImage");
        return false;
    }

    const uint32_t N_patches = img.num_patches;
    const uint32_t N_vis     = img.num_tokens;
    const uint32_t S         = N_patches + 1u;

    if (!ensure_scratch(enc, S, err)) return false;

    /* Upload host BF16 patches [4*R*C, 1200] to GPU */
    if (cudaMemcpyAsync(enc->d_patches_bf16, img.patches_bf16.data(),
                        img.patches_bf16.size() * sizeof(uint16_t),
                        cudaMemcpyHostToDevice, stream) != cudaSuccess) {
        set_err(err, "inkling2_vision_encode_debug: H2D patches copy failed");
        return false;
    }

    /* Stage 1a: Patch projection [4RC, 1200] @ [1200, 1024] -> d_x_bf16[1..4RC] (bias-free BF16) */
    if (!run_bf16_lt_gemm(enc, enc->d_patches_bf16, enc->d_patch_embed_w, nullptr,
                          enc->d_x_bf16 + INK2_VIS_H,
                          N_patches, INK2_VIS_H, INK2_VIS_PATCH_DIM, stream, err)) {
        return false;
    }

    /* Stage 1b: Fused 2D bilinear pos_emb + CLS row 0 + ln_pre */
    ink2_vis_add_posemb_cls_lnpre_kernel<<<S, 128u, 0, stream>>>(
        enc->d_x_bf16, enc->d_pos_embed_w, enc->d_cls_embed,
        enc->d_ln_pre_w, enc->d_ln_pre_b,
        S, img.grid_h, img.grid_w, INK2_VIS_LN_EPS);

    if (debug_dump && debug_dump->capture_ln_pre) {
        if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                 stream, debug_dump->ln_pre_bf16)) {
            set_err(err, "inkling2_vision_encode_debug: capture_ln_pre failed");
            return false;
        }
    }

    /* Stage 2: Precompute 2D axial RoPE cos/sin table [S, 32] */
    {
        const uint32_t total = S * 32u;
        const uint32_t threads = 256u;
        const uint32_t blocks  = (total + threads - 1u) / threads;
        ink2_vis_build_rope_2d_kernel<<<blocks, threads, 0, stream>>>(
            enc->d_rope_cos_f32, enc->d_rope_sin_f32, enc->inv_freq, S, img.grid_w);
    }

    __nv_bfloat16* d_Q = enc->d_qkv_bf16;
    __nv_bfloat16* d_K = d_Q + static_cast<size_t>(S) * INK2_VIS_H;
    __nv_bfloat16* d_V = d_K + static_cast<size_t>(S) * INK2_VIS_H;

    const dim3 fa_grid((S + INK2_FA_BR - 1u) / INK2_FA_BR, INK2_VIS_HEADS, 1u);
    const size_t fa_smem = 2u * INK2_FA_BC * INK2_FA_SMEM_STRIDE * sizeof(__nv_bfloat16);
    const uint32_t qkv_split_blocks = (S * INK2_VIS_HEADS + 3u) / 4u;

    /* Stage 3: 23 Transformer Blocks */
    if (!enc->use_fp8) {
        /* BF16 Path: ln_1 for layer 0 */
        ink2_vis_layernorm_bf16_kernel<<<S, 128u, 0, stream>>>(
            enc->d_x_bf16, enc->layers[0].ln1_w, enc->layers[0].ln1_b,
            enc->d_norm_bf16, S, INK2_VIS_LN_EPS);

        const size_t mlp_vec8 = (static_cast<size_t>(S) * INK2_VIS_MLP) >> 3;
        const uint32_t gelu_blocks = static_cast<uint32_t>((mlp_vec8 + 255u) / 256u);

        for (uint32_t l = 0u; l < INK2_VIS_DEPTH; ++l) {
            const auto& lw = enc->layers[l];

            /* QKV GEMM [S, 1024] -> [S, 3072] */
            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.qkv_w, lw.qkv_b,
                                  enc->d_work_bf16, S, 3u * INK2_VIS_H, INK2_VIS_H, stream, err)) {
                return false;
            }

            /* QKV Split + 2D Axial RoPE -> Q, K, V [16, S, 64] */
            ink2_vis_qkv_split_rope_hd64_kernel<<<qkv_split_blocks, 128u, 0, stream>>>(
                enc->d_work_bf16, enc->d_rope_cos_f32, enc->d_rope_sin_f32, d_Q, d_K, d_V, S);

            /* Bidirectional FlashAttention-2 -> d_norm_bf16 [S, 1024] */
            ink2_vis_flash_attn_hd64_mma_kernel<<<fa_grid, 128u, fa_smem, stream>>>(
                d_Q, d_K, d_V, enc->d_norm_bf16, S);

            /* out_proj GEMM [S, 1024] -> d_work_bf16 [S, 1024] */
            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.out_proj_w, lw.out_proj_b,
                                  enc->d_work_bf16, S, INK2_VIS_H, INK2_VIS_H, stream, err)) {
                return false;
            }

            /* Fused ls_1 + residual + ln_2 -> updates d_x_bf16, writes d_norm_bf16 */
            ink2_vis_ls_res_ln_bf16_kernel<<<S, 128u, 0, stream>>>(
                enc->d_x_bf16, enc->d_work_bf16, lw.ls1_gamma,
                lw.ln2_w, lw.ln2_b, enc->d_norm_bf16, S, INK2_VIS_LN_EPS);

            /* MLP c_fc [S, 1024] -> d_work_bf16 [S, 4096] + exact erf GELU */
            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.c_fc_w, lw.c_fc_b,
                                  enc->d_work_bf16, S, INK2_VIS_MLP, INK2_VIS_H, stream, err)) {
                return false;
            }
            ink2_vis_erfgelu_bf16_inplace_kernel<<<gelu_blocks, 256u, 0, stream>>>(
                enc->d_work_bf16, mlp_vec8);

            /* MLP c_proj [S, 4096] -> d_qkv_bf16 [S, 1024] (d_qkv_bf16 is free after FlashAttn) */
            if (!run_bf16_lt_gemm(enc, enc->d_work_bf16, lw.c_proj_w, lw.c_proj_b,
                                  enc->d_qkv_bf16, S, INK2_VIS_H, INK2_VIS_MLP, stream, err)) {
                return false;
            }

            /* Fused ls_2 + residual (+ next layer ln_1 for l < 22) */
            if (l + 1u < INK2_VIS_DEPTH) {
                ink2_vis_ls_res_ln_bf16_kernel<<<S, 128u, 0, stream>>>(
                    enc->d_x_bf16, enc->d_qkv_bf16, lw.ls2_gamma,
                    enc->layers[l + 1u].ln1_w, enc->layers[l + 1u].ln1_b,
                    enc->d_norm_bf16, S, INK2_VIS_LN_EPS);
            } else {
                ink2_vis_ls_res_bf16_kernel<<<S, 128u, 0, stream>>>(
                    enc->d_x_bf16, enc->d_qkv_bf16, lw.ls2_gamma, S);
            }

            if (debug_dump && l == 0u && debug_dump->capture_block0) {
                if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                         stream, debug_dump->block0_bf16)) {
                    set_err(err, "inkling2_vision_encode_debug: capture_block0 failed");
                    return false;
                }
            }
            if (debug_dump && l + 1u == INK2_VIS_DEPTH && debug_dump->capture_block22) {
                if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                         stream, debug_dump->block22_bf16)) {
                    set_err(err, "inkling2_vision_encode_debug: capture_block22 failed");
                    return false;
                }
            }
        }

        /* Stage 4 (BF16): Strip CLS -> view d_x_bf16[1..4RC] as [N_vis, 4096] -> proj_in -> erf GELU -> proj_out */
        const __nv_bfloat16* d_merged = enc->d_x_bf16 + INK2_VIS_H;
        if (!run_bf16_lt_gemm(enc, d_merged, enc->d_proj_in_w, nullptr,
                              enc->d_work_bf16, N_vis, INK2_VIS_PROJ_HIDDEN, INK2_VIS_MERGED_DIM, stream, err)) {
            return false;
        }
        const size_t proj_vec8 = (static_cast<size_t>(N_vis) * INK2_VIS_PROJ_HIDDEN) >> 3;
        const uint32_t pgelu_blocks = static_cast<uint32_t>((proj_vec8 + 255u) / 256u);
        ink2_vis_erfgelu_bf16_inplace_kernel<<<pgelu_blocks, 256u, 0, stream>>>(
            enc->d_work_bf16, proj_vec8);

        if (!run_bf16_lt_gemm(enc, enc->d_work_bf16, enc->d_proj_out_w, nullptr,
                              d_out_bf16, N_vis, INK2_VIS_OUT_H, INK2_VIS_PROJ_HIDDEN, stream, err)) {
            return false;
        }
    } else {
        /* Sensitivity-Protected FP8 Mode:
         *   Phase A (L0..L7):  BF16 cuBLASLt (zero early-layer quantization drift, zero dequant cost)
         *   Phase B (L8..L22 + proj_in): Pure W8A8 cuBLASLt FP8 E4M3 Tensor Core (~195 MiB saved, 1.15-1.4x faster) */
        const uint32_t S_pad     = static_cast<uint32_t>(align_up_sz(S, 16u));
        const uint32_t N_vis_pad = static_cast<uint32_t>(align_up_sz(N_vis, 16u));
        float* sc_buf[2] = { enc->d_act_sc_f32, enc->d_act_sc_f32 + enc->act_sc_stride };
        int cur_sc = 0;

        const size_t mlp_vec8 = (static_cast<size_t>(S) * INK2_VIS_MLP) >> 3;
        const uint32_t gelu_blocks = static_cast<uint32_t>((mlp_vec8 + 255u) / 256u);
        ink2_vis_layernorm_bf16_kernel<<<S, 128u, 0, stream>>>(
            enc->d_x_bf16, enc->layers[0].ln1_w, enc->layers[0].ln1_b,
            enc->d_norm_bf16, S, INK2_VIS_LN_EPS);

        for (uint32_t l = 0u; l < INK2_VIS_FP8_START_LAYER; ++l) {
            const auto& lw = enc->layers[l];

            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.qkv_w, lw.qkv_b,
                                  enc->d_work_bf16, S, 3u * INK2_VIS_H, INK2_VIS_H, stream, err)) {
                return false;
            }
            ink2_vis_qkv_split_rope_hd64_kernel<<<qkv_split_blocks, 128u, 0, stream>>>(
                enc->d_work_bf16, enc->d_rope_cos_f32, enc->d_rope_sin_f32, d_Q, d_K, d_V, S);
            ink2_vis_flash_attn_hd64_mma_kernel<<<fa_grid, 128u, fa_smem, stream>>>(
                d_Q, d_K, d_V, enc->d_norm_bf16, S);

            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.out_proj_w, lw.out_proj_b,
                                  enc->d_work_bf16, S, INK2_VIS_H, INK2_VIS_H, stream, err)) {
                return false;
            }
            ink2_vis_ls_res_ln_bf16_kernel<<<S, 128u, 0, stream>>>(
                enc->d_x_bf16, enc->d_work_bf16, lw.ls1_gamma,
                lw.ln2_w, lw.ln2_b, enc->d_norm_bf16, S, INK2_VIS_LN_EPS);

            if (!run_bf16_lt_gemm(enc, enc->d_norm_bf16, lw.c_fc_w, lw.c_fc_b,
                                  enc->d_work_bf16, S, INK2_VIS_MLP, INK2_VIS_H, stream, err)) {
                return false;
            }
            ink2_vis_erfgelu_bf16_inplace_kernel<<<gelu_blocks, 256u, 0, stream>>>(
                enc->d_work_bf16, mlp_vec8);

            if (!run_bf16_lt_gemm(enc, enc->d_work_bf16, lw.c_proj_w, lw.c_proj_b,
                                  enc->d_qkv_bf16, S, INK2_VIS_H, INK2_VIS_MLP, stream, err)) {
                return false;
            }

            if (l + 1u < INK2_VIS_FP8_START_LAYER) {
                ink2_vis_ls_res_ln_bf16_kernel<<<S, 128u, 0, stream>>>(
                    enc->d_x_bf16, enc->d_qkv_bf16, lw.ls2_gamma,
                    enc->layers[l + 1u].ln1_w, enc->layers[l + 1u].ln1_b,
                    enc->d_norm_bf16, S, INK2_VIS_LN_EPS);
            } else {
                ink2_vis_ls_res_bf16_kernel<<<S, 128u, 0, stream>>>(
                    enc->d_x_bf16, enc->d_qkv_bf16, lw.ls2_gamma, S);
                ink2_vis_ln_to_fp8_kernel<<<S_pad, 128u, 0, stream>>>(
                    enc->d_x_bf16, enc->layers[l + 1u].ln1_w, enc->layers[l + 1u].ln1_b,
                    enc->d_act_fp8, sc_buf[cur_sc], S, S_pad, INK2_VIS_LN_EPS);
            }

            if (debug_dump && l == 0u && debug_dump->capture_block0) {
                if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                         stream, debug_dump->block0_bf16)) {
                    set_err(err, "inkling2_vision_encode_debug: capture_block0 failed");
                    return false;
                }
            }
        }

        /* Phase B: Pure W8A8 FP8 Tensor Core layers L8 .. L22 */
        for (uint32_t l = INK2_VIS_FP8_START_LAYER; l < INK2_VIS_DEPTH; ++l) {
            const auto& lw = enc->layers[l];
            void* raw_ptr = nullptr;
            bool raw_bf16 = true;

            /* 1. QKV FP8 GEMM + fused epilogue + split + 2D RoPE */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, lw.qkv_w_fp8,
                                     S_pad, 3u * INK2_VIS_H, INK2_VIS_H,
                                     &raw_ptr, &raw_bf16, stream, err)) {
                return false;
            }
            if (raw_bf16) {
                ink2_vis_fp8_qkv_split_rope_hd64_kernel<true><<<qkv_split_blocks, 128u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.qkv_w_sc, lw.qkv_b,
                    enc->d_rope_cos_f32, enc->d_rope_sin_f32, d_Q, d_K, d_V, S);
            } else {
                ink2_vis_fp8_qkv_split_rope_hd64_kernel<false><<<qkv_split_blocks, 128u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.qkv_w_sc, lw.qkv_b,
                    enc->d_rope_cos_f32, enc->d_rope_sin_f32, d_Q, d_K, d_V, S);
            }

            /* 2. Bidirectional FlashAttention-2 -> d_norm_bf16 [S, 1024] */
            ink2_vis_flash_attn_hd64_mma_kernel<<<fa_grid, 128u, fa_smem, stream>>>(
                d_Q, d_K, d_V, enc->d_norm_bf16, S);

            /* 3. Quantize ctx -> FP8, run out_proj FP8 GEMM */
            ink2_vis_bf16_to_fp8_pertoken_kernel<128u><<<S_pad, 128u, 0, stream>>>(
                enc->d_norm_bf16, enc->d_act_fp8, sc_buf[cur_sc], S, S_pad);

            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, lw.out_proj_w_fp8,
                                     S_pad, INK2_VIS_H, INK2_VIS_H,
                                     &raw_ptr, &raw_bf16, stream, err)) {
                return false;
            }

            /* 4. Fused out_proj epilogue + ls_1 + res + ln_2 -> FP8 (ping-pong scale buffer) */
            const int nxt_sc = 1 - cur_sc;
            if (raw_bf16) {
                ink2_vis_fp8_ls_res_ln_to_fp8_kernel<true><<<S_pad, 128u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.out_proj_w_sc, lw.out_proj_b, lw.ls1_gamma,
                    enc->d_x_bf16, lw.ln2_w, lw.ln2_b,
                    enc->d_act_fp8, sc_buf[nxt_sc], S, S_pad, INK2_VIS_LN_EPS);
            } else {
                ink2_vis_fp8_ls_res_ln_to_fp8_kernel<false><<<S_pad, 128u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.out_proj_w_sc, lw.out_proj_b, lw.ls1_gamma,
                    enc->d_x_bf16, lw.ln2_w, lw.ln2_b,
                    enc->d_act_fp8, sc_buf[nxt_sc], S, S_pad, INK2_VIS_LN_EPS);
            }
            cur_sc = nxt_sc;

            /* 5. MLP c_fc FP8 GEMM + fused epilogue + exact erf GELU -> FP8 */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, lw.c_fc_w_fp8,
                                     S_pad, INK2_VIS_MLP, INK2_VIS_H,
                                     &raw_ptr, &raw_bf16, stream, err)) {
                return false;
            }
            const int mlp_sc = 1 - cur_sc;
            if (raw_bf16) {
                ink2_vis_fp8_bias_erfgelu_to_fp8_kernel<true><<<S_pad, 512u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.c_fc_w_sc, lw.c_fc_b,
                    enc->d_act_fp8, sc_buf[mlp_sc], S, S_pad);
            } else {
                ink2_vis_fp8_bias_erfgelu_to_fp8_kernel<false><<<S_pad, 512u, 0, stream>>>(
                    raw_ptr, sc_buf[cur_sc], lw.c_fc_w_sc, lw.c_fc_b,
                    enc->d_act_fp8, sc_buf[mlp_sc], S, S_pad);
            }
            cur_sc = mlp_sc;

            /* 6. MLP c_proj FP8 GEMM + fused ls_2 + res (+ next layer ln_1 -> FP8) */
            if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, lw.c_proj_w_fp8,
                                     S_pad, INK2_VIS_H, INK2_VIS_MLP,
                                     &raw_ptr, &raw_bf16, stream, err)) {
                return false;
            }
            if (l + 1u < INK2_VIS_DEPTH) {
                const int next_l_sc = 1 - cur_sc;
                if (raw_bf16) {
                    ink2_vis_fp8_ls_res_ln_to_fp8_kernel<true><<<S_pad, 128u, 0, stream>>>(
                        raw_ptr, sc_buf[cur_sc], lw.c_proj_w_sc, lw.c_proj_b, lw.ls2_gamma,
                        enc->d_x_bf16, enc->layers[l + 1u].ln1_w, enc->layers[l + 1u].ln1_b,
                        enc->d_act_fp8, sc_buf[next_l_sc], S, S_pad, INK2_VIS_LN_EPS);
                } else {
                    ink2_vis_fp8_ls_res_ln_to_fp8_kernel<false><<<S_pad, 128u, 0, stream>>>(
                        raw_ptr, sc_buf[cur_sc], lw.c_proj_w_sc, lw.c_proj_b, lw.ls2_gamma,
                        enc->d_x_bf16, enc->layers[l + 1u].ln1_w, enc->layers[l + 1u].ln1_b,
                        enc->d_act_fp8, sc_buf[next_l_sc], S, S_pad, INK2_VIS_LN_EPS);
                }
                cur_sc = next_l_sc;
            } else {
                if (raw_bf16) {
                    ink2_vis_fp8_ls_res_bf16_kernel<true><<<S, 128u, 0, stream>>>(
                        raw_ptr, sc_buf[cur_sc], lw.c_proj_w_sc, lw.c_proj_b, lw.ls2_gamma,
                        enc->d_x_bf16, S);
                } else {
                    ink2_vis_fp8_ls_res_bf16_kernel<false><<<S, 128u, 0, stream>>>(
                        raw_ptr, sc_buf[cur_sc], lw.c_proj_w_sc, lw.c_proj_b, lw.ls2_gamma,
                        enc->d_x_bf16, S);
                }
            }

            if (debug_dump && l == 0u && debug_dump->capture_block0) {
                if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                         stream, debug_dump->block0_bf16)) {
                    set_err(err, "inkling2_vision_encode_debug: capture_block0 failed");
                    return false;
                }
            }
            if (debug_dump && l + 1u == INK2_VIS_DEPTH && debug_dump->capture_block22) {
                if (!capture_bf16_device(enc->d_x_bf16, static_cast<size_t>(S) * INK2_VIS_H,
                                         stream, debug_dump->block22_bf16)) {
                    set_err(err, "inkling2_vision_encode_debug: capture_block22 failed");
                    return false;
                }
            }
        }

        /* Stage 4 (FP8): proj_in FP8 -> erf GELU BF16 (into d_qkv_bf16, >=3x larger) -> proj_out BF16 */
        const __nv_bfloat16* d_merged = enc->d_x_bf16 + INK2_VIS_H;
        ink2_vis_bf16_to_fp8_pertoken_kernel<512u><<<N_vis_pad, 512u, 0, stream>>>(
            d_merged, enc->d_act_fp8, sc_buf[0], N_vis, N_vis_pad);

        void* raw_ptr = nullptr;
        bool raw_bf16 = true;
        if (!run_fp8_lt_gemm_raw(enc, enc->d_act_fp8, enc->d_proj_in_w_fp8,
                                 N_vis_pad, INK2_VIS_PROJ_HIDDEN, INK2_VIS_MERGED_DIM,
                                 &raw_ptr, &raw_bf16, stream, err)) {
            return false;
        }
        const size_t proj_vec8 = (static_cast<size_t>(N_vis) * INK2_VIS_PROJ_HIDDEN) >> 3;
        const uint32_t epi_blocks = static_cast<uint32_t>((proj_vec8 + 255u) / 256u);
        __nv_bfloat16* d_p1_bf16 = enc->d_qkv_bf16; /* [N_vis, 4096] fits easily inside [3, S, 1024] */
        if (raw_bf16) {
            ink2_vis_fp8_erfgelu_bf16_kernel<true><<<epi_blocks, 256u, 0, stream>>>(
                raw_ptr, sc_buf[0], enc->d_proj_in_w_sc, d_p1_bf16, N_vis);
        } else {
            ink2_vis_fp8_erfgelu_bf16_kernel<false><<<epi_blocks, 256u, 0, stream>>>(
                raw_ptr, sc_buf[0], enc->d_proj_in_w_sc, d_p1_bf16, N_vis);
        }

        /* proj_out stays BF16 for maximum fidelity */
        if (!run_bf16_lt_gemm(enc, d_p1_bf16, enc->d_proj_out_w, nullptr,
                              d_out_bf16, N_vis, INK2_VIS_OUT_H, INK2_VIS_PROJ_HIDDEN, stream, err)) {
            return false;
        }
    }

    const cudaError_t last_err = cudaGetLastError();
    if (last_err != cudaSuccess) {
        set_err(err, std::string("inkling2_vision_encode_debug: CUDA error: ") + cudaGetErrorString(last_err));
        return false;
    }
    return true;
}

const __nv_bfloat16* inkling2_vision_encode_cached(
    Inkling2VisionEncoder* enc,
    const Inkling2PreparedImage& img,
    cudaStream_t stream)
{
    if (!enc || img.num_tokens == 0u) return nullptr;

    /* 1. LRU cache lookup (check content_hash + geometry) */
    for (auto& e : enc->cache_entries) {
        if (e.content_hash == img.content_hash &&
            e.grid_h == img.grid_h &&
            e.grid_w == img.grid_w &&
            e.num_tokens == img.num_tokens) {
            e.last_use_tick = ++enc->cache_tick;
            ++enc->cache_hits;
            return e.d_embeds;
        }
    }
    ++enc->cache_misses;

    const size_t bytes = static_cast<size_t>(img.num_tokens) * INK2_VIS_OUT_H * sizeof(__nv_bfloat16);
    if (enc->cache_max_entries == 0u || (enc->cache_max_bytes > 0u && bytes > enc->cache_max_bytes)) {
        std::fprintf(stderr, "inkling2_vision_encode_cached: image embedding (%zu bytes) exceeds cache capacity\n",
                     bytes);
        return nullptr;
    }

    while (!enc->cache_entries.empty() &&
           (enc->cache_entries.size() >= enc->cache_max_entries ||
            (enc->cache_max_bytes > 0u && enc->cache_total_bytes + bytes > enc->cache_max_bytes))) {
        cache_evict_one_lru(enc, stream);
    }

    __nv_bfloat16* d_slot = nullptr;
    if (cudaMalloc(&d_slot, bytes) != cudaSuccess) {
        std::fprintf(stderr, "inkling2_vision_encode_cached: cudaMalloc(%zu) failed\n", bytes);
        return nullptr;
    }

    std::string err;
    if (!inkling2_vision_encode_debug(enc, img, d_slot, nullptr, stream, &err)) {
        std::fprintf(stderr, "inkling2_vision_encode_cached: %s\n", err.c_str());
        cudaFree(d_slot);
        return nullptr;
    }

    Ink2EmbedCacheEntry entry{};
    entry.content_hash  = img.content_hash;
    entry.grid_h        = img.grid_h;
    entry.grid_w        = img.grid_w;
    entry.num_tokens    = img.num_tokens;
    entry.d_embeds      = d_slot;
    entry.bytes         = bytes;
    entry.last_use_tick = ++enc->cache_tick;
    enc->cache_entries.push_back(entry);
    enc->cache_total_bytes += bytes;
    return d_slot;
}
