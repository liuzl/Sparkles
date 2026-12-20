/*
 * Self-Contained DFlash-2 Speculative Drafter + Lossless Verifier for Muse-Glimmer-1.5-30B
 * on NVIDIA GB10 (SM121 / sm_121a, CUDA 13.5).
 *
 * Implements `DFlash2DraftModel` (`Muse-Glimmer-1.5-30B-NVFP4-assistant` & BF16 sibling):
 *   - 5-tap target feature fusion (`target_layer_ids = [1, 13, 25, 37, 49]` -> `fc` -> `hidden_norm`)
 *   - Per-session sliding-window context KV ring (`sliding_window = 2048`, 8 KV heads x 128)
 *   - Raw un-normed target `embed_tokens` lookup (BF16 or ModelOpt NVFP4, NO embed RMSNorm!)
 *   - Dynamic two-tap grouped causal convolutions (`attention_conv` & `mlp_conv`, `g = 16`, `k = 2`)
 *   - Bidirectional (`is_causal = false`) block-16 sliding-window 4:1 GQA attention with QK-norm + RoPE
 *   - Coalesced SM121 W4A16_NVFP4 & BF16 small-M GEMM/GEMV + tiled cuBLAS TC prefill fallback
 *   - Single-pass weight-shared target `lm_head` top-K unary scoring + `output_multiplier` + softcap
 *   - Rank-256 bilinear `candidate_selector` walk (greedy & lossless Leviathan stochastic shaping)
 *   - Lossless greedy & Leviathan rejection/residual verification for `B = 1` and batched `B >= 2`
 *
 * Build guarantees: ZERO nvcc/g++ warnings, STACK:0, LOCAL:0, CALL.REL == 0, zero libcuda.so.
 */

#include "glimmer_dflash2.h"
#include "glimmer_common.cuh"
#include "glimmer_safetensors.h"
#include "sparkles_json.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace sparkles {
namespace glimmer {

namespace {

static constexpr uint32_t kDf2TopkBlocks       = 192u;
static constexpr uint32_t kDf2CtxChunkRows     = 128u;
static constexpr size_t   kDf2DequantMaxBytes  = 64ull * 1024ull * 1024ull; /* 64 MiB BF16 tile cap */

/* ============================================================================
 * 1. Host JSON Config Helpers
 * ============================================================================ */

bool file_exists_reg(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool dir_exists(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

bool read_text_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::in | std::ios::binary);
    if (!f) return false;
    std::ostringstream ss;
    ss << f.rdbuf();
    out = ss.str();
    return true;
}

uint32_t json_u32(const sparkles::JsonValue* obj, const char* key, uint32_t def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    int64_t iv = 0;
    if (v->try_int64(iv) && iv >= 0) return static_cast<uint32_t>(iv);
    double dv = 0.0;
    if (v->try_double(dv) && dv >= 0.0) return static_cast<uint32_t>(dv);
    return def;
}

int32_t json_i32(const sparkles::JsonValue* obj, const char* key, int32_t def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    int64_t iv = 0;
    if (v->try_int64(iv)) return static_cast<int32_t>(iv);
    return def;
}

float json_f32(const sparkles::JsonValue* obj, const char* key, float def, bool* found = nullptr) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_number()) return def;
    double dv = 0.0;
    if (v->try_double(dv)) {
        if (found) *found = true;
        return static_cast<float>(dv);
    }
    return def;
}

bool json_bool(const sparkles::JsonValue* obj, const char* key, bool def) {
    if (!obj) return def;
    const sparkles::JsonValue* v = obj->get(key);
    if (!v || !v->is_bool()) return def;
    return v->bval;
}

inline bool scale2_matches(float a, float b) {
    const float diff = std::fabs(a - b);
    const float ref  = std::max(std::fabs(a), std::fabs(b));
    return diff <= 1.0e-7f * std::max(1.0f, ref);
}

/* ============================================================================
 * 2. SM121 Device Primitives (ZERO CALL.REL, ZERO LOCAL/STACK SPILLS)
 * ============================================================================ */

__device__ __forceinline__ bool df2_sampling_is_greedy(const GlimmerSamplingParams& p) {
    return !(p.temperature > 0.0f) || !isfinite(p.temperature) || (p.top_k == 1u);
}

__device__ __forceinline__ uint64_t df2_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* Deterministic open-interval Uniform(0, 1) in FP64 (53-bit mantissa, strictly in (0, 1)). */
__device__ __forceinline__ double df2_u01_f64(uint64_t seed, uint64_t counter, uint64_t domain, uint32_t idx) {
    const uint64_t k0 = df2_splitmix64(seed ^ domain ^ (counter * 0x94D049BB133111EBULL));
    const uint64_t k  = df2_splitmix64(k0 ^ (static_cast<uint64_t>(idx) * 0x9E3779B97F4A7C15ULL));
    return (static_cast<double>(k >> 11) + 0.5) * (1.0 / 9007199254740992.0);
}

__device__ __forceinline__ float df2_u01_f32(uint64_t seed, uint64_t counter, uint64_t domain, uint32_t idx) {
    const float u = static_cast<float>(df2_u01_f64(seed, counter, domain, idx));
    return fminf(fmaxf(u, 1.0e-7f), 1.0f - 1.0e-7f);
}

/* Exact IEEE FP32 -> order-preserving uint32 for radix selection (matches kernels_core.cu). */
__device__ __forceinline__ uint32_t df2_f32_to_sortable_u32(float x) {
    const uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__device__ __forceinline__ float df2_sortable_u32_to_f32(uint32_t u) {
    const uint32_t raw = (u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u;
    return __uint_as_float(raw);
}

__device__ __forceinline__ float df2_safe_expf(float x) {
    return (x >= -80.0f) ? __expf(x) : 0.0f;
}

__device__ __forceinline__ bool df2_token_seen(
    const uint32_t* __restrict__ seen_mask,
    uint32_t mask_words,
    const int32_t* __restrict__ extra_toks,
    uint32_t n_extra,
    uint32_t tok)
{
    if (seen_mask != nullptr && (tok >> 5) < mask_words) {
        if (((seen_mask[tok >> 5] >> (tok & 31u)) & 1u) != 0u) return true;
    }
    for (uint32_t e = 0u; e < n_extra; ++e) {
        if (extra_toks[e] == static_cast<int32_t>(tok)) return true;
    }
    return false;
}

/* ============================================================================
 * 3. Tap Capture & Raw Un-Normed Target Embedding Lookup Kernels
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_df2_capture_tap(
    const __nv_bfloat16* __restrict__ layer_x,
    __nv_bfloat16* __restrict__ taps,
    uint32_t num_rows, uint32_t hidden_size,
    uint32_t num_taps, uint32_t tap_slot)
{
    const uint32_t r = blockIdx.y;
    if (r >= num_rows) return;
    const uint32_t vdim = hidden_size >> 3;
    const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < vdim && ((hidden_size & 7u) == 0u)) {
        const uint4* src = reinterpret_cast<const uint4*>(layer_x + static_cast<uint64_t>(r) * hidden_size);
        uint4*       dst = reinterpret_cast<uint4*>(
            taps + (static_cast<uint64_t>(r) * num_taps + tap_slot) * hidden_size);
        dst[idx] = src[idx];
    } else if ((hidden_size & 7u) != 0u) {
        for (uint32_t c = idx; c < hidden_size; c += gridDim.x * blockDim.x) {
            taps[(static_cast<uint64_t>(r) * num_taps + tap_slot) * hidden_size + c] =
                layer_x[static_cast<uint64_t>(r) * hidden_size + c];
        }
    }
}

/* RAW UN-NORMED BF16 embedding lookup (NO MuseGlimmerRMSNorm!). */
__global__ void __launch_bounds__(256) k_df2_embed_raw_bf16(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const int32_t tok = token_ids[t];
    __nv_bfloat16* dst = out + static_cast<uint64_t>(t) * H;

    const bool valid = (tok >= 0 && static_cast<uint32_t>(tok) < V);
    if ((H & 7u) == 0u && (((reinterpret_cast<uintptr_t>(embed_table) | reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u)) {
        const uint32_t vdim = H >> 3;
        const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= vdim) return;
        uint4* dv = reinterpret_cast<uint4*>(dst);
        if (!valid) {
            dv[idx] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            const uint4* sv = reinterpret_cast<const uint4*>(
                embed_table + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * H);
            dv[idx] = sv[idx];
        }
    } else {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= H) return;
        dst[idx] = valid ? embed_table[static_cast<uint64_t>(static_cast<uint32_t>(tok)) * H + idx]
                         : f32_to_bf16(0.0f);
    }
}

/* RAW UN-NORMED ModelOpt NVFP4 embedding lookup (NO MuseGlimmerRMSNorm!). */
__global__ void __launch_bounds__(256) k_df2_embed_raw_nvfp4(
    const uint8_t* __restrict__ embed_w,
    const uint8_t* __restrict__ embed_s,
    float scale2,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t n_blk16 = H >> 4;
    const uint32_t b       = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blk16) return;

    const int32_t tok = token_ids[t];
    uint4* dv = reinterpret_cast<uint4*>(out + static_cast<uint64_t>(t) * H);
    if (tok < 0 || static_cast<uint32_t>(tok) >= V) {
        dv[static_cast<uint64_t>(b) * 2u + 0u] = make_uint4(0u, 0u, 0u, 0u);
        dv[static_cast<uint64_t>(b) * 2u + 1u] = make_uint4(0u, 0u, 0u, 0u);
        return;
    }

    const uint32_t half_h = H >> 1;
    const uint8_t* w_row  = embed_w + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * half_h;
    const uint8_t* s_row  = embed_s + static_cast<uint64_t>(static_cast<uint32_t>(tok)) * n_blk16;
    const uint2    q      = reinterpret_cast<const uint2*>(w_row)[b];
    const float    sc     = e4m3_to_f32(s_row[b]) * scale2;

    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
    dv[static_cast<uint64_t>(b) * 2u + 0u] = glimmer_pack_bf16x8(
        make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                    bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
        make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                    bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));

    e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
    dv[static_cast<uint64_t>(b) * 2u + 1u] = glimmer_pack_bf16x8(
        make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                    bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
        make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                    bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
}

/* ============================================================================
 * 4. Standard Qwen3 RMSNorm (w, NOT 1+w) & Dynamic Grouped Causal Conv Kernels
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_df2_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* src = x   + static_cast<uint64_t>(t) * D;
    __nv_bfloat16*       dst = out + static_cast<uint64_t>(t) * D;
    const bool vec_ok = ((D & 7u) == 0u) &&
                        (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(w) |
                           reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            sq = fmaf(v, v, sq);
        }
    }

    const float inv = rsqrtf(block_sum(sq, s_red) * fast_rcp_f32(static_cast<float>(D)) + eps);

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 xu = sv[i];
            const uint4 wu = wv[i];
            dv[i] = glimmer_pack_bf16x8(
                make_float4((bf16x2_lo_f32(xu.x) * inv) * bf16x2_lo_f32(wu.x),
                            (bf16x2_hi_f32(xu.x) * inv) * bf16x2_hi_f32(wu.x),
                            (bf16x2_lo_f32(xu.y) * inv) * bf16x2_lo_f32(wu.y),
                            (bf16x2_hi_f32(xu.y) * inv) * bf16x2_hi_f32(wu.y)),
                make_float4((bf16x2_lo_f32(xu.z) * inv) * bf16x2_lo_f32(wu.z),
                            (bf16x2_hi_f32(xu.z) * inv) * bf16x2_hi_f32(wu.z),
                            (bf16x2_lo_f32(xu.w) * inv) * bf16x2_lo_f32(wu.w),
                            (bf16x2_hi_f32(xu.w) * inv) * bf16x2_hi_f32(wu.w)));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            dst[i] = f32_to_bf16((bf16_to_f32(src[i]) * inv) * bf16_to_f32(w[i]));
        }
    }
}

/* Vectorized 128-bit Dynamic Grouped Causal Pre-Conv (8 BF16s/thread, group_size % 8 == 0). */
__global__ void __launch_bounds__(256) k_df2_grouped_conv_pre_u4(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base,
    __nv_bfloat16* __restrict__ out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride)
{
    const uint32_t row = blockIdx.x;
    const uint32_t c0  = (blockIdx.y * 256u + threadIdx.x) << 3;
    if (c0 >= hidden) return;

    const uint32_t g            = c0 / group_size;
    const uint32_t pos_in_block = row % block_size;
    const uint64_t row_off      = static_cast<uint64_t>(row) * hidden;
    const __nv_bfloat16* d_row  = delta + static_cast<uint64_t>(row) * delta_row_stride + g;

    const float d0 = bf16_to_f32(d_row[0]);
    const uint4 bv = *reinterpret_cast<const uint4*>(base + c0);
    const uint4 xv = *reinterpret_cast<const uint4*>(x + row_off + c0);

    float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
    float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
    float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
    float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
    float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
    float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
    float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
    float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

    for (uint32_t tap = 1u; tap < taps; ++tap) {
        if (pos_in_block >= tap) {
            const float dt = bf16_to_f32(d_row[tap * num_groups]);
            const uint4 bt = *reinterpret_cast<const uint4*>(base + static_cast<uint64_t>(tap) * hidden + c0);
            const uint4 xt = *reinterpret_cast<const uint4*>(x + static_cast<uint64_t>(row - tap) * hidden + c0);
            a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
            a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
            a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
            a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
            a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
            a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
            a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
            a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
        }
    }

    *reinterpret_cast<uint4*>(out + row_off + c0) = glimmer_pack_bf16x8(
        make_float4(a0, a1, a2, a3), make_float4(a4, a5, a6, a7));
}

/* Fused Post-Conv + Residual Add + Next Standard Qwen3 RMSNorm (arbitrary H = 6656, 128-bit u4). */
__global__ void __launch_bounds__(256) k_df2_grouped_conv_post_res_norm(
    const __nv_bfloat16* __restrict__ sub_out,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ base_post,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    uint32_t hidden, uint32_t block_size, uint32_t taps,
    uint32_t group_size, uint32_t num_groups,
    uint32_t delta_row_stride, uint32_t delta_side_offset,
    float eps)
{
    const uint32_t row          = blockIdx.x;
    const uint32_t pos_in_block = row % block_size;
    const uint64_t row_off      = static_cast<uint64_t>(row) * hidden;
    const __nv_bfloat16* d_base = delta + static_cast<uint64_t>(row) * delta_row_stride + delta_side_offset;

    __shared__ float s_red[8];
    float sq = 0.0f;

    const bool vec_ok = ((hidden & 7u) == 0u) && ((group_size & 7u) == 0u);
    if (vec_ok) {
        const uint32_t vdim = hidden >> 3;
        for (uint32_t vi = threadIdx.x; vi < vdim; vi += blockDim.x) {
            const uint32_t c0 = vi << 3;
            const uint32_t g  = c0 / group_size;
            const __nv_bfloat16* d_row = d_base + g;

            const float d0 = bf16_to_f32(d_row[0]);
            const uint4 bv = *reinterpret_cast<const uint4*>(base_post + c0);
            const uint4 xv = *reinterpret_cast<const uint4*>(sub_out + row_off + c0);

            float a0 = (bf16x2_lo_f32(bv.x) + d0) * bf16x2_lo_f32(xv.x);
            float a1 = (bf16x2_hi_f32(bv.x) + d0) * bf16x2_hi_f32(xv.x);
            float a2 = (bf16x2_lo_f32(bv.y) + d0) * bf16x2_lo_f32(xv.y);
            float a3 = (bf16x2_hi_f32(bv.y) + d0) * bf16x2_hi_f32(xv.y);
            float a4 = (bf16x2_lo_f32(bv.z) + d0) * bf16x2_lo_f32(xv.z);
            float a5 = (bf16x2_hi_f32(bv.z) + d0) * bf16x2_hi_f32(xv.z);
            float a6 = (bf16x2_lo_f32(bv.w) + d0) * bf16x2_lo_f32(xv.w);
            float a7 = (bf16x2_hi_f32(bv.w) + d0) * bf16x2_hi_f32(xv.w);

            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const float dt = bf16_to_f32(d_row[tap * num_groups]);
                    const uint4 bt = *reinterpret_cast<const uint4*>(base_post + static_cast<uint64_t>(tap) * hidden + c0);
                    const uint4 xt = *reinterpret_cast<const uint4*>(sub_out + static_cast<uint64_t>(row - tap) * hidden + c0);
                    a0 = fmaf(bf16x2_lo_f32(bt.x) + dt, bf16x2_lo_f32(xt.x), a0);
                    a1 = fmaf(bf16x2_hi_f32(bt.x) + dt, bf16x2_hi_f32(xt.x), a1);
                    a2 = fmaf(bf16x2_lo_f32(bt.y) + dt, bf16x2_lo_f32(xt.y), a2);
                    a3 = fmaf(bf16x2_hi_f32(bt.y) + dt, bf16x2_hi_f32(xt.y), a3);
                    a4 = fmaf(bf16x2_lo_f32(bt.z) + dt, bf16x2_lo_f32(xt.z), a4);
                    a5 = fmaf(bf16x2_hi_f32(bt.z) + dt, bf16x2_hi_f32(xt.z), a5);
                    a6 = fmaf(bf16x2_lo_f32(bt.w) + dt, bf16x2_lo_f32(xt.w), a6);
                    a7 = fmaf(bf16x2_hi_f32(bt.w) + dt, bf16x2_hi_f32(xt.w), a7);
                }
            }

            const uint4 ru = *reinterpret_cast<const uint4*>(residual + row_off + c0);
            const float r0 = round_to_bf16_f32(bf16x2_lo_f32(ru.x) + round_to_bf16_f32(a0));
            const float r1 = round_to_bf16_f32(bf16x2_hi_f32(ru.x) + round_to_bf16_f32(a1));
            const float r2 = round_to_bf16_f32(bf16x2_lo_f32(ru.y) + round_to_bf16_f32(a2));
            const float r3 = round_to_bf16_f32(bf16x2_hi_f32(ru.y) + round_to_bf16_f32(a3));
            const float r4 = round_to_bf16_f32(bf16x2_lo_f32(ru.z) + round_to_bf16_f32(a4));
            const float r5 = round_to_bf16_f32(bf16x2_hi_f32(ru.z) + round_to_bf16_f32(a5));
            const float r6 = round_to_bf16_f32(bf16x2_lo_f32(ru.w) + round_to_bf16_f32(a6));
            const float r7 = round_to_bf16_f32(bf16x2_hi_f32(ru.w) + round_to_bf16_f32(a7));

            sq = fmaf(r0, r0, sq); sq = fmaf(r1, r1, sq);
            sq = fmaf(r2, r2, sq); sq = fmaf(r3, r3, sq);
            sq = fmaf(r4, r4, sq); sq = fmaf(r5, r5, sq);
            sq = fmaf(r6, r6, sq); sq = fmaf(r7, r7, sq);

            *reinterpret_cast<uint4*>(residual + row_off + c0) = glimmer_pack_bf16x8(
                make_float4(r0, r1, r2, r3), make_float4(r4, r5, r6, r7));
        }
    } else {
        for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
            const uint32_t g = col / group_size;
            const __nv_bfloat16* d_row = d_base + g;
            float acc = (bf16_to_f32(base_post[col]) + bf16_to_f32(d_row[0])) * bf16_to_f32(sub_out[row_off + col]);
            for (uint32_t tap = 1u; tap < taps; ++tap) {
                if (pos_in_block >= tap) {
                    const float ct = bf16_to_f32(base_post[static_cast<uint64_t>(tap) * hidden + col]) +
                                     bf16_to_f32(d_row[tap * num_groups]);
                    acc = fmaf(ct, bf16_to_f32(sub_out[static_cast<uint64_t>(row - tap) * hidden + col]), acc);
                }
            }
            const float rv = round_to_bf16_f32(bf16_to_f32(residual[row_off + col]) + round_to_bf16_f32(acc));
            residual[row_off + col] = f32_to_bf16(rv);
            sq = fmaf(rv, rv, sq);
        }
    }

    const float inv = rsqrtf(block_sum(sq, s_red) * fast_rcp_f32(static_cast<float>(hidden)) + eps);

    if (vec_ok) {
        const uint32_t vdim = hidden >> 3;
        const uint4* rv = reinterpret_cast<const uint4*>(residual + row_off);
        const uint4* wv = reinterpret_cast<const uint4*>(next_norm_w);
        uint4*       ov = reinterpret_cast<uint4*>(next_norm_out + row_off);
        for (uint32_t vi = threadIdx.x; vi < vdim; vi += blockDim.x) {
            const uint4 ru = rv[vi];
            const uint4 wu = wv[vi];
            ov[vi] = glimmer_pack_bf16x8(
                make_float4((bf16x2_lo_f32(ru.x) * inv) * bf16x2_lo_f32(wu.x),
                            (bf16x2_hi_f32(ru.x) * inv) * bf16x2_hi_f32(wu.x),
                            (bf16x2_lo_f32(ru.y) * inv) * bf16x2_lo_f32(wu.y),
                            (bf16x2_hi_f32(ru.y) * inv) * bf16x2_hi_f32(wu.y)),
                make_float4((bf16x2_lo_f32(ru.z) * inv) * bf16x2_lo_f32(wu.z),
                            (bf16x2_hi_f32(ru.z) * inv) * bf16x2_hi_f32(wu.z),
                            (bf16x2_lo_f32(ru.w) * inv) * bf16x2_lo_f32(wu.w),
                            (bf16x2_hi_f32(ru.w) * inv) * bf16x2_hi_f32(wu.w)));
        }
    } else {
        for (uint32_t col = threadIdx.x; col < hidden; col += blockDim.x) {
            next_norm_out[row_off + col] = f32_to_bf16(
                (bf16_to_f32(residual[row_off + col]) * inv) * bf16_to_f32(next_norm_w[col]));
        }
    }
}

/* Fused Residual Add + Standard Qwen3 RMSNorm (used when conv_kernel_size == 0). */
__global__ void __launch_bounds__(256) k_df2_res_add_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ sub_out,
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_norm_out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint64_t off = static_cast<uint64_t>(t) * D;
    __shared__ float s_red[8];
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float rv = round_to_bf16_f32(bf16_to_f32(residual[off + i]) + bf16_to_f32(sub_out[off + i]));
        residual[off + i] = f32_to_bf16(rv);
        sq = fmaf(rv, rv, sq);
    }
    const float inv = rsqrtf(block_sum(sq, s_red) * fast_rcp_f32(static_cast<float>(D)) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        next_norm_out[off + i] = f32_to_bf16((bf16_to_f32(residual[off + i]) * inv) * bf16_to_f32(next_norm_w[i]));
    }
}

/* ============================================================================
 * 5. Streaming NVFP4 -> BF16 Dequant (M > 16 cuBLAS fallback) & SwiGLU
 *    (M <= 16 NVFP4 & BF16 projections use shared SM121 HMMA.16816 kernels
 *     from kernels_core.cu via launch_nvfp4_gemv_bf16 / launch_bf16_gemv_bf16.)
 * ============================================================================ */

/* Streaming SM121 NVFP4 -> BF16 dequant tile for cuBLAS BF16 Tensor Core GEMM (large M).
 * 2D grid: dim3((n_blk16 + 255) / 256, N) eliminates 64-bit integer division (CALL.REL == 0). */
__global__ void __launch_bounds__(256) k_df2_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row     = blockIdx.y;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t blk     = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || blk >= n_blk16) return;

    const uint64_t gid    = static_cast<uint64_t>(row) * n_blk16 + blk;
    const uint64_t l2_pol = l2_evict_first_policy();
    const uint2    q      = glimmer_ld_weight_u2(reinterpret_cast<const uint2*>(W_packed) + gid, l2_pol);
    const float    s2     = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    const float    sc     = e4m3_to_f32(W_scale[gid]) * s2;

    uint32_t w0, w1, w2, w3;
    uint4* out_u4 = reinterpret_cast<uint4*>(dst) + gid * 2ull;

    e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
    out_u4[0] = glimmer_pack_bf16x8(
        make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                    bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
        make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                    bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));

    e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
    out_u4[1] = glimmer_pack_bf16x8(
        make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                    bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
        make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                    bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
}

/* Fused Split-GateUp SwiGLU activation: gate_up[T, 2*I] -> act[T, I]. */
__global__ void __launch_bounds__(256) k_df2_swiglu_split(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act,
    uint32_t T, uint32_t I)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vdim = I >> 3;
    const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= vdim) return;

    const uint4* g_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<uint64_t>(t) * (2u * I));
    const uint4* u_ptr = reinterpret_cast<const uint4*>(gate_up + static_cast<uint64_t>(t) * (2u * I) + I);
    uint4*       a_ptr = reinterpret_cast<uint4*>(act + static_cast<uint64_t>(t) * I);

    const uint4 g = g_ptr[idx];
    const uint4 u = u_ptr[idx];
    a_ptr[idx] = glimmer_pack_bf16x8(
        make_float4(round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(g.x))) * bf16x2_lo_f32(u.x),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(g.x))) * bf16x2_hi_f32(u.x),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(g.y))) * bf16x2_lo_f32(u.y),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(g.y))) * bf16x2_hi_f32(u.y)),
        make_float4(round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(g.z))) * bf16x2_lo_f32(u.z),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(g.z))) * bf16x2_hi_f32(u.z),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(g.w))) * bf16x2_lo_f32(u.w),
                    round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(g.w))) * bf16x2_hi_f32(u.w)));
}

/* ============================================================================
 * 6. QK-Norm + NeoX RoPE, Context KV Ring Write, & Bidirectional Block Attention
 * ============================================================================ */

/* Fused split(QKV) + per-head Qwen3 q_norm/k_norm (w, eps=1e-5) + half-split NeoX RoPE (D=128).
 * Grid: dim3(block_size, q_heads + 2 * kv_heads, B), Block: 64 threads (1 half-head per thread). */
__global__ void __launch_bounds__(64) k_df2_split_qkv_qknorm_rope_d128(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    const double* __restrict__ inv_freq_f64,
    const int64_t* __restrict__ prefix_lens,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads, float eps)
{
    constexpr uint32_t D    = 128u;
    constexpr uint32_t HALF = 64u;

    const uint32_t tok_in_blk = blockIdx.x;
    const uint32_t h_slot     = blockIdx.y;
    const uint32_t b          = blockIdx.z;
    const uint32_t i          = threadIdx.x; /* 0..63 */
    const uint32_t warp       = i >> 5;
    const uint32_t lane       = i & 31u;

    const uint32_t q_dim   = q_heads * D;
    const uint32_t kv_dim  = kv_heads * D;
    const uint32_t qkv_dim = q_dim + 2u * kv_dim;
    const uint32_t row     = b * block_size + tok_in_blk;
    const __nv_bfloat16* row_in = qkv + static_cast<uint64_t>(row) * qkv_dim;

    /* V path: direct copy (no norm, no RoPE) */
    if (h_slot >= q_heads + kv_heads) {
        const uint32_t vh = h_slot - q_heads - kv_heads;
        if (vh >= kv_heads) return;
        const __nv_bfloat16* src = row_in + q_dim + kv_dim + static_cast<uint64_t>(vh) * D;
        __nv_bfloat16*       dst = v_out  + static_cast<uint64_t>(row) * kv_dim + static_cast<uint64_t>(vh) * D;
        dst[i]        = src[i];
        dst[i + HALF] = src[i + HALF];
        return;
    }

    const __nv_bfloat16* src = nullptr;
    __nv_bfloat16*       dst = nullptr;
    const __nv_bfloat16* nw  = nullptr;

    if (h_slot < q_heads) {
        src = row_in + static_cast<uint64_t>(h_slot) * D;
        dst = q_out  + static_cast<uint64_t>(row) * q_dim + static_cast<uint64_t>(h_slot) * D;
        nw  = q_norm_w;
    } else {
        const uint32_t kh = h_slot - q_heads;
        src = row_in + q_dim + static_cast<uint64_t>(kh) * D;
        dst = k_out  + static_cast<uint64_t>(row) * kv_dim + static_cast<uint64_t>(kh) * D;
        nw  = k_norm_w;
    }

    const float v0 = bf16_to_f32(src[i]);
    const float v1 = bf16_to_f32(src[i + HALF]);

    __shared__ float s_w[2];
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = round_to_bf16_f32((v0 * inv) * bf16_to_f32(nw[i]));
    const float x1 = round_to_bf16_f32((v1 * inv) * bf16_to_f32(nw[i + HALF]));

    const int64_t pos_i64 = prefix_lens[b] + static_cast<int64_t>(tok_in_blk);
    const uint32_t pos    = (pos_i64 > 0) ? static_cast<uint32_t>(pos_i64) : 0u;
    float s_val = 0.0f, c_val = 1.0f;
    glimmer_rope_sincos(pos, inv_freq_f64[i], s_val, c_val);
    const float cs = round_to_bf16_f32(c_val);
    const float sn = round_to_bf16_f32(s_val);

    dst[i]        = f32_to_bf16(x0 * cs - x1 * sn);
    dst[i + HALF] = f32_to_bf16(x0 * sn + x1 * cs);
}

/* Fused Context KV Split + k_norm + RoPE + Circular Ring Store (D=128).
 * Grid: dim3(num_rows, kv_heads), Block: 64 threads. */
__global__ void __launch_bounds__(64) k_df2_commit_ctx_kv_ring_d128(
    const __nv_bfloat16* __restrict__ ctx_kv, /* [num_rows, 2 * kv_dim] */
    const __nv_bfloat16* __restrict__ k_norm_w,
    const double* __restrict__ inv_freq_f64,
    __nv_bfloat16* __restrict__ k_ring,       /* [ring_slots, kv_dim] */
    __nv_bfloat16* __restrict__ v_ring,       /* [ring_slots, kv_dim] */
    int64_t start_pos, uint32_t num_rows,
    uint32_t kv_heads, uint32_t ring_slots, float eps)
{
    constexpr uint32_t D    = 128u;
    constexpr uint32_t HALF = 64u;

    const uint32_t r    = blockIdx.x;
    const uint32_t kh   = blockIdx.y;
    const uint32_t i    = threadIdx.x; /* 0..63 */
    const uint32_t warp = i >> 5;
    const uint32_t lane = i & 31u;
    if (r >= num_rows || kh >= kv_heads) return;

    const uint32_t kv_dim = kv_heads * D;
    const __nv_bfloat16* row_in = ctx_kv + static_cast<uint64_t>(r) * (2u * kv_dim);
    const __nv_bfloat16* k_src  = row_in + static_cast<uint64_t>(kh) * D;
    const __nv_bfloat16* v_src  = row_in + kv_dim + static_cast<uint64_t>(kh) * D;

    const int64_t  pos_i64 = start_pos + static_cast<int64_t>(r);
    const uint32_t pos     = (pos_i64 > 0) ? static_cast<uint32_t>(pos_i64) : 0u;
    const uint32_t slot    = pos % ring_slots;

    __nv_bfloat16* k_dst = k_ring + static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(kh) * D;
    __nv_bfloat16* v_dst = v_ring + static_cast<uint64_t>(slot) * kv_dim + static_cast<uint64_t>(kh) * D;

    /* Copy V directly */
    v_dst[i]        = v_src[i];
    v_dst[i + HALF] = v_src[i + HALF];

    /* k_norm + RoPE */
    const float v0 = bf16_to_f32(k_src[i]);
    const float v1 = bf16_to_f32(k_src[i + HALF]);

    __shared__ float s_w[2];
    const float wsum = warp_sum(fmaf(v0, v0, v1 * v1));
    if (lane == 0u) s_w[warp] = wsum;
    __syncthreads();
    const float inv = rsqrtf((s_w[0] + s_w[1]) * (1.0f / 128.0f) + eps);

    const float x0 = round_to_bf16_f32((v0 * inv) * bf16_to_f32(k_norm_w[i]));
    const float x1 = round_to_bf16_f32((v1 * inv) * bf16_to_f32(k_norm_w[i + HALF]));

    float s_val = 0.0f, c_val = 1.0f;
    glimmer_rope_sincos(pos, inv_freq_f64[i], s_val, c_val);
    const float cs = round_to_bf16_f32(c_val);
    const float sn = round_to_bf16_f32(s_val);

    k_dst[i]        = f32_to_bf16(x0 * cs - x1 * sn);
    k_dst[i + HALF] = f32_to_bf16(x0 * sn + x1 * cs);
}

/* Bidirectional (`is_causal = false`) or Causal (`is_causal = true`) Sliding-Window Block
 * Attention over concatenated `[context KV ring] + [draft block KV]` (D = 128, 4:1 GQA).
 * Grid: dim3(q_heads, block_size, B), Block: 128 threads (4 warps, 4 dims/lane = 128 dims/warp). */
__global__ void __launch_bounds__(128) k_df2_block_attn_d128(
    const __nv_bfloat16* __restrict__ q_blk,
    const __nv_bfloat16* __restrict__ k_blk,
    const __nv_bfloat16* __restrict__ v_blk,
    const __nv_bfloat16* __restrict__ k_ring_all, /* [max_batch * session_ring_elems] at layer offset */
    const __nv_bfloat16* __restrict__ v_ring_all,
    __nv_bfloat16* __restrict__ out,
    const uint32_t* __restrict__ slot_ids,
    const int64_t* __restrict__ prefix_lens,
    size_t session_ring_elems,
    uint32_t block_size, uint32_t q_heads, uint32_t kv_heads,
    uint32_t ring_slots, uint32_t sliding_window, bool is_causal)
{
    constexpr uint32_t D      = 128u;
    constexpr uint32_t kWarps = 4u;
    constexpr float    kInvSqrtD = 0.08838834764831843f; /* 1 / sqrt(128) */

    const uint32_t qh   = blockIdx.x;
    const uint32_t qi   = blockIdx.y;
    const uint32_t b    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const uint32_t gqa    = q_heads / kv_heads;
    const uint32_t kvh    = qh / gqa;
    const uint32_t q_dim  = q_heads * D;
    const uint32_t kv_dim = kv_heads * D;
    const uint32_t sess   = (slot_ids != nullptr) ? slot_ids[b] : b;

    const __nv_bfloat16* q_ptr  = q_blk + (static_cast<uint64_t>(b) * block_size + qi) * q_dim + static_cast<uint64_t>(qh) * D;
    const __nv_bfloat16* kb_ptr = k_blk + static_cast<uint64_t>(b) * block_size * kv_dim + static_cast<uint64_t>(kvh) * D;
    const __nv_bfloat16* vb_ptr = v_blk + static_cast<uint64_t>(b) * block_size * kv_dim + static_cast<uint64_t>(kvh) * D;
    const __nv_bfloat16* kr_ptr = k_ring_all + static_cast<size_t>(sess) * session_ring_elems + static_cast<uint64_t>(kvh) * D;
    const __nv_bfloat16* vr_ptr = v_ring_all + static_cast<size_t>(sess) * session_ring_elems + static_cast<uint64_t>(kvh) * D;

    /* Load 4 BF16s of Q per lane (32 lanes x 4 = 128 dims, 100% coalesced) */
    const uint2 qu = reinterpret_cast<const uint2*>(q_ptr)[lane];
    const float q0 = bf16x2_lo_f32(qu.x), q1 = bf16x2_hi_f32(qu.x);
    const float q2 = bf16x2_lo_f32(qu.y), q3 = bf16x2_hi_f32(qu.y);

    const int64_t prefix_len = prefix_lens[b];
    const int64_t q_pos      = prefix_len + static_cast<int64_t>(qi);

    int64_t k_min = 0;
    if (sliding_window > 0u) {
        const int64_t w_lo = q_pos - static_cast<int64_t>(sliding_window - 1u);
        if (w_lo > k_min) k_min = w_lo;
    }
    const int64_t r_lo = prefix_len - static_cast<int64_t>(ring_slots);
    if (r_lo > k_min) k_min = r_lo;

    const int64_t ctx_count = (prefix_len > k_min) ? (prefix_len - k_min) : 0;
    const int64_t blk_k     = is_causal ? static_cast<int64_t>(qi + 1u) : static_cast<int64_t>(block_size);
    const int64_t total_k   = ctx_count + blk_k;

    float m_w = -FLT_MAX;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int64_t kt = static_cast<int64_t>(warp); kt < total_k; kt += static_cast<int64_t>(kWarps)) {
        const __nv_bfloat16* k_row = nullptr;
        const __nv_bfloat16* v_row = nullptr;
        if (kt < ctx_count) {
            const uint32_t slot = static_cast<uint32_t>(k_min + kt) % ring_slots;
            k_row = kr_ptr + static_cast<uint64_t>(slot) * kv_dim;
            v_row = vr_ptr + static_cast<uint64_t>(slot) * kv_dim;
        } else {
            const uint32_t bi = static_cast<uint32_t>(kt - ctx_count);
            k_row = kb_ptr + static_cast<uint64_t>(bi) * kv_dim;
            v_row = vb_ptr + static_cast<uint64_t>(bi) * kv_dim;
        }

        const uint2 ku = reinterpret_cast<const uint2*>(k_row)[lane];
        float dot = fmaf(q0, bf16x2_lo_f32(ku.x),
                    fmaf(q1, bf16x2_hi_f32(ku.x),
                    fmaf(q2, bf16x2_lo_f32(ku.y),
                         q3 * bf16x2_hi_f32(ku.y))));
        const float score = warp_sum(dot) * kInvSqrtD;

        const uint2 vu = reinterpret_cast<const uint2*>(v_row)[lane];
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? df2_safe_expf(m_w - m_new) : 0.0f;
        const float p     = df2_safe_expf(score - m_new);

        l_w = l_w * alpha + p;
        o0  = fmaf(p, bf16x2_lo_f32(vu.x), o0 * alpha);
        o1  = fmaf(p, bf16x2_hi_f32(vu.x), o1 * alpha);
        o2  = fmaf(p, bf16x2_lo_f32(vu.y), o2 * alpha);
        o3  = fmaf(p, bf16x2_hi_f32(vu.y), o3 * alpha);
        m_w = m_new;
    }

    __shared__ float sm_m[kWarps];
    __shared__ float sm_l[kWarps];
    __shared__ float sm_o[kWarps][D];

    if (lane == 0u) {
        sm_m[warp] = m_w;
        sm_l[warp] = l_w;
    }
    const uint32_t d0 = lane << 2;
    sm_o[warp][d0 + 0u] = o0;
    sm_o[warp][d0 + 1u] = o1;
    sm_o[warp][d0 + 2u] = o2;
    sm_o[warp][d0 + 3u] = o3;
    __syncthreads();

    /* Thread tid (0..127) merges dimension tid across the 4 warps */
    float m_max = sm_m[0];
    #pragma unroll
    for (uint32_t w = 1u; w < kWarps; ++w) {
        if (sm_l[w] > 0.0f) m_max = fmaxf(m_max, sm_m[w]);
    }
    float l_tot = 0.0f;
    float o_tot = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < kWarps; ++w) {
        if (sm_l[w] > 0.0f) {
            const float sc = df2_safe_expf(sm_m[w] - m_max);
            l_tot += sm_l[w] * sc;
            o_tot += sm_o[w][tid] * sc;
        }
    }
    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    __nv_bfloat16* o_ptr = out + (static_cast<uint64_t>(b) * block_size + qi) * q_dim + static_cast<uint64_t>(qh) * D;
    o_ptr[tid] = f32_to_bf16(o_tot * inv_l);
}

/* ============================================================================
 * 7. Weight-Shared Target LM Head Top-K Unary Scoring (SM121 HMMA.16816 TC + Fallback)
 * ============================================================================ */

__device__ __forceinline__ void df2_lm_nvfp4_mma_step8(
    float& d0, float& d1, float& d2, float& d3,
    float& e0, float& e1, float& e2, float& e3,
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint2* __restrict__ sx_lo,
    const uint2* __restrict__ sx_hi,
    bool has_hi, uint32_t g_mod4, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);

    const uint32_t c0  = t * 16u + p * 2u;
    const uint32_t swz = ((c0 & 48u) >> 2) ^ g_mod4;
    const uint32_t i0  = c0 ^ swz;
    const uint32_t i1  = (c0 + 1u) ^ swz;

    const uint2 xv0 = sx_lo[i0];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
    const uint2 xv1 = sx_lo[i1];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);

    const uint2 yv0 = has_hi ? sx_hi[i0] : make_uint2(0u, 0u);
    mma_m16n8k16_bf16_f32(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, yv0.x, yv0.y);
    const uint2 yv1 = has_hi ? sx_hi[i1] : make_uint2(0u, 0u);
    mma_m16n8k16_bf16_f32(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, yv1.x, yv1.y);
}

/* High-SOL Single-Pass SM121 HMMA.16816 W4A16_NVFP4 Target lm_head Top-K (H % 256 == 0, num_pred <= 15).
 * Reads 756 MB NVFP4 lm_head ONCE via 256-bit LDG.256, dequantizes ONCE across all 15 draft slots,
 * runs Tensor Core HMMA.16816 (3 CTAs/SM = 384 thr/SM on GB10, STACK:0 LOCAL:0). */
template <uint32_t MAX_TOPK>
__global__ void __launch_bounds__(128, 3) k_df2_lm_head_topk_nvfp4_tc(
    const __nv_bfloat16* __restrict__ pred_h,   /* [num_pred, H] */
    const uint8_t* __restrict__ W_packed,       /* [V, H/2] */
    const uint8_t* __restrict__ W_scale,        /* [V, H/16] */
    float scale2,
    const float* __restrict__ row_scale2,
    uint32_t num_pred, uint32_t V, uint32_t H, uint32_t top_k,
    float* __restrict__ stage_vals,             /* [num_pred, gridDim.x, top_k] */
    int32_t* __restrict__ stage_ids)
{
    __shared__ union {
        uint2 s_x[4][GLIMMER_DFLASH2_MAX_DRAFT][64]; /* 30,720 B, bank-conflict-free swizzle */
        float s_red[4][16][16];                      /*  4,096 B */
    } sm;
    __shared__ float   sm_tk_val[GLIMMER_DFLASH2_MAX_DRAFT][MAX_TOPK];
    __shared__ int32_t sm_tk_id[GLIMMER_DFLASH2_MAX_DRAFT][MAX_TOPK];

    const uint32_t cta  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t i = tid; i < num_pred * top_k; i += blockDim.x) {
        const uint32_t s = i / top_k;
        const uint32_t k = i % top_k;
        sm_tk_val[s][k] = -FLT_MAX;
        sm_tk_id[s][k]  = 0x7FFFFFFF;
    }
    __syncthreads();

    const uint64_t rb        = static_cast<uint64_t>(H >> 1);
    const uint64_t J         = static_cast<uint64_t>(H >> 4);
    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint32_t v_per_cta = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t v_begin   = cta * v_per_cta;
    const uint32_t v_end     = min(V, v_begin + v_per_cta);

    const uint32_t c_wr       = lane << 1;
    const uint32_t c_swz_base = (c_wr & 48u) >> 2;
    const uint32_t g_mod4     = g & 3u;
    const bool     has_hi     = (g < 7u);
    const uint2*   sx_lo      = sm.s_x[kw][g];
    const uint2*   sx_hi      = has_hi ? sm.s_x[kw][8u + g] : sm.s_x[kw][0];

    for (uint32_t v_base = v_begin; v_base < v_end; v_base += 16u) {
        const uint32_t r0       = v_base + g;
        const uint32_t r1       = r0 + 8u;
        const bool     valid_r0 = (r0 < v_end);
        const bool     valid_r1 = (r1 < v_end);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

        for (uint32_t k0 = kw * 256u; k0 < H; k0 += 1024u) {
            const uint32_t k_lane = k0 + t * 64u;
            uint4 q0a{}, q0b{}, q1a{}, q1b{};
            uint32_t s0_u32 = 0u, s1_u32 = 0u;
            if (valid_r0) {
                ld_evict_first_256b_u8(W_packed + static_cast<uint64_t>(r0) * rb + (k_lane >> 1), l2_pol, q0a, q0b);
                s0_u32 = ld_evict_first_u32(W_scale + static_cast<uint64_t>(r0) * J + (k_lane >> 4), l2_pol);
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(W_packed + static_cast<uint64_t>(r1) * rb + (k_lane >> 1), l2_pol, q1a, q1b);
                s1_u32 = ld_evict_first_u32(W_scale + static_cast<uint64_t>(r1) * J + (k_lane >> 4), l2_pol);
            }

            #pragma unroll 3
            for (uint32_t tok = 0u; tok < GLIMMER_DFLASH2_MAX_DRAFT; ++tok) {
                const uint32_t swz = c_swz_base ^ (tok & 3u);
                const uint4 xv = (tok < num_pred)
                    ? reinterpret_cast<const uint4*>(pred_h + static_cast<uint64_t>(tok) * H + k0)[lane]
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][c_wr ^ swz]        = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][(c_wr + 1u) ^ swz] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();

            uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
            e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
            e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);

            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0a.x, q1a.x, s0a, s1a, sx_lo, sx_hi, has_hi, g_mod4, t, 0u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0a.y, q1a.y, s0a, s1a, sx_lo, sx_hi, has_hi, g_mod4, t, 1u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0a.z, q1a.z, s0b, s1b, sx_lo, sx_hi, has_hi, g_mod4, t, 2u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0a.w, q1a.w, s0b, s1b, sx_lo, sx_hi, has_hi, g_mod4, t, 3u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0b.x, q1b.x, s0c, s1c, sx_lo, sx_hi, has_hi, g_mod4, t, 4u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0b.y, q1b.y, s0c, s1c, sx_lo, sx_hi, has_hi, g_mod4, t, 5u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0b.z, q1b.z, s0d, s1d, sx_lo, sx_hi, has_hi, g_mod4, t, 6u);
            df2_lm_nvfp4_mma_step8(d0, d1, d2, d3, e0, e1, e2, e3, q0b.w, q1b.w, s0d, s1d, sx_lo, sx_hi, has_hi, g_mod4, t, 7u);
            __syncwarp();
        }
        __syncthreads();

        sm.s_red[kw][g][2u * t]                = d0;
        sm.s_red[kw][g][2u * t + 1u]           = d1;
        sm.s_red[kw][g + 8u][2u * t]           = d2;
        sm.s_red[kw][g + 8u][2u * t + 1u]      = d3;
        sm.s_red[kw][g][8u + 2u * t]           = e0;
        sm.s_red[kw][g][8u + 2u * t + 1u]      = e1;
        sm.s_red[kw][g + 8u][8u + 2u * t]      = e2;
        sm.s_red[kw][g + 8u][8u + 2u * t + 1u] = e3;
        __syncthreads();

        const uint32_t r_loc = tid >> 3;
        const uint32_t tok0  = tid & 7u;
        const uint32_t v     = v_base + r_loc;
        if (v < v_end) {
            const float s2 = (row_scale2 != nullptr) ? row_scale2[v] : scale2;
            sm.s_red[0][r_loc][tok0] = (sm.s_red[0][r_loc][tok0] + sm.s_red[1][r_loc][tok0] +
                                        sm.s_red[2][r_loc][tok0] + sm.s_red[3][r_loc][tok0]) * s2;
            const uint32_t tok1 = tok0 + 8u;
            if (tok1 < num_pred) {
                sm.s_red[0][r_loc][tok1] = (sm.s_red[0][r_loc][tok1] + sm.s_red[1][r_loc][tok1] +
                                            sm.s_red[2][r_loc][tok1] + sm.s_red[3][r_loc][tok1]) * s2;
            }
        }
        __syncthreads();

        if (tid < num_pred) {
            const uint32_t s    = tid;
            const uint32_t last = top_k - 1u;
            float   kth_v  = sm_tk_val[s][last];
            int32_t kth_id = sm_tk_id[s][last];
            for (uint32_t r_i = 0u; r_i < 16u; ++r_i) {
                const uint32_t rv = v_base + r_i;
                if (rv >= v_end) break;
                const int32_t id  = static_cast<int32_t>(rv);
                const float   val = sm.s_red[0][r_i][s];
                if (val > kth_v || (val == kth_v && id < kth_id)) {
                    int pos = static_cast<int>(last);
                    while (pos > 0 && (val > sm_tk_val[s][pos - 1] ||
                                       (val == sm_tk_val[s][pos - 1] && id < sm_tk_id[s][pos - 1]))) {
                        sm_tk_val[s][pos] = sm_tk_val[s][pos - 1];
                        sm_tk_id[s][pos]  = sm_tk_id[s][pos - 1];
                        --pos;
                    }
                    sm_tk_val[s][pos] = val;
                    sm_tk_id[s][pos]  = id;
                    kth_v  = sm_tk_val[s][last];
                    kth_id = sm_tk_id[s][last];
                }
            }
        }
        __syncthreads();
    }

    for (uint32_t i = tid; i < num_pred * top_k; i += blockDim.x) {
        const uint32_t s   = i / top_k;
        const uint32_t k   = i % top_k;
        const uint64_t out = (static_cast<uint64_t>(s) * gridDim.x + cta) * top_k + k;
        stage_vals[out] = sm_tk_val[s][k];
        stage_ids[out]  = sm_tk_id[s][k];
    }
}

/* High-SOL Single-Pass SM121 HMMA.16816 BF16 Target lm_head Top-K (H % 256 == 0, num_pred <= 15). */
template <uint32_t MAX_TOPK>
__global__ void __launch_bounds__(128) k_df2_lm_head_topk_bf16_tc(
    const __nv_bfloat16* __restrict__ pred_h,
    const __nv_bfloat16* __restrict__ W,
    uint32_t num_pred, uint32_t V, uint32_t H, uint32_t top_k,
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids)
{
    __shared__ union {
        uint2 s_x[4][16][17];   /* 8,704 B */
        float s_red[4][16][16]; /* 4,096 B */
    } sm;
    __shared__ float   sm_tk_val[GLIMMER_DFLASH2_MAX_DRAFT][MAX_TOPK];
    __shared__ int32_t sm_tk_id[GLIMMER_DFLASH2_MAX_DRAFT][MAX_TOPK];

    const uint32_t cta  = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    for (uint32_t i = tid; i < num_pred * top_k; i += blockDim.x) {
        const uint32_t s = i / top_k;
        const uint32_t k = i % top_k;
        sm_tk_val[s][k] = -FLT_MAX;
        sm_tk_id[s][k]  = 0x7FFFFFFF;
    }
    __syncthreads();

    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint32_t v_per_cta = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t v_begin   = cta * v_per_cta;
    const uint32_t v_end     = min(V, v_begin + v_per_cta);
    const uint32_t lx_tok    = lane >> 3;
    const uint32_t lx_v      = lane & 7u;

    for (uint32_t v_base = v_begin; v_base < v_end; v_base += 16u) {
        const uint32_t r0       = v_base + g;
        const uint32_t r1       = r0 + 8u;
        const bool     valid_r0 = (r0 < v_end);
        const bool     valid_r1 = (r1 < v_end);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

        for (uint32_t k0 = kw * 64u; k0 < H; k0 += 256u) {
            const uint32_t k_lane = k0 + t * 16u;
            uint4 w0a{}, w0b{}, w1a{}, w1b{};
            if (valid_r0) ld_evict_first_256b_u8(W + static_cast<uint64_t>(r0) * H + k_lane, l2_pol, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(W + static_cast<uint64_t>(r1) * H + k_lane, l2_pol, w1a, w1b);

            #pragma unroll
            for (uint32_t tb = 0u; tb < 16u; tb += 4u) {
                const uint32_t tok = tb + lx_tok;
                const uint4 xv = (tok < num_pred)
                    ? reinterpret_cast<const uint4*>(pred_h + static_cast<uint64_t>(tok) * H + k0)[lx_v]
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][lx_v * 2u + 0u] = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][lx_v * 2u + 1u] = make_uint2(xv.z, xv.w);
            }
            __syncwarp();

            const uint32_t cb = t * 4u;
            const uint2 x0 = sm.s_x[kw][g][cb + 0u];
            const uint2 x1 = sm.s_x[kw][g][cb + 1u];
            const uint2 x2 = sm.s_x[kw][g][cb + 2u];
            const uint2 x3 = sm.s_x[kw][g][cb + 3u];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, x0.x, x0.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, x1.x, x1.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, x2.x, x2.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, x3.x, x3.y);

            const uint2 y0 = sm.s_x[kw][8u + g][cb + 0u];
            const uint2 y1 = sm.s_x[kw][8u + g][cb + 1u];
            const uint2 y2 = sm.s_x[kw][8u + g][cb + 2u];
            const uint2 y3 = sm.s_x[kw][8u + g][cb + 3u];
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0a.x, w1a.x, w0a.y, w1a.y, y0.x, y0.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0a.z, w1a.z, w0a.w, w1a.w, y1.x, y1.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0b.x, w1b.x, w0b.y, w1b.y, y2.x, y2.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0b.z, w1b.z, w0b.w, w1b.w, y3.x, y3.y);
            __syncwarp();
        }
        __syncthreads();

        sm.s_red[kw][g][2u * t]                = d0;
        sm.s_red[kw][g][2u * t + 1u]           = d1;
        sm.s_red[kw][g + 8u][2u * t]           = d2;
        sm.s_red[kw][g + 8u][2u * t + 1u]      = d3;
        sm.s_red[kw][g][8u + 2u * t]           = e0;
        sm.s_red[kw][g][8u + 2u * t + 1u]      = e1;
        sm.s_red[kw][g + 8u][8u + 2u * t]      = e2;
        sm.s_red[kw][g + 8u][8u + 2u * t + 1u] = e3;
        __syncthreads();

        const uint32_t r_loc = tid >> 3;
        const uint32_t tok0  = tid & 7u;
        const uint32_t v     = v_base + r_loc;
        if (v < v_end) {
            sm.s_red[0][r_loc][tok0] = sm.s_red[0][r_loc][tok0] + sm.s_red[1][r_loc][tok0] +
                                       sm.s_red[2][r_loc][tok0] + sm.s_red[3][r_loc][tok0];
            const uint32_t tok1 = tok0 + 8u;
            if (tok1 < num_pred) {
                sm.s_red[0][r_loc][tok1] = sm.s_red[0][r_loc][tok1] + sm.s_red[1][r_loc][tok1] +
                                           sm.s_red[2][r_loc][tok1] + sm.s_red[3][r_loc][tok1];
            }
        }
        __syncthreads();

        if (tid < num_pred) {
            const uint32_t s    = tid;
            const uint32_t last = top_k - 1u;
            float   kth_v  = sm_tk_val[s][last];
            int32_t kth_id = sm_tk_id[s][last];
            for (uint32_t r_i = 0u; r_i < 16u; ++r_i) {
                const uint32_t rv = v_base + r_i;
                if (rv >= v_end) break;
                const int32_t id  = static_cast<int32_t>(rv);
                const float   val = sm.s_red[0][r_i][s];
                if (val > kth_v || (val == kth_v && id < kth_id)) {
                    int pos = static_cast<int>(last);
                    while (pos > 0 && (val > sm_tk_val[s][pos - 1] ||
                                       (val == sm_tk_val[s][pos - 1] && id < sm_tk_id[s][pos - 1]))) {
                        sm_tk_val[s][pos] = sm_tk_val[s][pos - 1];
                        sm_tk_id[s][pos]  = sm_tk_id[s][pos - 1];
                        --pos;
                    }
                    sm_tk_val[s][pos] = val;
                    sm_tk_id[s][pos]  = id;
                    kth_v  = sm_tk_val[s][last];
                    kth_id = sm_tk_id[s][last];
                }
            }
        }
        __syncthreads();
    }

    for (uint32_t i = tid; i < num_pred * top_k; i += blockDim.x) {
        const uint32_t s   = i / top_k;
        const uint32_t k   = i % top_k;
        const uint64_t out = (static_cast<uint64_t>(s) * gridDim.x + cta) * top_k + k;
        stage_vals[out] = sm_tk_val[s][k];
        stage_ids[out]  = sm_tk_id[s][k];
    }
}

/* Low-register 5-slot-tiled fallback NVFP4 target lm_head Top-K (for non-256-aligned synthetic H). */
__global__ void __launch_bounds__(256) k_df2_lm_head_topk_nvfp4_fallback(
    const __nv_bfloat16* __restrict__ pred_h,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    uint32_t num_pred, uint32_t V, uint32_t H, uint32_t top_k,
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids)
{
    constexpr uint32_t kTile = 5u;
    const uint32_t cta     = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    __shared__ float   sm_tk_val[kTile][GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_tk_id[kTile][GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ float   sm_wval[8][kTile];
    __shared__ int32_t sm_wid[8];

    const uint32_t n_blk16   = H >> 4;
    const uint32_t v_per_cta = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t v_begin   = cta * v_per_cta;
    const uint32_t v_end     = min(V, v_begin + v_per_cta);

    for (uint32_t s0 = 0u; s0 < num_pred; s0 += kTile) {
        const uint32_t ns = min(kTile, num_pred - s0);
        for (uint32_t i = tid; i < ns * top_k; i += blockDim.x) {
            const uint32_t s = i / top_k;
            const uint32_t k = i % top_k;
            sm_tk_val[s][k] = -FLT_MAX;
            sm_tk_id[s][k]  = 0x7FFFFFFF;
        }
        __syncthreads();

        for (uint32_t v_base = v_begin; v_base < v_end; v_base += 8u) {
            const uint32_t v = v_base + warp_id;
            if (v < v_end) {
                const uint8_t* w_row = W_packed + static_cast<uint64_t>(v) * (H >> 1);
                const uint8_t* s_row = W_scale  + static_cast<uint64_t>(v) * n_blk16;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;

                for (uint32_t b = lane; b < n_blk16; b += 32u) {
                    const float sc = e4m3_to_f32(s_row[b]);
                    const uint8_t* wb = w_row + static_cast<uint64_t>(b) * 8u;
                    const uint32_t k0 = b << 4;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f, d4 = 0.0f;
                    #pragma unroll
                    for (uint32_t j = 0u; j < 8u; ++j) {
                        const float2 w2 = fp4x2_to_f32x2(wb[j]);
                        const uint32_t c0 = k0 + j * 2u;
                        d0 = fmaf(w2.x, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 0u) * H + c0]), d0);
                        d0 = fmaf(w2.y, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 0u) * H + c0 + 1u]), d0);
                        if (ns > 1u) {
                            d1 = fmaf(w2.x, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 1u) * H + c0]), d1);
                            d1 = fmaf(w2.y, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 1u) * H + c0 + 1u]), d1);
                        }
                        if (ns > 2u) {
                            d2 = fmaf(w2.x, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 2u) * H + c0]), d2);
                            d2 = fmaf(w2.y, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 2u) * H + c0 + 1u]), d2);
                        }
                        if (ns > 3u) {
                            d3 = fmaf(w2.x, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 3u) * H + c0]), d3);
                            d3 = fmaf(w2.y, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 3u) * H + c0 + 1u]), d3);
                        }
                        if (ns > 4u) {
                            d4 = fmaf(w2.x, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 4u) * H + c0]), d4);
                            d4 = fmaf(w2.y, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 4u) * H + c0 + 1u]), d4);
                        }
                    }
                    a0 = fmaf(d0, sc, a0);
                    if (ns > 1u) a1 = fmaf(d1, sc, a1);
                    if (ns > 2u) a2 = fmaf(d2, sc, a2);
                    if (ns > 3u) a3 = fmaf(d3, sc, a3);
                    if (ns > 4u) a4 = fmaf(d4, sc, a4);
                }

                const float s2 = (row_scale2 != nullptr) ? row_scale2[v] : scale2;
                a0 = warp_sum(a0) * s2;
                a1 = warp_sum(a1) * s2;
                a2 = warp_sum(a2) * s2;
                a3 = warp_sum(a3) * s2;
                a4 = warp_sum(a4) * s2;
                if (lane == 0u) {
                    sm_wval[warp_id][0] = a0; sm_wval[warp_id][1] = a1;
                    sm_wval[warp_id][2] = a2; sm_wval[warp_id][3] = a3;
                    sm_wval[warp_id][4] = a4;
                    sm_wid[warp_id]     = static_cast<int32_t>(v);
                }
            } else if (lane == 0u) {
                sm_wid[warp_id] = 0x7FFFFFFF;
                #pragma unroll
                for (uint32_t m = 0u; m < kTile; ++m) sm_wval[warp_id][m] = -FLT_MAX;
            }
            __syncthreads();

            if (tid < ns) {
                const uint32_t s    = tid;
                const uint32_t last = top_k - 1u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const int32_t id = sm_wid[w];
                    if (id == 0x7FFFFFFF) continue;
                    const float val = sm_wval[w][s];
                    if (val > sm_tk_val[s][last] || (val == sm_tk_val[s][last] && id < sm_tk_id[s][last])) {
                        int pos = static_cast<int>(last);
                        while (pos > 0 && (val > sm_tk_val[s][pos - 1] ||
                                           (val == sm_tk_val[s][pos - 1] && id < sm_tk_id[s][pos - 1]))) {
                            sm_tk_val[s][pos] = sm_tk_val[s][pos - 1];
                            sm_tk_id[s][pos]  = sm_tk_id[s][pos - 1];
                            --pos;
                        }
                        sm_tk_val[s][pos] = val;
                        sm_tk_id[s][pos]  = id;
                    }
                }
            }
            __syncthreads();
        }

        for (uint32_t i = tid; i < ns * top_k; i += blockDim.x) {
            const uint32_t s   = i / top_k;
            const uint32_t k   = i % top_k;
            const uint64_t out = (static_cast<uint64_t>(s0 + s) * gridDim.x + cta) * top_k + k;
            stage_vals[out] = sm_tk_val[s][k];
            stage_ids[out]  = sm_tk_id[s][k];
        }
        __syncthreads();
    }
}

/* Low-register 5-slot-tiled fallback BF16 target lm_head Top-K (for non-256-aligned synthetic H). */
__global__ void __launch_bounds__(256) k_df2_lm_head_topk_bf16_fallback(
    const __nv_bfloat16* __restrict__ pred_h,
    const __nv_bfloat16* __restrict__ W,
    uint32_t num_pred, uint32_t V, uint32_t H, uint32_t top_k,
    float* __restrict__ stage_vals,
    int32_t* __restrict__ stage_ids)
{
    constexpr uint32_t kTile = 5u;
    const uint32_t cta     = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    __shared__ float   sm_tk_val[kTile][GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_tk_id[kTile][GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ float   sm_wval[8][kTile];
    __shared__ int32_t sm_wid[8];

    const uint32_t v_per_cta = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t v_begin   = cta * v_per_cta;
    const uint32_t v_end     = min(V, v_begin + v_per_cta);

    for (uint32_t s0 = 0u; s0 < num_pred; s0 += kTile) {
        const uint32_t ns = min(kTile, num_pred - s0);
        for (uint32_t i = tid; i < ns * top_k; i += blockDim.x) {
            const uint32_t s = i / top_k;
            const uint32_t k = i % top_k;
            sm_tk_val[s][k] = -FLT_MAX;
            sm_tk_id[s][k]  = 0x7FFFFFFF;
        }
        __syncthreads();

        for (uint32_t v_base = v_begin; v_base < v_end; v_base += 8u) {
            const uint32_t v = v_base + warp_id;
            if (v < v_end) {
                const __nv_bfloat16* w_row = W + static_cast<uint64_t>(v) * H;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
                for (uint32_t c = lane; c < H; c += 32u) {
                    const float wv = bf16_to_f32(w_row[c]);
                    a0 = fmaf(wv, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 0u) * H + c]), a0);
                    if (ns > 1u) a1 = fmaf(wv, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 1u) * H + c]), a1);
                    if (ns > 2u) a2 = fmaf(wv, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 2u) * H + c]), a2);
                    if (ns > 3u) a3 = fmaf(wv, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 3u) * H + c]), a3);
                    if (ns > 4u) a4 = fmaf(wv, bf16_to_f32(pred_h[static_cast<uint64_t>(s0 + 4u) * H + c]), a4);
                }
                a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2);
                a3 = warp_sum(a3); a4 = warp_sum(a4);
                if (lane == 0u) {
                    sm_wval[warp_id][0] = a0; sm_wval[warp_id][1] = a1;
                    sm_wval[warp_id][2] = a2; sm_wval[warp_id][3] = a3;
                    sm_wval[warp_id][4] = a4;
                    sm_wid[warp_id]     = static_cast<int32_t>(v);
                }
            } else if (lane == 0u) {
                sm_wid[warp_id] = 0x7FFFFFFF;
                #pragma unroll
                for (uint32_t m = 0u; m < kTile; ++m) sm_wval[warp_id][m] = -FLT_MAX;
            }
            __syncthreads();

            if (tid < ns) {
                const uint32_t s    = tid;
                const uint32_t last = top_k - 1u;
                for (uint32_t w = 0u; w < 8u; ++w) {
                    const int32_t id = sm_wid[w];
                    if (id == 0x7FFFFFFF) continue;
                    const float val = sm_wval[w][s];
                    if (val > sm_tk_val[s][last] || (val == sm_tk_val[s][last] && id < sm_tk_id[s][last])) {
                        int pos = static_cast<int>(last);
                        while (pos > 0 && (val > sm_tk_val[s][pos - 1] ||
                                           (val == sm_tk_val[s][pos - 1] && id < sm_tk_id[s][pos - 1]))) {
                            sm_tk_val[s][pos] = sm_tk_val[s][pos - 1];
                            sm_tk_id[s][pos]  = sm_tk_id[s][pos - 1];
                            --pos;
                        }
                        sm_tk_val[s][pos] = val;
                        sm_tk_id[s][pos]  = id;
                    }
                }
            }
            __syncthreads();
        }

        for (uint32_t i = tid; i < ns * top_k; i += blockDim.x) {
            const uint32_t s   = i / top_k;
            const uint32_t k   = i % top_k;
            const uint64_t out = (static_cast<uint64_t>(s0 + s) * gridDim.x + cta) * top_k + k;
            stage_vals[out] = sm_tk_val[s][k];
            stage_ids[out]  = sm_tk_id[s][k];
        }
        __syncthreads();
    }
}

/* Global Top-K stage merge + target `output_multiplier` + `final_logit_softcapping` (ZERO CALL.REL).
 * Grid: num_pred, Block: 256 threads. */
__global__ void __launch_bounds__(256) k_df2_topk_merge(
    const float* __restrict__ stage_vals,   /* [num_pred, num_chunks * top_k] */
    const int32_t* __restrict__ stage_ids,
    uint32_t num_chunks, uint32_t top_k,
    float output_multiplier, float softcap,
    int32_t* __restrict__ cand_ids_out,     /* [num_pred, top_k] */
    float* __restrict__ unary_logits_out)
{
    const uint32_t row   = blockIdx.x;
    const uint32_t tid   = threadIdx.x;
    const uint32_t total = num_chunks * top_k;
    const uint64_t base  = static_cast<uint64_t>(row) * total;

    __shared__ float   sm_v[8];
    __shared__ int32_t sm_i[8];
    __shared__ float   sm_out_v[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_out_i[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ float   sm_prev_v;
    __shared__ int32_t sm_prev_i;

    if (tid == 0u) {
        sm_prev_v = FLT_MAX;
        sm_prev_i = -1;
    }
    __syncthreads();

    /* Exact iterative parallel argmax for K <= 32 over `total` = 2048 candidates (ZERO LOCAL spills) */
    for (uint32_t k = 0u; k < top_k; ++k) {
        const float   pv = sm_prev_v;
        const int32_t pi = sm_prev_i;
        float   bv = -FLT_MAX;
        int32_t bi = 0x7FFFFFFF;

        for (uint32_t j = tid; j < total; j += blockDim.x) {
            const int32_t id = stage_ids[base + j];
            if (id == 0x7FFFFFFF) continue;
            const float v = stage_vals[base + j];
            if (!isfinite(v)) continue;
            if (k > 0u) {
                if (v > pv || (v == pv && id <= pi)) continue;
            }
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if ((tid & 31u) == 0u) {
            sm_v[tid >> 5] = bv;
            sm_i[tid >> 5] = bi;
        }
        __syncthreads();

        if (tid == 0u) {
            float   mv = sm_v[0];
            int32_t mi = sm_i[0];
            #pragma unroll
            for (uint32_t w = 1u; w < 8u; ++w) {
                if (sm_v[w] > mv || (sm_v[w] == mv && sm_i[w] < mi)) {
                    mv = sm_v[w];
                    mi = sm_i[w];
                }
            }
            sm_out_v[k] = mv;
            sm_out_i[k] = mi;
            sm_prev_v   = mv;
            sm_prev_i   = mi;
        }
        __syncthreads();
    }

    if (tid < top_k) {
        float v = sm_out_v[tid] * output_multiplier;
        if (softcap > 0.0f) {
            v = softcap * glimmer_tanh_f32(v * fast_rcp_f32(softcap));
        }
        const uint64_t out_idx = static_cast<uint64_t>(row) * top_k + tid;
        cand_ids_out[out_idx]     = sm_out_i[tid];
        unary_logits_out[out_idx] = v;
    }
}

/* ============================================================================
 * 8. Rank-256 Bilinear `candidate_selector` Sequential Walk (Greedy & Leviathan)
 * ============================================================================ */

/* Grid: dim3(B), Block: 512 threads (16 warps = 1 warp per top-16 candidate). */
__global__ void __launch_bounds__(512) k_df2_selector_walk(
    const int32_t* __restrict__ cand_ids,          /* [B * num_draft, top_k] */
    const float* __restrict__ unary_logits,        /* [B * num_draft, top_k] */
    const __nv_bfloat16* __restrict__ h_sel,       /* [B * num_draft, rank] */
    const __nv_bfloat16* __restrict__ pred_cb,     /* [V, rank] */
    const __nv_bfloat16* __restrict__ succ_cb,     /* [V, rank] */
    const int32_t* __restrict__ anchor_tokens,     /* [B] */
    const GlimmerSamplingParams* __restrict__ d_sampling, /* [B] or nullptr (greedy) */
    const uint32_t* __restrict__ d_seen_masks,     /* [max_batch, mask_words] or nullptr */
    const uint32_t* __restrict__ d_slot_ids,       /* [B] or nullptr */
    uint32_t mask_words,
    uint32_t num_draft, uint32_t top_k, uint32_t rank, uint32_t V,
    int32_t* __restrict__ out_draft_tokens,        /* [B * num_draft] */
    float* __restrict__ out_draft_probs,           /* [B * num_draft] */
    GlimmerDFlash2DraftDist* __restrict__ out_dists) /* [B * num_draft] */
{
    const uint32_t b      = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nwarps = blockDim.x >> 5;

    __shared__ float   sm_ph[GLIMMER_DFLASH2_MAX_RANK];
    __shared__ float   sm_scores[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ float   sm_s[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_id[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ float   sm_w[GLIMMER_DFLASH2_MAX_TOPK];
    __shared__ int32_t sm_prev_drafts[GLIMMER_DFLASH2_MAX_BLOCK];
    __shared__ int32_t sm_pred_tok;

    GlimmerSamplingParams sp{};
    if (d_sampling != nullptr) sp = d_sampling[b];
    const bool is_greedy = df2_sampling_is_greedy(sp);
    const uint32_t sess  = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    const uint32_t* seen_mask = (d_seen_masks != nullptr && mask_words > 0u)
                                    ? (d_seen_masks + static_cast<size_t>(sess) * mask_words)
                                    : nullptr;
    const bool use_pres = isfinite(sp.presence_penalty) && (sp.presence_penalty != 0.0f);

    if (tid == 0u) {
        sm_pred_tok = anchor_tokens[b];
    }
    __syncthreads();

    for (uint32_t slot = 0u; slot < num_draft; ++slot) {
        const uint32_t global_slot = b * num_draft + slot;
        const int32_t  pred_tok    = sm_pred_tok;
        const uint32_t safe_pred   = (pred_tok >= 0 && static_cast<uint32_t>(pred_tok) < V)
                                         ? static_cast<uint32_t>(pred_tok)
                                         : 0u;
        const uint64_t h_off       = static_cast<uint64_t>(global_slot) * rank;
        const uint64_t p_off       = static_cast<uint64_t>(safe_pred) * rank;

        if (rank == 256u) {
            if (tid < 32u) {
                const uint4 pv = *reinterpret_cast<const uint4*>(pred_cb + p_off + (tid << 3));
                const uint4 hv = *reinterpret_cast<const uint4*>(h_sel   + h_off + (tid << 3));
                const uint32_t r0 = tid << 3;
                sm_ph[r0 + 0u] = bf16x2_lo_f32(pv.x) * bf16x2_lo_f32(hv.x);
                sm_ph[r0 + 1u] = bf16x2_hi_f32(pv.x) * bf16x2_hi_f32(hv.x);
                sm_ph[r0 + 2u] = bf16x2_lo_f32(pv.y) * bf16x2_lo_f32(hv.y);
                sm_ph[r0 + 3u] = bf16x2_hi_f32(pv.y) * bf16x2_hi_f32(hv.y);
                sm_ph[r0 + 4u] = bf16x2_lo_f32(pv.z) * bf16x2_lo_f32(hv.z);
                sm_ph[r0 + 5u] = bf16x2_hi_f32(pv.z) * bf16x2_hi_f32(hv.z);
                sm_ph[r0 + 6u] = bf16x2_lo_f32(pv.w) * bf16x2_lo_f32(hv.w);
                sm_ph[r0 + 7u] = bf16x2_hi_f32(pv.w) * bf16x2_hi_f32(hv.w);
            }
            __syncthreads();

            const float4 ph0 = *reinterpret_cast<const float4*>(sm_ph + (lane << 3));
            const float4 ph1 = *reinterpret_cast<const float4*>(sm_ph + (lane << 3) + 4u);
            const uint64_t c_base = static_cast<uint64_t>(global_slot) * top_k;

            for (uint32_t c = warp; c < top_k; c += nwarps) {
                const int32_t ctok = cand_ids[c_base + c];
                if (ctok >= 0 && static_cast<uint32_t>(ctok) < V) {
                    const uint4 sv = *reinterpret_cast<const uint4*>(
                        succ_cb + static_cast<uint64_t>(static_cast<uint32_t>(ctok)) * 256u + (lane << 3));
                    float acc = fmaf(ph0.x, bf16x2_lo_f32(sv.x),
                                fmaf(ph0.y, bf16x2_hi_f32(sv.x),
                                fmaf(ph0.z, bf16x2_lo_f32(sv.y),
                                fmaf(ph0.w, bf16x2_hi_f32(sv.y),
                                fmaf(ph1.x, bf16x2_lo_f32(sv.z),
                                fmaf(ph1.y, bf16x2_hi_f32(sv.z),
                                fmaf(ph1.z, bf16x2_lo_f32(sv.w),
                                     ph1.w * bf16x2_hi_f32(sv.w))))))));
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
                } else if (lane == 0u) {
                    sm_scores[c] = -FLT_MAX;
                }
            }
        } else {
            for (uint32_t r = tid; r < rank; r += blockDim.x) {
                sm_ph[r] = bf16_to_f32(pred_cb[p_off + r]) * bf16_to_f32(h_sel[h_off + r]);
            }
            __syncthreads();

            const uint64_t c_base = static_cast<uint64_t>(global_slot) * top_k;
            for (uint32_t c = warp; c < top_k; c += nwarps) {
                const int32_t ctok = cand_ids[c_base + c];
                if (ctok >= 0 && static_cast<uint32_t>(ctok) < V) {
                    const uint64_t s_off = static_cast<uint64_t>(static_cast<uint32_t>(ctok)) * rank;
                    float acc = 0.0f;
                    for (uint32_t r = lane; r < rank; r += 32u) {
                        acc = fmaf(sm_ph[r], bf16_to_f32(succ_cb[s_off + r]), acc);
                    }
                    const float dot = warp_sum(acc);
                    if (lane == 0u) sm_scores[c] = unary_logits[c_base + c] + dot;
                } else if (lane == 0u) {
                    sm_scores[c] = -FLT_MAX;
                }
            }
        }
        __syncthreads();

        if (tid == 0u) {
            const uint64_t c_base = static_cast<uint64_t>(global_slot) * top_k;
            const uint32_t lim_c  = (top_k <= GLIMMER_DFLASH2_MAX_TOPK) ? top_k : GLIMMER_DFLASH2_MAX_TOPK;

            /* Deduplicate, apply optional presence penalty, and sort descending */
            uint32_t n_valid = 0u;
            for (uint32_t c = 0u; c < lim_c; ++c) {
                const int32_t id = cand_ids[c_base + c];
                float v = sm_scores[c];
                if (id < 0 || static_cast<uint32_t>(id) >= V || !isfinite(v)) continue;
                bool dup = false;
                for (uint32_t j = 0u; j < n_valid; ++j) {
                    if (sm_id[j] == id) { dup = true; break; }
                }
                if (dup) continue;
                if (use_pres && df2_token_seen(seen_mask, mask_words, sm_prev_drafts, slot, static_cast<uint32_t>(id))) {
                    v -= sp.presence_penalty;
                }
                int pos = static_cast<int>(n_valid);
                while (pos > 0 && (v > sm_s[pos - 1] || (v == sm_s[pos - 1] && id < sm_id[pos - 1]))) {
                    sm_s[pos]  = sm_s[pos - 1];
                    sm_id[pos] = sm_id[pos - 1];
                    --pos;
                }
                sm_s[pos]  = v;
                sm_id[pos] = id;
                ++n_valid;
            }

            int32_t chosen_tok  = (n_valid > 0u) ? sm_id[0] : 0;
            float   chosen_prob = 1.0f;

            if (is_greedy || n_valid <= 1u) {
                if (n_valid > 1u) {
                    const float best_s = sm_s[0];
                    float sum_e = 0.0f;
                    for (uint32_t m = 0u; m < n_valid; ++m) sum_e += df2_safe_expf(sm_s[m] - best_s);
                    chosen_prob = (sum_e > 0.0f) ? fast_rcp_f32(sum_e) : 1.0f;
                }
                if (out_dists != nullptr) {
                    out_dists[global_slot].k_eff       = 0u; /* Exact greedy point-mass */
                    out_dists[global_slot].chosen_tok  = chosen_tok;
                    out_dists[global_slot].chosen_prob = 1.0f;
                }
            } else {
                uint32_t k_eff = n_valid;
                if (sp.top_k > 0u && sp.top_k < k_eff) k_eff = sp.top_k;
                const float inv_t  = fast_rcp_f32(fmaxf(sp.temperature, 1.0e-4f));
                const float best_s = sm_s[0];

                for (uint32_t m = 0u; m < k_eff; ++m) {
                    sm_w[m] = df2_safe_expf((sm_s[m] - best_s) * inv_t);
                }

                if (isfinite(sp.min_p) && sp.min_p > 0.0f && sp.min_p < 1.0f) {
                    for (uint32_t m = 1u; m < k_eff; ++m) {
                        if (sm_w[m] < sp.min_p) {
                            k_eff = m;
                            break;
                        }
                    }
                }

                float sum_k = 0.0f;
                for (uint32_t m = 0u; m < k_eff; ++m) sum_k += sm_w[m];
                if (isfinite(sp.top_p) && sp.top_p > 0.0f && sp.top_p < 1.0f && sum_k > 0.0f) {
                    const float lim = sp.top_p * sum_k;
                    float acc = 0.0f;
                    for (uint32_t m = 0u; m < k_eff; ++m) {
                        acc += sm_w[m];
                        if (acc >= lim) {
                            k_eff = m + 1u;
                            break;
                        }
                    }
                }

                float sum_eff = 0.0f;
                for (uint32_t m = 0u; m < k_eff; ++m) sum_eff += sm_w[m];
                const float inv_sum = (sum_eff > 0.0f) ? fast_rcp_f32(sum_eff) : 1.0f;

                float q_sum = 0.0f;
                for (uint32_t m = 0u; m < k_eff; ++m) {
                    const float pm = fmaxf(sm_w[m] * inv_sum, 1.0e-30f);
                    sm_w[m] = pm;
                    if (out_dists != nullptr) {
                        out_dists[global_slot].cand_id[m]   = sm_id[m];
                        out_dists[global_slot].cand_prob[m] = pm;
                    }
                    q_sum += pm;
                }

                const float u = df2_u01_f32(sp.seed, sp.counter + static_cast<uint64_t>(slot),
                                            0x5A5A5A5AA5A5A5A5ULL, slot + b * 31u);
                const float target_u = u * q_sum;
                float cdf = 0.0f;
                uint32_t pick = k_eff - 1u;
                for (uint32_t m = 0u; m < k_eff; ++m) {
                    cdf += sm_w[m];
                    if (target_u < cdf) {
                        pick = m;
                        break;
                    }
                }
                chosen_tok  = sm_id[pick];
                chosen_prob = sm_w[pick];
                if (out_dists != nullptr) {
                    out_dists[global_slot].k_eff       = k_eff;
                    out_dists[global_slot].chosen_tok  = chosen_tok;
                    out_dists[global_slot].chosen_prob = chosen_prob;
                }
            }

            sm_pred_tok           = chosen_tok;
            sm_prev_drafts[slot]  = chosen_tok;
            out_draft_tokens[global_slot] = chosen_tok;
            if (out_draft_probs != nullptr) {
                out_draft_probs[global_slot] = chosen_prob;
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 9. Lossless Target Verification & Acceptance Kernels (B = 1 & Batched B >= 2)
 * ============================================================================ */

struct Df2VerifySmem {
    float    val[8];
    int32_t  idx[8];
    float    max_logit;
    int32_t  argmax_idx;
    uint32_t prefix;
    uint32_t rem_k;
    uint32_t strict_above;
    uint32_t bin_cnt;
    float    target_mass;
    float    z_p;
    float    p_draft;
    int32_t  q_id[GLIMMER_DFLASH2_MAX_TOPK];
    float    q_prob[GLIMMER_DFLASH2_MAX_TOPK];
    uint32_t q_k;
    union {
        uint32_t hist_u32[2048];
        float    hist_f32[2048];
    } u;
};

/* Stage 1: Per-(session b, step s) exact greedy or lossless Leviathan target evaluation.
 * Grid: dim3(num_draft + 1, B), Block: 256 threads. */
__global__ void __launch_bounds__(256) k_df2_verify_step_dist(
    const float* __restrict__ target_logits,           /* [B * (num_draft + 1), V] */
    const int32_t* __restrict__ draft_tokens,          /* [B * num_draft] */
    const GlimmerDFlash2DraftDist* __restrict__ draft_dists, /* [B * num_draft] or nullptr */
    const GlimmerSamplingParams* __restrict__ d_sampling,    /* [B] or nullptr */
    const uint32_t* __restrict__ d_seen_masks,         /* [max_batch, mask_words] or nullptr */
    const uint32_t* __restrict__ d_slot_ids,           /* [B] or nullptr */
    uint32_t mask_words,
    uint32_t num_draft, uint32_t V,
    uint8_t* __restrict__ step_accept,                 /* [B * (num_draft + 1)] */
    int32_t* __restrict__ step_bonus_tok)              /* [B * (num_draft + 1)] */
{
    const uint32_t step = blockIdx.x;
    const uint32_t b    = blockIdx.y;
    const uint32_t W    = num_draft + 1u;
    if (step >= W) return;

    __shared__ Df2VerifySmem smem;

    GlimmerSamplingParams sp{};
    if (d_sampling != nullptr) sp = d_sampling[b];
    const bool     is_greedy = df2_sampling_is_greedy(sp);
    const bool     use_pres  = isfinite(sp.presence_penalty) && (sp.presence_penalty != 0.0f);
    const uint32_t sess      = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
    const uint32_t* seen_mask = (d_seen_masks != nullptr && mask_words > 0u)
                                    ? (d_seen_masks + static_cast<size_t>(sess) * mask_words)
                                    : nullptr;
    const int32_t* b_drafts  = draft_tokens + static_cast<size_t>(b) * num_draft;
    const float*   row       = target_logits + static_cast<uint64_t>(b * W + step) * V;

    auto read_adj = [&](uint32_t i) -> float {
        float lv = row[i];
        if (use_pres && df2_token_seen(seen_mask, mask_words, b_drafts, step, i)) {
            lv -= sp.presence_penalty;
        }
        return lv;
    };

    /* 1. Find exact max_logit and lowest-index argmax */
    float   lmax = -FLT_MAX;
    int32_t lidx = 0;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj(i);
        if (lv > lmax || (lv == lmax && static_cast<int32_t>(i) < lidx)) {
            lmax = lv;
            lidx = static_cast<int32_t>(i);
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, lmax, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, lidx, off);
        if (ov > lmax || (ov == lmax && oi < lidx)) { lmax = ov; lidx = oi; }
    }
    if ((threadIdx.x & 31u) == 0u) {
        smem.val[threadIdx.x >> 5] = lmax;
        smem.idx[threadIdx.x >> 5] = lidx;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        smem.max_logit  = mv;
        smem.argmax_idx = mi;
    }
    __syncthreads();

    const uint32_t out_slot = b * W + step;
    if (is_greedy) {
        if (threadIdx.x == 0u) {
            const int32_t amax = smem.argmax_idx;
            step_bonus_tok[out_slot] = amax;
            step_accept[out_slot]    = (step < num_draft && amax == b_drafts[step]) ? 1u : 0u;
        }
        return;
    }

    /* 2. Lossless Leviathan stochastic target distribution p(v) */
    const float max_logit = smem.max_logit;
    const float inv_t     = fast_rcp_f32(fmaxf(sp.temperature, 1.0e-5f));
    const bool  use_topk  = (sp.top_k > 0u && sp.top_k < V);
    const bool  use_topp  = isfinite(sp.top_p) && (sp.top_p > 0.0f) && (sp.top_p < 1.0f);
    const float thr_minp  = (isfinite(sp.min_p) && sp.min_p > 0.0f && sp.min_p < 1.0f)
                                ? (max_logit + sp.temperature * __logf(sp.min_p))
                                : -FLT_MAX;

    float   thr_k       = -FLT_MAX;
    int32_t tie_max_idx = static_cast<int32_t>(V);
    float   thr_p       = -FLT_MAX;

    /* 3-pass SMEM radix top-k threshold (exact match to kernels_core.cu) */
    if (use_topk) {
        if (threadIdx.x == 0u) {
            smem.prefix       = 0u;
            smem.rem_k        = sp.top_k;
            smem.strict_above = 0u;
            smem.bin_cnt      = 0u;
        }
        __syncthreads();

        for (int p = 0; p < 3; ++p) {
            const uint32_t nb   = (p < 2) ? 2048u : 1024u;
            const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
            const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint32_t bmsk = nb - 1u;
            const uint32_t pref = smem.prefix;
            for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) smem.u.hist_u32[h] = 0u;
            __syncthreads();

            for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                const uint32_t ku = df2_f32_to_sortable_u32(read_adj(i));
                if ((ku & pm) == pref) atomicAdd(&smem.u.hist_u32[(ku >> sh) & bmsk], 1u);
            }
            __syncthreads();

            if (threadIdx.x == 0u) {
                uint32_t acc = 0u;
                const uint32_t rk = smem.rem_k;
                uint32_t chosen_bin = 0u;
                uint32_t chosen_cnt = 0u;
                for (int h = static_cast<int>(nb) - 1; h >= 0; --h) {
                    const uint32_t c = smem.u.hist_u32[h];
                    if (acc + c >= rk) { chosen_bin = static_cast<uint32_t>(h); chosen_cnt = c; break; }
                    acc += c;
                }
                smem.strict_above += acc;
                smem.rem_k        -= acc;
                smem.prefix       |= (chosen_bin << sh);
                smem.bin_cnt       = chosen_cnt;
            }
            __syncthreads();
        }
        thr_k = df2_sortable_u32_to_f32(smem.prefix);
        const uint32_t cnt_strict = smem.strict_above;
        const uint32_t cnt_ge     = cnt_strict + smem.bin_cnt;
        __syncthreads();
        if (cnt_ge > sp.top_k && V <= (2048u * 2048u)) {
            if (threadIdx.x == 0u) {
                smem.prefix = 0u;
                smem.rem_k  = sp.top_k - cnt_strict;
            }
            __syncthreads();
            for (int ip = 0; ip < 2; ++ip) {
                const uint32_t sh   = (ip == 0) ? 11u : 0u;
                const uint32_t pm   = (ip == 0) ? 0u : 0xFFFFF800u;
                const uint32_t pref = smem.prefix;
                for (uint32_t h = threadIdx.x; h < 2048u; h += blockDim.x) smem.u.hist_u32[h] = 0u;
                __syncthreads();
                for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                    if (read_adj(i) == thr_k && (i & pm) == pref) {
                        atomicAdd(&smem.u.hist_u32[(i >> sh) & 0x7FFu], 1u);
                    }
                }
                __syncthreads();
                if (threadIdx.x == 0u) {
                    uint32_t acc = 0u;
                    const uint32_t rk = smem.rem_k;
                    uint32_t chosen_bin = 2047u;
                    for (uint32_t h = 0u; h < 2048u; ++h) {
                        const uint32_t c = smem.u.hist_u32[h];
                        if (acc + c >= rk) { chosen_bin = h; break; }
                        acc += c;
                    }
                    smem.rem_k  -= acc;
                    smem.prefix |= (chosen_bin << sh);
                }
                __syncthreads();
            }
            tie_max_idx = static_cast<int32_t>(smem.prefix + 1u);
            __syncthreads();
        }
    }

    auto passes_base = [&](uint32_t i, float lv) -> bool {
        if (lv < thr_minp) return false;
        if (use_topk) {
            if (lv < thr_k) return false;
            if (lv == thr_k && static_cast<int32_t>(i) >= tie_max_idx) return false;
        }
        return true;
    };

    /* 3-pass SMEM radix top-p threshold */
    if (use_topp) {
        if (threadIdx.x == 0u) {
            smem.prefix      = 0u;
            smem.target_mass = 0.0f;
        }
        __syncthreads();
        for (int p = 0; p < 3; ++p) {
            const uint32_t nb   = (p < 2) ? 2048u : 1024u;
            const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
            const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint32_t bmsk = nb - 1u;
            const uint32_t pref = smem.prefix;
            for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) smem.u.hist_f32[h] = 0.0f;
            __syncthreads();

            for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                const float lv = read_adj(i);
                if (!passes_base(i, lv)) continue;
                const uint32_t ku = df2_f32_to_sortable_u32(lv);
                if ((ku & pm) == pref) {
                    atomicAdd(&smem.u.hist_f32[(ku >> sh) & bmsk], df2_safe_expf((lv - max_logit) * inv_t));
                }
            }
            __syncthreads();

            if (threadIdx.x == 0u) {
                if (p == 0) {
                    float Z = 0.0f;
                    for (uint32_t h = 0u; h < nb; ++h) Z += smem.u.hist_f32[h];
                    smem.target_mass = sp.top_p * Z;
                }
                const float rem = smem.target_mass;
                float acc = 0.0f;
                int chosen_bin = -1;
                int last_nz    = -1;
                for (int h = static_cast<int>(nb) - 1; h >= 0; --h) {
                    const float m = smem.u.hist_f32[h];
                    if (m > 0.0f) last_nz = h;
                    if (acc + m >= rem && m > 0.0f) { chosen_bin = h; break; }
                    acc += m;
                }
                if (chosen_bin < 0) chosen_bin = (last_nz >= 0) ? last_nz : 0;
                smem.target_mass = fmaxf(rem - acc, 0.0f);
                smem.prefix     |= (static_cast<uint32_t>(chosen_bin) << sh);
            }
            __syncthreads();
        }
        thr_p = fminf(df2_sortable_u32_to_f32(smem.prefix), max_logit);
        __syncthreads();
    }

    /* Compute exact surviving partition Z_p */
    float local_z = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj(i);
        if (!passes_base(i, lv)) continue;
        if (use_topp && lv < thr_p) continue;
        local_z += df2_safe_expf((lv - max_logit) * inv_t);
    }
    const float z_p = block_sum(local_z, smem.val);
    const float inv_z_p = (z_p > 0.0f) ? fast_rcp_f32(z_p) : 0.0f;

    /* Load compact draft proposal q(v) into SMEM and decide Leviathan acceptance */
    bool accepted = false;
    if (step < num_draft) {
        if (threadIdx.x == 0u) {
            const int32_t dtok = b_drafts[step];
            float p_d = 0.0f;
            if (dtok >= 0 && static_cast<uint32_t>(dtok) < V) {
                const float lv = read_adj(static_cast<uint32_t>(dtok));
                if (passes_base(static_cast<uint32_t>(dtok), lv) && (!use_topp || lv >= thr_p)) {
                    p_d = df2_safe_expf((lv - max_logit) * inv_t) * inv_z_p;
                }
            }

            float q_d = 1.0f;
            uint32_t qk = 0u;
            if (draft_dists != nullptr) {
                const GlimmerDFlash2DraftDist& dd = draft_dists[b * num_draft + step];
                if (dd.k_eff > 0u && dd.k_eff <= GLIMMER_DFLASH2_MAX_TOPK) {
                    qk = dd.k_eff;
                    float q_sum = 0.0f;
                    for (uint32_t m = 0u; m < qk; ++m) {
                        smem.q_id[m]   = dd.cand_id[m];
                        smem.q_prob[m] = dd.cand_prob[m];
                        q_sum += dd.cand_prob[m];
                    }
                    const float inv_qs = (q_sum > 0.0f) ? fast_rcp_f32(q_sum) : 1.0f;
                    q_d = 0.0f;
                    for (uint32_t m = 0u; m < qk; ++m) {
                        smem.q_prob[m] *= inv_qs;
                        if (smem.q_id[m] == dtok) q_d = smem.q_prob[m];
                    }
                }
            }
            if (qk == 0u) {
                /* Point-mass proposal q(v) = 1[v == dtok] */
                qk = 1u;
                smem.q_id[0]   = dtok;
                smem.q_prob[0] = 1.0f;
                q_d            = 1.0f;
            }
            smem.q_k     = qk;
            smem.p_draft = p_d;

            const double u_acc = df2_u01_f64(sp.seed, sp.counter + static_cast<uint64_t>(step),
                                             0xA5A5A5A55A5A5A5AULL, b * 31u + step);
            const bool acc_now = (p_d > 0.0f) && (q_d > 0.0f) &&
                                 ((u_acc * static_cast<double>(q_d)) < static_cast<double>(p_d));
            step_accept[out_slot] = acc_now ? 1u : 0u;
        }
        __syncthreads();
        accepted = (step_accept[out_slot] != 0u);
    } else {
        if (threadIdx.x == 0u) {
            smem.q_k              = 0u;
            step_accept[out_slot] = 0u;
        }
        __syncthreads();
    }

    if (accepted) {
        if (threadIdx.x == 0u) step_bonus_tok[out_slot] = b_drafts[step];
        return;
    }

    /* Sample correction token from residual norm(max(0, p - q)) when step < num_draft,
     * or full target p(v) when step == num_draft, via exact Gumbel-max (ZERO CALL.REL). */
    const bool use_residual = (step < num_draft && smem.q_k > 0u);
    const uint32_t qk = smem.q_k;

    float   g_best = -FLT_MAX;
    int32_t g_idx  = smem.argmax_idx;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj(i);
        if (!passes_base(i, lv)) continue;
        if (use_topp && lv < thr_p) continue;
        float pv = df2_safe_expf((lv - max_logit) * inv_t) * inv_z_p;
        if (use_residual) {
            for (uint32_t m = 0u; m < qk; ++m) {
                if (smem.q_id[m] == static_cast<int32_t>(i)) {
                    pv -= smem.q_prob[m];
                    break;
                }
            }
            if (!(pv > 0.0f)) continue;
        }
        const float u = fmaxf(df2_u01_f32(sp.seed, sp.counter + static_cast<uint64_t>(step),
                                          0xC3C3C3C33C3C3C3CULL, i + b * 2654435761u),
                              1.0e-7f);
        const float g = __logf(fmaxf(pv, 1.0e-30f)) - __logf(-__logf(u));
        if (g > g_best) {
            g_best = g;
            g_idx  = static_cast<int32_t>(i);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, g_best, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, g_idx, off);
        if (ov > g_best) { g_best = ov; g_idx = oi; }
    }
    if ((threadIdx.x & 31u) == 0u) {
        smem.val[threadIdx.x >> 5] = g_best;
        smem.idx[threadIdx.x >> 5] = g_idx;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (smem.val[w] > mv) { mv = smem.val[w]; mi = smem.idx[w]; }
        }
        step_bonus_tok[out_slot] = mi;
    }
}

/* Stage 2: Per-session acceptance prefix walk + EOS guard + committed seen-mask update.
 * Grid: dim3(B), Block: 32 threads. */
__global__ void __launch_bounds__(32) k_df2_verify_accept(
    const uint8_t* __restrict__ step_accept,
    const int32_t* __restrict__ step_bonus_tok,
    const int32_t* __restrict__ draft_tokens,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words,
    const int32_t* __restrict__ eos_ids,
    uint32_t num_eos,
    uint32_t num_draft, uint32_t V,
    GlimmerDFlash2VerifyResult* __restrict__ out_results)
{
    if (threadIdx.x != 0u) return;
    const uint32_t b = blockIdx.x;
    const uint32_t W = num_draft + 1u;

    auto is_eos = [&](int32_t tok) -> bool {
        for (uint32_t e = 0u; e < num_eos; ++e) {
            if (eos_ids[e] == tok) return true;
        }
        return false;
    };

    GlimmerDFlash2VerifyResult res{};
    uint32_t n_acc = 0u;
    for (uint32_t s = 0u; s < num_draft; ++s) {
        if (step_accept[b * W + s] == 0u) break;
        const int32_t dtok = draft_tokens[b * num_draft + s];
        if (is_eos(dtok)) break; /* Emit EOS cleanly as final bonus token */
        res.emitted_tokens[n_acc] = dtok;
        ++n_acc;
    }

    const int32_t bonus = step_bonus_tok[b * W + n_acc];
    res.n_accepted            = n_acc;
    res.bonus_token           = bonus;
    res.emitted_tokens[n_acc] = bonus;
    res.hit_eos               = is_eos(bonus) ? 1u : 0u;
    out_results[b]            = res;

    if (d_seen_masks != nullptr && mask_words > 0u) {
        const uint32_t sess = (d_slot_ids != nullptr) ? d_slot_ids[b] : b;
        uint32_t* smask = d_seen_masks + static_cast<size_t>(sess) * mask_words;
        for (uint32_t k = 0u; k <= n_acc; ++k) {
            const int32_t tok = res.emitted_tokens[k];
            if (tok >= 0 && static_cast<uint32_t>(tok) < V) {
                const uint32_t ut = static_cast<uint32_t>(tok);
                smask[ut >> 5] |= (1u << (ut & 31u));
            }
        }
    }
}

/* ============================================================================
 * 10. Internal Layer & Model Implementation
 * ============================================================================ */

struct Df2LayerWeights {
    __nv_bfloat16*      input_layernorm          = nullptr; /* [H] */
    __nv_bfloat16*      post_attention_layernorm = nullptr; /* [H] */
    __nv_bfloat16*      q_norm                   = nullptr; /* [D] */
    __nv_bfloat16*      k_norm                   = nullptr; /* [D] */

    GlimmerLinearWeight qkv_proj{};                         /* [q_dim + 2*kv_dim, H] */
    GlimmerLinearWeight kv_proj{};                          /* Non-owning row slice of qkv_proj */
    GlimmerLinearWeight o_proj{};                           /* [H, q_dim] */
    GlimmerLinearWeight gate_up_proj{};                     /* [2*I, H] */
    GlimmerLinearWeight down_proj{};                        /* [H, I] */

    GlimmerLinearWeight attn_conv_proj{};                   /* [conv_proj_out, H] */
    GlimmerLinearWeight mlp_conv_proj{};                    /* [conv_proj_out, H] */
    __nv_bfloat16*      attn_conv_base           = nullptr; /* [2, taps, H] */
    __nv_bfloat16*      mlp_conv_base            = nullptr; /* [2, taps, H] */

    /* Slices into kv_ring_base (per-layer base for session 0; session s adds s * session_ring_elems) */
    __nv_bfloat16*      k_ring                   = nullptr;
    __nv_bfloat16*      v_ring                   = nullptr;
};

} /* anonymous namespace */

struct GlimmerDFlash2Model::Impl {
    GlimmerDFlash2Config         cfg{};
    bool                         loaded              = false;
    uint32_t                     max_batch           = 1u;
    uint32_t                     ring_slots          = 2048u;
    size_t                       session_ring_elems  = 0u;
    size_t                       gpu_weight_bytes    = 0u;
    size_t                       gpu_scratch_bytes   = 0u;

    cudaStream_t                 stream              = nullptr;
    cublasHandle_t               cublas              = nullptr;
    bool                         own_stream          = false;
    bool                         own_cublas          = false;

    std::vector<void*>           owned_gpu_allocs;

    /* Weights */
    GlimmerLinearWeight          fc{};                      /* [H, num_taps * H] */
    __nv_bfloat16*               hidden_norm         = nullptr; /* [H] */
    __nv_bfloat16*               final_norm          = nullptr; /* [H] */
    GlimmerLinearWeight          selector_proj{};           /* [rank, H] */
    __nv_bfloat16*               pred_codebook       = nullptr; /* [V, rank] */
    __nv_bfloat16*               succ_codebook       = nullptr; /* [V, rank] */
    double*                      d_inv_freq_f64      = nullptr; /* [D / 2] */
    std::vector<Df2LayerWeights> layers;

    /* Per-session sliding-window KV ring */
    __nv_bfloat16*               d_kv_ring_base      = nullptr;
    size_t                       kv_ring_bytes       = 0u;

    /* Reusable scratch buffers */
    __nv_bfloat16*               d_dequant_scratch   = nullptr;
    size_t                       dequant_elems       = 0u;

    __nv_bfloat16*               d_ctx_proj          = nullptr; /* [kDf2CtxChunkRows, H] */
    __nv_bfloat16*               d_ctx_h             = nullptr; /* [kDf2CtxChunkRows, H] */
    __nv_bfloat16*               d_ctx_kv            = nullptr; /* [kDf2CtxChunkRows, 2*kv_dim] */

    __nv_bfloat16*               d_residual          = nullptr; /* [MB * blk, H] */
    __nv_bfloat16*               d_h                 = nullptr; /* [MB * blk, H] */
    __nv_bfloat16*               d_h_in              = nullptr; /* [MB * blk, H] */
    __nv_bfloat16*               d_sub_out           = nullptr; /* [MB * blk, H] */
    __nv_bfloat16*               d_conv_coeff        = nullptr; /* [MB * blk, conv_proj_out] */
    __nv_bfloat16*               d_qkv               = nullptr; /* [MB * blk, q_dim + 2*kv_dim] */
    __nv_bfloat16*               d_q                 = nullptr; /* [MB * blk, q_dim] */
    __nv_bfloat16*               d_k                 = nullptr; /* [MB * blk, kv_dim] */
    __nv_bfloat16*               d_v                 = nullptr; /* [MB * blk, kv_dim] */
    __nv_bfloat16*               d_attn_out          = nullptr; /* [MB * blk, q_dim] */
    __nv_bfloat16*               d_gate_up           = nullptr; /* [MB * blk, 2*I] */
    __nv_bfloat16*               d_mlp_act           = nullptr; /* [MB * blk, I] */
    __nv_bfloat16*               d_pred_h            = nullptr; /* [MB * num_draft, H] */
    __nv_bfloat16*               d_h_sel             = nullptr; /* [MB * num_draft, rank] */

    float*                       d_stage_vals        = nullptr; /* [num_draft, kDf2TopkBlocks * top_k] */
    int32_t*                     d_stage_ids         = nullptr;
    int32_t*                     d_cand_ids          = nullptr; /* [MB * num_draft, top_k] */
    float*                       d_unary_logits      = nullptr; /* [MB * num_draft, top_k] */

    int32_t*                     d_block_ids         = nullptr; /* [MB * blk] */
    int32_t*                     d_anchor_tokens     = nullptr; /* [MB] */
    uint32_t*                    d_slot_ids          = nullptr; /* [MB] */
    int64_t*                     d_prefix_lens       = nullptr; /* [MB] */
    int32_t*                     d_draft_tokens      = nullptr; /* [MB * num_draft] */
    float*                       d_draft_probs       = nullptr; /* [MB * num_draft] */
    GlimmerDFlash2DraftDist*     d_draft_dists       = nullptr; /* [MB * num_draft] */
    GlimmerSamplingParams*       d_sampling          = nullptr; /* [MB] */

    /* Verification scratch */
    uint8_t*                     d_ver_accept        = nullptr; /* [MB * blk] */
    int32_t*                     d_ver_bonus         = nullptr; /* [MB * blk] */
    int32_t*                     d_ver_drafts        = nullptr; /* [MB * num_draft] */
    int32_t*                     d_eos_ids           = nullptr; /* [GLIMMER_DFLASH2_MAX_EOS] */
    GlimmerDFlash2VerifyResult*  d_ver_results       = nullptr; /* [MB] */

    /* Cached CUDA Graph for B == 1 DFlash-2 block forward + top-K + selector walk */
    struct DraftGraphKey {
        GlimmerWeightFormat  embed_format = GLIMMER_WEIGHT_BF16;
        const void*          embed_w      = nullptr;
        const void*          embed_s      = nullptr;
        float                embed_s2     = 1.0f;
        GlimmerWeightFormat  lm_format    = GLIMMER_WEIGHT_BF16;
        const void*          lm_w         = nullptr;
        const void*          lm_s         = nullptr;
        const float*         lm_row_s2    = nullptr;
        float                lm_s2        = 1.0f;
        float                out_mult     = 1.0f;
        float                softcap      = 0.0f;
        const uint32_t*      seen_masks   = nullptr;
        uint32_t             mask_words   = 0u;
        uint32_t             vocab_size   = 0u;
        bool                 has_sampling = false;
        void*                dist_dst     = nullptr;

        bool operator==(const DraftGraphKey& o) const {
            return embed_format == o.embed_format && embed_w == o.embed_w && embed_s == o.embed_s &&
                   embed_s2 == o.embed_s2 && lm_format == o.lm_format && lm_w == o.lm_w &&
                   lm_s == o.lm_s && lm_row_s2 == o.lm_row_s2 && lm_s2 == o.lm_s2 &&
                   out_mult == o.out_mult && softcap == o.softcap &&
                   seen_masks == o.seen_masks && mask_words == o.mask_words &&
                   vocab_size == o.vocab_size && has_sampling == o.has_sampling &&
                   dist_dst == o.dist_dst;
        }
    };
    cudaStream_t                 graph_capture_stream = nullptr;
    cudaGraph_t                  draft_graph          = nullptr;
    cudaGraphExec_t              draft_graph_exec     = nullptr;
    DraftGraphKey                draft_graph_key{};
    bool                         draft_graph_failed   = false;

    void invalidate_draft_graph() {
        if (draft_graph_exec) { (void)cudaGraphExecDestroy(draft_graph_exec); draft_graph_exec = nullptr; }
        if (draft_graph)      { (void)cudaGraphDestroy(draft_graph);          draft_graph      = nullptr; }
    }

    template <typename T>
    bool alloc_gpu(T*& ptr, size_t count, bool is_weight, bool zero_init = false) {
        ptr = nullptr;
        if (count == 0u) return true;
        const size_t bytes = count * sizeof(T);
        void* raw = nullptr;
        if (cudaMalloc(&raw, bytes) != cudaSuccess) return false;
        if (zero_init && cudaMemset(raw, 0, bytes) != cudaSuccess) {
            cudaFree(raw);
            return false;
        }
        owned_gpu_allocs.push_back(raw);
        if (is_weight) gpu_weight_bytes  += bytes;
        else           gpu_scratch_bytes += bytes;
        ptr = static_cast<T*>(raw);
        return true;
    }

    bool linear_forward_bf16(const __nv_bfloat16* X,
                             const GlimmerLinearWeight& W,
                             __nv_bfloat16* Y,
                             uint32_t M,
                             cudaStream_t st) const {
        if (M == 0u || W.rows == 0u || W.cols == 0u) return true;

        if (W.format == GLIMMER_WEIGHT_NVFP4) {
            const uint8_t* pk = static_cast<const uint8_t*>(W.data);
            if (M <= 16u) {
                launch_nvfp4_gemv_bf16(X, pk, W.scale, W.scale2, W.scale_f32, Y, M, W.rows, W.cols, st, 0u);
                return cudaGetLastError() == cudaSuccess;
            }
            /* Tiled NVFP4 -> BF16 dequant + cuBLAS BF16 Tensor Core GEMM for M > 16 */
            if (!d_dequant_scratch || dequant_elems < static_cast<size_t>(W.cols)) return false;
            const size_t half_k = static_cast<size_t>(W.cols >> 1);
            const size_t blk_k  = static_cast<size_t>(W.cols >> 4);
            uint32_t max_rows = static_cast<uint32_t>(std::min<size_t>(W.rows, dequant_elems / W.cols));
            if (max_rows == 0u) return false;
            if (max_rows < W.rows && max_rows >= 16u) max_rows &= ~15u;

            if (cublasSetStream(cublas, st) != CUBLAS_STATUS_SUCCESS) return false;
            const float alpha = 1.0f, beta = 0.0f;
            for (uint32_t r0 = 0u; r0 < W.rows; r0 += max_rows) {
                const uint32_t nr = std::min(max_rows, W.rows - r0);
                const dim3 deq_grid(static_cast<uint32_t>((blk_k + 255u) / 256u), nr);
                k_df2_dequant_nvfp4_to_bf16<<<deq_grid, 256, 0, st>>>(
                    pk + static_cast<size_t>(r0) * half_k,
                    W.scale + static_cast<size_t>(r0) * blk_k,
                    W.scale2,
                    W.scale_f32 ? (W.scale_f32 + r0) : nullptr,
                    d_dequant_scratch, nr, W.cols);
                const cublasStatus_t cst = cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    static_cast<int>(nr), static_cast<int>(M), static_cast<int>(W.cols),
                    &alpha,
                    d_dequant_scratch, CUDA_R_16BF, static_cast<int>(W.cols),
                    X,                 CUDA_R_16BF, static_cast<int>(W.cols),
                    &beta,
                    Y + r0,            CUDA_R_16BF, static_cast<int>(W.rows),
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (cst != CUBLAS_STATUS_SUCCESS) return false;
            }
            return cudaGetLastError() == cudaSuccess;
        }

        if (W.format != GLIMMER_WEIGHT_BF16) return false;
        const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(W.data);
        if (M <= 16u) {
            launch_bf16_gemv_bf16(X, wp, Y, M, W.rows, W.cols, st, 0u);
            return cudaGetLastError() == cudaSuccess;
        }
        if (cublasSetStream(cublas, st) != CUBLAS_STATUS_SUCCESS) return false;
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t cst = cublasGemmEx(
            cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            static_cast<int>(W.rows), static_cast<int>(M), static_cast<int>(W.cols),
            &alpha,
            wp, CUDA_R_16BF, static_cast<int>(W.cols),
            X,  CUDA_R_16BF, static_cast<int>(W.cols),
            &beta,
            Y,  CUDA_R_16BF, static_cast<int>(W.rows),
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return cst == CUBLAS_STATUS_SUCCESS;
    }

    bool enqueue_draft_body(uint32_t B,
                            const GlimmerDFlash2TargetRef& target,
                            const GlimmerSamplingParams* d_sp,
                            const uint32_t* d_seen_masks,
                            uint32_t mask_words,
                            GlimmerDFlash2DraftDist* dist_dst,
                            float out_mult,
                            float softcap,
                            uint32_t V,
                            cudaStream_t st) const {
        const uint32_t H           = cfg.hidden_size;
        const uint32_t I           = cfg.intermediate_size;
        const uint32_t blk         = cfg.block_size;
        const uint32_t num_draft   = cfg.num_draft();
        const uint32_t T           = B * blk;
        const uint32_t M_pred      = B * num_draft;
        const uint32_t conv_taps   = cfg.conv_kernel_size;
        const uint32_t conv_group  = cfg.conv_group_size;
        const uint32_t conv_groups = cfg.conv_num_groups();
        const uint32_t conv_out    = cfg.conv_proj_out();
        const uint32_t conv_side   = conv_taps * conv_groups;
        const uint32_t top_k       = cfg.selector_top_k;
        const uint32_t sliding     = cfg.use_sliding_window ? cfg.sliding_window : 0u;

        /* 2. RAW UN-NORMED target embedding lookup + layer-0 input_layernorm */
        if (target.embed_format == GLIMMER_WEIGHT_NVFP4) {
            if (!target.d_embed_nvfp4_w || !target.d_embed_nvfp4_s) return false;
            const uint32_t n_blk16 = H >> 4;
            k_df2_embed_raw_nvfp4<<<dim3((n_blk16 + 255u) / 256u, T), 256, 0, st>>>(
                target.d_embed_nvfp4_w, target.d_embed_nvfp4_s, target.embed_nvfp4_s2,
                d_block_ids, d_residual, T, H, V);
        } else {
            if (!target.d_embed_bf16) return false;
            const uint32_t units = ((H & 7u) == 0u) ? (H >> 3) : H;
            k_df2_embed_raw_bf16<<<dim3((units + 255u) / 256u, T), 256, 0, st>>>(
                target.d_embed_bf16, d_block_ids, d_residual, T, H, V);
        }
        k_df2_rmsnorm_bf16<<<T, 256, 0, st>>>(d_residual, layers[0].input_layernorm,
                                              d_h, T, H, cfg.rms_norm_eps);

        /* 3. 5 DFlash-2 transformer layers */
        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            const Df2LayerWeights& ly = layers[l];

            /* 3a. Attention pre-conv */
            __nv_bfloat16* h_in = d_h;
            if (conv_taps > 0u) {
                if (!linear_forward_bf16(d_h, ly.attn_conv_proj, d_conv_coeff, T, st)) return false;
                k_df2_grouped_conv_pre_u4<<<dim3(T, ((H >> 3) + 255u) / 256u), 256, 0, st>>>(
                    d_h, d_conv_coeff, ly.attn_conv_base, d_h_in,
                    H, blk, conv_taps, conv_group, conv_groups, conv_out);
                h_in = d_h_in;
            }

            /* 3b. QKV projection + split + QK-Norm + NeoX RoPE */
            if (!linear_forward_bf16(h_in, ly.qkv_proj, d_qkv, T, st)) return false;
            k_df2_split_qkv_qknorm_rope_d128<<<dim3(blk, cfg.num_attention_heads + 2u * cfg.num_key_value_heads, B), 64, 0, st>>>(
                d_qkv, d_q, d_k, d_v,
                ly.q_norm, ly.k_norm, d_inv_freq_f64, d_prefix_lens,
                blk, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.rms_norm_eps);

            /* 3c. Bidirectional (is_causal=false) sliding-window block attention over [context ring + draft block] */
            k_df2_block_attn_d128<<<dim3(cfg.num_attention_heads, blk, B), 128, 0, st>>>(
                d_q, d_k, d_v,
                ly.k_ring, ly.v_ring, d_attn_out,
                d_slot_ids, d_prefix_lens, session_ring_elems,
                blk, cfg.num_attention_heads, cfg.num_key_value_heads,
                ring_slots, sliding, cfg.is_causal);

            /* 3d. O projection + post-conv residual add + post_attention_layernorm */
            if (!linear_forward_bf16(d_attn_out, ly.o_proj, d_sub_out, T, st)) return false;
            if (conv_taps > 0u) {
                k_df2_grouped_conv_post_res_norm<<<T, 256, 0, st>>>(
                    d_sub_out, d_conv_coeff, ly.attn_conv_base + static_cast<uint64_t>(conv_taps) * H,
                    d_residual, ly.post_attention_layernorm, d_h,
                    H, blk, conv_taps, conv_group, conv_groups, conv_out, conv_side, cfg.rms_norm_eps);
            } else {
                k_df2_res_add_rmsnorm_bf16<<<T, 256, 0, st>>>(
                    d_sub_out, d_residual, ly.post_attention_layernorm, d_h, T, H, cfg.rms_norm_eps);
            }

            /* 3e. MLP pre-conv */
            h_in = d_h;
            if (conv_taps > 0u) {
                if (!linear_forward_bf16(d_h, ly.mlp_conv_proj, d_conv_coeff, T, st)) return false;
                k_df2_grouped_conv_pre_u4<<<dim3(T, ((H >> 3) + 255u) / 256u), 256, 0, st>>>(
                    d_h, d_conv_coeff, ly.mlp_conv_base, d_h_in,
                    H, blk, conv_taps, conv_group, conv_groups, conv_out);
                h_in = d_h_in;
            }

            /* 3f. SwiGLU MLP + post-conv residual add + next input_layernorm (or final norm) */
            if (!linear_forward_bf16(h_in, ly.gate_up_proj, d_gate_up, T, st)) return false;
            k_df2_swiglu_split<<<dim3(((I >> 3) + 255u) / 256u, T), 256, 0, st>>>(d_gate_up, d_mlp_act, T, I);
            if (!linear_forward_bf16(d_mlp_act, ly.down_proj, d_sub_out, T, st)) return false;

            const __nv_bfloat16* next_norm = (l + 1u < cfg.num_hidden_layers)
                                                 ? layers[l + 1u].input_layernorm
                                                 : final_norm;
            if (conv_taps > 0u) {
                k_df2_grouped_conv_post_res_norm<<<T, 256, 0, st>>>(
                    d_sub_out, d_conv_coeff, ly.mlp_conv_base + static_cast<uint64_t>(conv_taps) * H,
                    d_residual, next_norm, d_h,
                    H, blk, conv_taps, conv_group, conv_groups, conv_out, conv_side, cfg.rms_norm_eps);
            } else {
                k_df2_res_add_rmsnorm_bf16<<<T, 256, 0, st>>>(
                    d_sub_out, d_residual, next_norm, d_h, T, H, cfg.rms_norm_eps);
            }
        }

        /* 4. Prediction hidden states: zero-copy view for B == 1; compact copy for B > 1 */
        const uint32_t slot_off = cfg.shift_label ? 0u : 1u;
        const __nv_bfloat16* pred_h_base = d_pred_h;
        if (B == 1u) {
            pred_h_base = d_h + static_cast<size_t>(slot_off) * H;
        } else {
            for (uint32_t b = 0u; b < B; ++b) {
                const __nv_bfloat16* src_b = d_h + (static_cast<size_t>(b) * blk + slot_off) * H;
                __nv_bfloat16*       dst_b = d_pred_h + static_cast<size_t>(b) * num_draft * H;
                if (cudaMemcpyAsync(dst_b, src_b, static_cast<size_t>(num_draft) * H * sizeof(__nv_bfloat16),
                                    cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                    return false;
                }
            }
        }

        /* 5. Weight-shared target lm_head Top-K unary logits (`output_multiplier` + `final_logit_softcapping`) */
        const bool lm_tc_nvfp4_ok =
            (target.lm_head.format == GLIMMER_WEIGHT_NVFP4) &&
            ((H & 255u) == 0u) &&
            (num_draft <= GLIMMER_DFLASH2_MAX_DRAFT) &&
            (((reinterpret_cast<uintptr_t>(target.lm_head.data) & 31u) == 0u)) &&
            (((reinterpret_cast<uintptr_t>(target.lm_head.scale) & 3u) == 0u)) &&
            (((reinterpret_cast<uintptr_t>(pred_h_base) & 15u) == 0u));
        const bool lm_tc_bf16_ok =
            (target.lm_head.format == GLIMMER_WEIGHT_BF16) &&
            ((H & 255u) == 0u) &&
            (num_draft <= GLIMMER_DFLASH2_MAX_DRAFT) &&
            (((reinterpret_cast<uintptr_t>(target.lm_head.data) & 31u) == 0u)) &&
            (((reinterpret_cast<uintptr_t>(pred_h_base) & 15u) == 0u));

        for (uint32_t b = 0u; b < B; ++b) {
            const __nv_bfloat16* ph_b = pred_h_base + static_cast<size_t>(b) * num_draft * H;
            int32_t* ci_b = d_cand_ids     + static_cast<size_t>(b) * num_draft * top_k;
            float*   ul_b = d_unary_logits + static_cast<size_t>(b) * num_draft * top_k;

            if (target.lm_head.format == GLIMMER_WEIGHT_NVFP4) {
                const uint8_t* pk = static_cast<const uint8_t*>(target.lm_head.data);
                if (lm_tc_nvfp4_ok && top_k <= 16u) {
                    k_df2_lm_head_topk_nvfp4_tc<16u><<<kDf2TopkBlocks, 128, 0, st>>>(
                        ph_b, pk, target.lm_head.scale, target.lm_head.scale2, target.lm_head.scale_f32,
                        num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                } else if (lm_tc_nvfp4_ok) {
                    k_df2_lm_head_topk_nvfp4_tc<GLIMMER_DFLASH2_MAX_TOPK><<<kDf2TopkBlocks, 128, 0, st>>>(
                        ph_b, pk, target.lm_head.scale, target.lm_head.scale2, target.lm_head.scale_f32,
                        num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                } else {
                    k_df2_lm_head_topk_nvfp4_fallback<<<kDf2TopkBlocks, 256, 0, st>>>(
                        ph_b, pk, target.lm_head.scale, target.lm_head.scale2, target.lm_head.scale_f32,
                        num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                }
            } else if (target.lm_head.format == GLIMMER_WEIGHT_BF16) {
                const __nv_bfloat16* wp = static_cast<const __nv_bfloat16*>(target.lm_head.data);
                if (lm_tc_bf16_ok && top_k <= 16u) {
                    k_df2_lm_head_topk_bf16_tc<16u><<<kDf2TopkBlocks, 128, 0, st>>>(
                        ph_b, wp, num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                } else if (lm_tc_bf16_ok) {
                    k_df2_lm_head_topk_bf16_tc<GLIMMER_DFLASH2_MAX_TOPK><<<kDf2TopkBlocks, 128, 0, st>>>(
                        ph_b, wp, num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                } else {
                    k_df2_lm_head_topk_bf16_fallback<<<kDf2TopkBlocks, 256, 0, st>>>(
                        ph_b, wp, num_draft, V, H, top_k, d_stage_vals, d_stage_ids);
                }
            } else {
                return false;
            }

            k_df2_topk_merge<<<num_draft, 256, 0, st>>>(
                d_stage_vals, d_stage_ids, kDf2TopkBlocks, top_k,
                out_mult, softcap, ci_b, ul_b);
        }

        /* 6. Candidate selector projection + sequential bilinear walk (greedy or Leviathan) */
        if (!linear_forward_bf16(pred_h_base, selector_proj, d_h_sel, M_pred, st)) return false;

        k_df2_selector_walk<<<B, 512, 0, st>>>(
            d_cand_ids, d_unary_logits, d_h_sel,
            pred_codebook, succ_codebook,
            d_anchor_tokens, d_sp, d_seen_masks, d_slot_ids, mask_words,
            num_draft, top_k, cfg.selector_rank, V,
            d_draft_tokens, d_draft_probs, dist_dst);

        if (dist_dst != d_draft_dists) {
            if (cudaMemcpyAsync(d_draft_dists, dist_dst, M_pred * sizeof(GlimmerDFlash2DraftDist),
                                cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    bool load_bf16_tensor(const GlimmerSafetensorsReader& reader,
                          const std::string& name,
                          size_t expected_elems,
                          __nv_bfloat16*& dst,
                          std::string& err) {
        const StTensorInfo* info = reader.find_exact(name);
        if (!info) info = reader.find_lm(name);
        if (!info) {
            err = "glimmer_dflash2: missing tensor '" + name + "'";
            return false;
        }
        if (info->numel() != expected_elems) {
            err = "glimmer_dflash2: shape mismatch for '" + name + "' (got " +
                  std::to_string(info->numel()) + ", expected " + std::to_string(expected_elems) + ")";
            return false;
        }
        std::vector<uint16_t> host_bf16;
        if (!reader.read_as_bf16_u16(info, host_bf16)) {
            err = "glimmer_dflash2: failed reading BF16 tensor '" + name + "'";
            return false;
        }
        if (!alloc_gpu(dst, expected_elems, /*is_weight=*/true)) {
            err = "glimmer_dflash2: cudaMalloc failed for '" + name + "'";
            return false;
        }
        if (cudaMemcpy(dst, host_bf16.data(), expected_elems * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "glimmer_dflash2: cudaMemcpy failed for '" + name + "'";
            return false;
        }
        return true;
    }

    struct SegSpec {
        std::string prefix;
        uint32_t    rows = 0u;
    };

    bool load_linear(const GlimmerSafetensorsReader& reader,
                     const std::vector<SegSpec>& segs,
                     uint32_t cols,
                     GlimmerLinearWeight& out,
                     std::string& err) {
        if (segs.empty() || cols == 0u) {
            err = "glimmer_dflash2: empty linear spec";
            return false;
        }
        uint32_t total_rows = 0u;
        for (const auto& sg : segs) total_rows += sg.rows;

        auto find_t = [&](const std::string& n) -> const StTensorInfo* {
            if (const StTensorInfo* t = reader.find_exact(n)) return t;
            return reader.find_lm(n);
        };
        auto is_nvfp4 = [&](const std::string& pfx) -> bool {
            const StTensorInfo* w  = find_t(pfx + ".weight");
            const StTensorInfo* s  = find_t(pfx + ".weight_scale");
            const StTensorInfo* s2 = find_t(pfx + ".weight_scale_2");
            return w && s && s2 && w->dtype == StDtype::U8 &&
                   s->dtype == StDtype::F8_E4M3 && s2->numel() == 1u;
        };

        if (is_nvfp4(segs[0].prefix)) {
            if ((cols & 15u) != 0u) {
                err = "glimmer_dflash2: NVFP4 linear '" + segs[0].prefix + "' requires cols % 16 == 0";
                return false;
            }
            const size_t half_cols = static_cast<size_t>(cols >> 1);
            const size_t n_blk16   = static_cast<size_t>(cols >> 4);
            uint8_t* d_w = nullptr;
            uint8_t* d_s = nullptr;
            if (!alloc_gpu(d_w, static_cast<size_t>(total_rows) * half_cols, /*is_weight=*/true) ||
                !alloc_gpu(d_s, static_cast<size_t>(total_rows) * n_blk16,   /*is_weight=*/true)) {
                err = "glimmer_dflash2: cudaMalloc failed for NVFP4 linear '" + segs[0].prefix + "'";
                return false;
            }

            std::vector<float> seg_s2(segs.size(), 1.0f);
            std::vector<uint8_t> tmp;
            size_t row_off = 0u;
            for (size_t i = 0u; i < segs.size(); ++i) {
                const std::string& pfx = segs[i].prefix;
                if (!is_nvfp4(pfx)) {
                    err = "glimmer_dflash2: mixed NVFP4/BF16 segment '" + pfx + "'";
                    return false;
                }
                const StTensorInfo* wi  = find_t(pfx + ".weight");
                const StTensorInfo* si  = find_t(pfx + ".weight_scale");
                const StTensorInfo* s2i = find_t(pfx + ".weight_scale_2");
                const size_t exp_w = static_cast<size_t>(segs[i].rows) * half_cols;
                const size_t exp_s = static_cast<size_t>(segs[i].rows) * n_blk16;
                if (wi->nbytes != exp_w || si->nbytes != exp_s) {
                    err = "glimmer_dflash2: NVFP4 size mismatch for '" + pfx + "'";
                    return false;
                }
                if (!reader.read_raw_bytes(wi, tmp) ||
                    cudaMemcpy(d_w + row_off * half_cols, tmp.data(), exp_w, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "glimmer_dflash2: failed loading NVFP4 weight '" + pfx + "'";
                    return false;
                }
                if (!reader.read_raw_bytes(si, tmp) ||
                    cudaMemcpy(d_s + row_off * n_blk16, tmp.data(), exp_s, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "glimmer_dflash2: failed loading NVFP4 scale '" + pfx + "'";
                    return false;
                }
                float s2_val = 1.0f;
                if (!reader.read_scalar_f32(s2i, s2_val) || !std::isfinite(s2_val)) {
                    err = "glimmer_dflash2: invalid NVFP4 weight_scale_2 for '" + pfx + "'";
                    return false;
                }
                seg_s2[i] = s2_val;
                row_off  += segs[i].rows;
            }

            bool shared_s2 = true;
            for (size_t i = 1u; i < segs.size(); ++i) {
                if (!scale2_matches(seg_s2[0], seg_s2[i])) { shared_s2 = false; break; }
            }
            float* d_row_s2  = nullptr;
            float  scalar_s2 = seg_s2[0];
            if (!shared_s2) {
                std::vector<float> h_row_s2(total_rows, 1.0f);
                size_t r0 = 0u;
                for (size_t i = 0u; i < segs.size(); ++i) {
                    std::fill(h_row_s2.begin() + static_cast<ptrdiff_t>(r0),
                              h_row_s2.begin() + static_cast<ptrdiff_t>(r0 + segs[i].rows),
                              seg_s2[i]);
                    r0 += segs[i].rows;
                }
                if (!alloc_gpu(d_row_s2, total_rows, /*is_weight=*/true) ||
                    cudaMemcpy(d_row_s2, h_row_s2.data(), total_rows * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "glimmer_dflash2: failed allocating row_scale2 for '" + segs[0].prefix + "'";
                    return false;
                }
                scalar_s2 = 1.0f;
            }

            out.format      = GLIMMER_WEIGHT_NVFP4;
            out.rows        = total_rows;
            out.cols        = cols;
            out.data        = d_w;
            out.scale       = d_s;
            out.scale_f32   = d_row_s2;
            out.scale2      = scalar_s2;
            out.input_scale = 0.0f;
            return true;
        }

        /* Native BF16 path */
        __nv_bfloat16* d_bf16 = nullptr;
        if (!alloc_gpu(d_bf16, static_cast<size_t>(total_rows) * cols, /*is_weight=*/true)) {
            err = "glimmer_dflash2: cudaMalloc failed for BF16 linear '" + segs[0].prefix + "'";
            return false;
        }
        size_t row_off = 0u;
        std::vector<uint16_t> host_bf16;
        for (const auto& sg : segs) {
            const StTensorInfo* wi = find_t(sg.prefix + ".weight");
            if (!wi || wi->numel() != static_cast<size_t>(sg.rows) * cols) {
                err = "glimmer_dflash2: missing or mismatched BF16 linear '" + sg.prefix + ".weight'";
                return false;
            }
            if (!reader.read_as_bf16_u16(wi, host_bf16) ||
                cudaMemcpy(d_bf16 + row_off * cols, host_bf16.data(),
                           static_cast<size_t>(sg.rows) * cols * sizeof(uint16_t),
                           cudaMemcpyHostToDevice) != cudaSuccess) {
                err = "glimmer_dflash2: failed loading BF16 linear '" + sg.prefix + ".weight'";
                return false;
            }
            row_off += sg.rows;
        }

        out.format      = GLIMMER_WEIGHT_BF16;
        out.rows        = total_rows;
        out.cols        = cols;
        out.data        = d_bf16;
        out.scale       = nullptr;
        out.scale_f32   = nullptr;
        out.scale2      = 1.0f;
        out.input_scale = 0.0f;
        return true;
    }

    void free_all() {
        if (own_stream && stream) {
            (void)cudaStreamSynchronize(stream);
        }
        invalidate_draft_graph();
        if (graph_capture_stream) {
            (void)cudaStreamDestroy(graph_capture_stream);
            graph_capture_stream = nullptr;
        }
        draft_graph_failed = false;
        for (void* p : owned_gpu_allocs) {
            if (p) cudaFree(p);
        }
        owned_gpu_allocs.clear();
        if (own_cublas && cublas) {
            cublasDestroy(cublas);
        }
        if (own_stream && stream) {
            cudaStreamDestroy(stream);
        }
        cublas     = nullptr;
        stream     = nullptr;
        own_cublas = false;
        own_stream = false;
        layers.clear();
        gpu_weight_bytes  = 0u;
        gpu_scratch_bytes = 0u;
        loaded = false;
    }

    ~Impl() { free_all(); }
};

/* ============================================================================
 * 11. Public Config Parser & Model Lifecycle
 * ============================================================================ */

bool glimmer_dflash2_load_config_json(const std::string& draft_dir_or_file,
                                      GlimmerDFlash2Config& out_cfg,
                                      std::string& err) {
    out_cfg = GlimmerDFlash2Config{};
    std::string cfg_path = draft_dir_or_file;
    if (dir_exists(draft_dir_or_file)) {
        cfg_path = draft_dir_or_file + "/config.json";
    }
    if (!file_exists_reg(cfg_path)) {
        err = "glimmer_dflash2: config.json not found at " + cfg_path;
        return false;
    }

    std::string raw;
    if (!read_text_file(cfg_path, raw)) {
        err = "glimmer_dflash2: failed to read " + cfg_path;
        return false;
    }

    sparkles::JsonValue root;
    std::string jerr;
    if (!sparkles::JsonParser::parse(raw, root, &jerr) || !root.is_object()) {
        err = "glimmer_dflash2: invalid JSON in " + cfg_path + ": " + jerr;
        return false;
    }

    out_cfg.hidden_size         = json_u32(&root, "hidden_size", out_cfg.hidden_size);
    out_cfg.intermediate_size   = json_u32(&root, "intermediate_size", out_cfg.intermediate_size);
    out_cfg.num_hidden_layers   = json_u32(&root, "num_hidden_layers", out_cfg.num_hidden_layers);
    out_cfg.num_attention_heads = json_u32(&root, "num_attention_heads", out_cfg.num_attention_heads);
    out_cfg.num_key_value_heads = json_u32(&root, "num_key_value_heads", out_cfg.num_key_value_heads);
    out_cfg.head_dim            = json_u32(&root, "head_dim", out_cfg.head_dim);
    out_cfg.vocab_size          = json_u32(&root, "vocab_size", out_cfg.vocab_size);
    out_cfg.num_target_layers   = json_u32(&root, "num_target_layers", out_cfg.num_target_layers);
    out_cfg.sliding_window      = json_u32(&root, "sliding_window", out_cfg.sliding_window);
    out_cfg.use_sliding_window  = json_bool(&root, "use_sliding_window", out_cfg.use_sliding_window);
    out_cfg.is_causal           = json_bool(&root, "is_causal", out_cfg.is_causal);
    out_cfg.rms_norm_eps        = json_f32(&root, "rms_norm_eps", out_cfg.rms_norm_eps);
    out_cfg.bos_token_id        = json_i32(&root, "bos_token_id", out_cfg.bos_token_id);
    out_cfg.pad_token_id        = json_i32(&root, "pad_token_id", out_cfg.pad_token_id);

    /* RoPE theta: check nested `rope_parameters.rope_theta` first, then root `rope_theta` */
    if (const sparkles::JsonValue* rp = root.get("rope_parameters"); rp && rp->is_object()) {
        out_cfg.rope_theta = json_f32(rp, "rope_theta", out_cfg.rope_theta);
    }
    out_cfg.rope_theta = json_f32(&root, "rope_theta", out_cfg.rope_theta);

    /* EOS token IDs (scalar or array) */
    if (const sparkles::JsonValue* ev = root.get("eos_token_id")) {
        std::vector<int32_t> eos;
        if (ev->is_number()) {
            int64_t iv = 0;
            if (ev->try_int64(iv)) eos.push_back(static_cast<int32_t>(iv));
        } else if (ev->is_array()) {
            for (const auto& item : ev->arr) {
                int64_t iv = 0;
                if (item.try_int64(iv)) eos.push_back(static_cast<int32_t>(iv));
            }
        }
        if (!eos.empty()) out_cfg.eos_token_ids = std::move(eos);
    }

    /* Root-level logit overrides (overridden by dflash_config if present) */
    out_cfg.output_multiplier = json_f32(&root, "output_multiplier", out_cfg.output_multiplier,
                                         &out_cfg.has_output_multiplier);
    out_cfg.final_logit_softcapping = json_f32(&root, "final_logit_softcapping", out_cfg.final_logit_softcapping,
                                               &out_cfg.has_logit_softcapping);

    /* `dflash_config` section */
    if (const sparkles::JsonValue* dc = root.get("dflash_config"); dc && dc->is_object()) {
        out_cfg.block_size       = json_u32(dc, "block_size", out_cfg.block_size);
        out_cfg.mask_token_id    = json_i32(dc, "mask_token_id", out_cfg.mask_token_id);
        out_cfg.conv_kernel_size = json_u32(dc, "conv_kernel_size", out_cfg.conv_kernel_size);
        out_cfg.conv_group_size  = json_u32(dc, "conv_group_size", out_cfg.conv_group_size);
        out_cfg.selector_rank    = json_u32(dc, "selector_rank", out_cfg.selector_rank);
        out_cfg.selector_top_k   = json_u32(dc, "selector_top_k", out_cfg.selector_top_k);
        out_cfg.shift_label      = json_bool(dc, "shift_label", out_cfg.shift_label);
        out_cfg.output_multiplier = json_f32(dc, "output_multiplier", out_cfg.output_multiplier,
                                             &out_cfg.has_output_multiplier);
        out_cfg.final_logit_softcapping = json_f32(dc, "final_logit_softcapping", out_cfg.final_logit_softcapping,
                                                   &out_cfg.has_logit_softcapping);
        if (const sparkles::JsonValue* tl = dc->get("target_layer_ids"); tl && tl->is_array()) {
            std::vector<uint32_t> ids;
            for (const auto& item : tl->arr) {
                int64_t iv = 0;
                if (item.try_int64(iv) && iv >= 0) ids.push_back(static_cast<uint32_t>(iv));
            }
            if (!ids.empty()) out_cfg.target_layer_ids = std::move(ids);
        }
    }

    /* `quantization_config` section */
    if (const sparkles::JsonValue* qc = root.get("quantization_config"); qc && qc->is_object()) {
        if (const sparkles::JsonValue* qa = qc->get("quant_algo"); qa && qa->is_string()) {
            if (qa->sval.find("NVFP4") != std::string::npos) {
                out_cfg.is_nvfp4 = true;
            }
        }
        out_cfg.quant_group_size = json_u32(qc, "group_size", out_cfg.quant_group_size);
    }

    /* Validate bounds */
    if (out_cfg.target_layer_ids.empty() || out_cfg.target_layer_ids.size() > GLIMMER_DFLASH2_MAX_TAPS) {
        err = "glimmer_dflash2: invalid target_layer_ids count";
        return false;
    }
    if (out_cfg.num_hidden_layers == 0u || out_cfg.num_hidden_layers > GLIMMER_DFLASH2_MAX_LAYERS) {
        err = "glimmer_dflash2: unsupported num_hidden_layers=" + std::to_string(out_cfg.num_hidden_layers);
        return false;
    }
    if (out_cfg.block_size < 2u || out_cfg.block_size > GLIMMER_DFLASH2_MAX_BLOCK) {
        err = "glimmer_dflash2: unsupported block_size=" + std::to_string(out_cfg.block_size);
        return false;
    }
    if (out_cfg.head_dim != 128u) {
        err = "glimmer_dflash2: unsupported head_dim=" + std::to_string(out_cfg.head_dim) + " (expected 128)";
        return false;
    }
    if (out_cfg.num_key_value_heads == 0u || (out_cfg.num_attention_heads % out_cfg.num_key_value_heads) != 0u) {
        err = "glimmer_dflash2: num_attention_heads must be a multiple of num_key_value_heads";
        return false;
    }
    if (out_cfg.selector_rank == 0u || out_cfg.selector_rank > GLIMMER_DFLASH2_MAX_RANK ||
        out_cfg.selector_top_k == 0u || out_cfg.selector_top_k > GLIMMER_DFLASH2_MAX_TOPK) {
        err = "glimmer_dflash2: unsupported selector_rank/top_k";
        return false;
    }
    if (out_cfg.conv_kernel_size > 0u &&
        (out_cfg.conv_group_size == 0u || (out_cfg.hidden_size % out_cfg.conv_group_size) != 0u)) {
        err = "glimmer_dflash2: hidden_size must be divisible by conv_group_size";
        return false;
    }
    return true;
}

GlimmerDFlash2Model::GlimmerDFlash2Model() : impl_(std::make_unique<Impl>()) {}
GlimmerDFlash2Model::~GlimmerDFlash2Model() = default;

bool GlimmerDFlash2Model::is_loaded() const            { return impl_ && impl_->loaded; }
const GlimmerDFlash2Config& GlimmerDFlash2Model::config() const { return impl_->cfg; }
uint32_t GlimmerDFlash2Model::max_batch() const        { return impl_ ? impl_->max_batch : 0u; }
uint32_t GlimmerDFlash2Model::ring_slots() const       { return impl_ ? impl_->ring_slots : 0u; }
size_t   GlimmerDFlash2Model::gpu_weight_bytes() const { return impl_ ? impl_->gpu_weight_bytes : 0u; }
size_t   GlimmerDFlash2Model::gpu_total_bytes() const  {
    return impl_ ? (impl_->gpu_weight_bytes + impl_->gpu_scratch_bytes) : 0u;
}
size_t   GlimmerDFlash2Model::session_kv_ring_bytes() const {
    return (impl_ && impl_->loaded) ? (impl_->session_ring_elems * sizeof(__nv_bfloat16)) : 0u;
}

const int32_t* GlimmerDFlash2Model::draft_tokens_dev() const { return impl_ ? impl_->d_draft_tokens : nullptr; }
const float*   GlimmerDFlash2Model::draft_probs_dev()  const { return impl_ ? impl_->d_draft_probs  : nullptr; }
const GlimmerDFlash2DraftDist* GlimmerDFlash2Model::draft_dists_dev() const {
    return impl_ ? impl_->d_draft_dists : nullptr;
}

void GlimmerDFlash2Model::unload() {
    if (impl_) impl_->free_all();
}

bool GlimmerDFlash2Model::load(const std::string& draft_dir,
                               std::string& err,
                               uint32_t max_batch,
                               uint32_t max_ctx,
                               cudaStream_t stream,
                               cublasHandle_t cublas) {
    unload();
    if (max_batch == 0u) max_batch = 1u;

    GlimmerDFlash2Config cfg{};
    if (!glimmer_dflash2_load_config_json(draft_dir, cfg, err)) return false;

    GlimmerSafetensorsReader reader;
    if (!reader.open(draft_dir, err)) return false;

    impl_->cfg       = cfg;
    impl_->max_batch = max_batch;
    impl_->ring_slots = cfg.ring_slots(max_ctx);

    if (stream != nullptr) {
        impl_->stream     = stream;
        impl_->own_stream = false;
    } else {
        if (cudaStreamCreateWithFlags(&impl_->stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "glimmer_dflash2: cudaStreamCreateWithFlags failed";
            impl_->free_all();
            return false;
        }
        impl_->own_stream = true;
    }

    if (cublas != nullptr) {
        impl_->cublas     = cublas;
        impl_->own_cublas = false;
    } else {
        if (cublasCreate(&impl_->cublas) != CUBLAS_STATUS_SUCCESS) {
            err = "glimmer_dflash2: cublasCreate failed";
            impl_->free_all();
            return false;
        }
        impl_->own_cublas = true;
    }

    const uint32_t H            = cfg.hidden_size;
    const uint32_t I            = cfg.intermediate_size;
    const uint32_t q_dim        = cfg.q_dim();
    const uint32_t kv_dim       = cfg.kv_dim();
    const uint32_t tap_cols     = cfg.num_taps() * H;
    const uint32_t conv_out     = cfg.conv_proj_out();
    const uint32_t num_draft    = cfg.num_draft();
    const uint32_t blk          = cfg.block_size;

    /* 1. Top-level weights */
    bool ok = true;
    ok = ok && impl_->load_linear(reader, {{"fc", H}}, tap_cols, impl_->fc, err);
    ok = ok && impl_->load_bf16_tensor(reader, "hidden_norm.weight", H, impl_->hidden_norm, err);
    ok = ok && impl_->load_bf16_tensor(reader, "norm.weight", H, impl_->final_norm, err);
    ok = ok && impl_->load_linear(reader, {{"candidate_selector.hidden_projection", cfg.selector_rank}},
                                  H, impl_->selector_proj, err);
    ok = ok && impl_->load_bf16_tensor(reader, "candidate_selector.predecessor_codebook",
                                       static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank,
                                       impl_->pred_codebook, err);
    ok = ok && impl_->load_bf16_tensor(reader, "candidate_selector.successor_codebook",
                                       static_cast<size_t>(cfg.vocab_size) * cfg.selector_rank,
                                       impl_->succ_codebook, err);

    /* 2. RoPE inv_freq table (FP64, head_dim / 2 = 64 entries) */
    if (ok) {
        std::vector<double> h_inv(cfg.head_dim / 2u, 0.0);
        for (uint32_t d = 0u; d < cfg.head_dim / 2u; ++d) {
            h_inv[d] = std::pow(static_cast<double>(cfg.rope_theta),
                                -2.0 * static_cast<double>(d) / static_cast<double>(cfg.head_dim));
        }
        if (!impl_->alloc_gpu(impl_->d_inv_freq_f64, h_inv.size(), /*is_weight=*/true) ||
            cudaMemcpy(impl_->d_inv_freq_f64, h_inv.data(), h_inv.size() * sizeof(double),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "glimmer_dflash2: failed uploading RoPE inv_freq table";
            ok  = false;
        }
    }

    /* 3. Per-session sliding-window KV ring allocation */
    const size_t layer_kv_elems = static_cast<size_t>(impl_->ring_slots) * kv_dim;
    impl_->session_ring_elems   = static_cast<size_t>(cfg.num_hidden_layers) * 2ull * layer_kv_elems;
    impl_->kv_ring_bytes        = static_cast<size_t>(max_batch) * impl_->session_ring_elems * sizeof(__nv_bfloat16);
    if (ok && !impl_->alloc_gpu(impl_->d_kv_ring_base,
                                static_cast<size_t>(max_batch) * impl_->session_ring_elems,
                                /*is_weight=*/false, /*zero_init=*/true)) {
        err = "glimmer_dflash2: failed allocating sliding-window KV ring";
        ok  = false;
    }

    /* 4. Load 5 drafter transformer layers */
    impl_->layers.resize(cfg.num_hidden_layers);
    for (uint32_t l = 0u; ok && l < cfg.num_hidden_layers; ++l) {
        Df2LayerWeights& ly = impl_->layers[l];
        const std::string pfx = "layers." + std::to_string(l) + ".";
        ok = ok && impl_->load_bf16_tensor(reader, pfx + "input_layernorm.weight", H, ly.input_layernorm, err);
        ok = ok && impl_->load_bf16_tensor(reader, pfx + "post_attention_layernorm.weight", H, ly.post_attention_layernorm, err);
        ok = ok && impl_->load_bf16_tensor(reader, pfx + "self_attn.q_norm.weight", cfg.head_dim, ly.q_norm, err);
        ok = ok && impl_->load_bf16_tensor(reader, pfx + "self_attn.k_norm.weight", cfg.head_dim, ly.k_norm, err);

        ok = ok && impl_->load_linear(
            reader,
            {{pfx + "self_attn.q_proj", q_dim},
             {pfx + "self_attn.k_proj", kv_dim},
             {pfx + "self_attn.v_proj", kv_dim}},
            H, ly.qkv_proj, err);

        if (ok) {
            /* Zero-copy KV alias into fused QKV weights */
            ly.kv_proj.format      = ly.qkv_proj.format;
            ly.kv_proj.rows        = 2u * kv_dim;
            ly.kv_proj.cols        = H;
            ly.kv_proj.scale2      = ly.qkv_proj.scale2;
            ly.kv_proj.scale_f32   = ly.qkv_proj.scale_f32 ? (ly.qkv_proj.scale_f32 + q_dim) : nullptr;
            ly.kv_proj.input_scale = 0.0f;
            if (ly.qkv_proj.format == GLIMMER_WEIGHT_NVFP4) {
                ly.kv_proj.data  = static_cast<uint8_t*>(ly.qkv_proj.data) + static_cast<size_t>(q_dim) * (H >> 1);
                ly.kv_proj.scale = ly.qkv_proj.scale + static_cast<size_t>(q_dim) * (H >> 4);
            } else {
                ly.kv_proj.data  = static_cast<__nv_bfloat16*>(ly.qkv_proj.data) + static_cast<size_t>(q_dim) * H;
                ly.kv_proj.scale = nullptr;
            }
        }

        ok = ok && impl_->load_linear(reader, {{pfx + "self_attn.o_proj", H}}, q_dim, ly.o_proj, err);
        ok = ok && impl_->load_linear(
            reader,
            {{pfx + "mlp.gate_proj", I}, {pfx + "mlp.up_proj", I}},
            H, ly.gate_up_proj, err);
        ok = ok && impl_->load_linear(reader, {{pfx + "mlp.down_proj", H}}, I, ly.down_proj, err);

        if (ok && cfg.conv_kernel_size > 0u) {
            const size_t base_elems = static_cast<size_t>(2u) * cfg.conv_kernel_size * H;
            ok = ok && impl_->load_bf16_tensor(reader, pfx + "attention_conv.base_kernel",
                                               base_elems, ly.attn_conv_base, err);
            ok = ok && impl_->load_linear(reader, {{pfx + "attention_conv.kernel_projection", conv_out}},
                                          H, ly.attn_conv_proj, err);
            ok = ok && impl_->load_bf16_tensor(reader, pfx + "mlp_conv.base_kernel",
                                               base_elems, ly.mlp_conv_base, err);
            ok = ok && impl_->load_linear(reader, {{pfx + "mlp_conv.kernel_projection", conv_out}},
                                          H, ly.mlp_conv_proj, err);
        }

        ly.k_ring = impl_->d_kv_ring_base + static_cast<size_t>(l) * 2ull * layer_kv_elems;
        ly.v_ring = ly.k_ring + layer_kv_elems;
    }

    reader.close(); /* Explicitly evicts any remaining page cache via POSIX_FADV_DONTNEED / MADV_DONTNEED */

    /* 5. Allocate reusable scratch buffers */
    const size_t max_rows      = static_cast<size_t>(max_batch) * blk;
    const size_t max_pred_rows = static_cast<size_t>(max_batch) * num_draft;
    const size_t deq_elems     = kDf2DequantMaxBytes / sizeof(__nv_bfloat16);
    impl_->dequant_elems       = deq_elems;

    if (ok) {
        bool sok = true;
        sok = sok && impl_->alloc_gpu(impl_->d_dequant_scratch, deq_elems, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ctx_proj, static_cast<size_t>(kDf2CtxChunkRows) * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ctx_h,    static_cast<size_t>(kDf2CtxChunkRows) * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ctx_kv,   static_cast<size_t>(kDf2CtxChunkRows) * (2u * kv_dim), false);

        sok = sok && impl_->alloc_gpu(impl_->d_residual,   max_rows * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_h,          max_rows * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_h_in,       max_rows * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_sub_out,    max_rows * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_conv_coeff, max_rows * std::max(1u, conv_out), false);
        sok = sok && impl_->alloc_gpu(impl_->d_qkv,        max_rows * (q_dim + 2u * kv_dim), false);
        sok = sok && impl_->alloc_gpu(impl_->d_q,          max_rows * q_dim, false);
        sok = sok && impl_->alloc_gpu(impl_->d_k,          max_rows * kv_dim, false);
        sok = sok && impl_->alloc_gpu(impl_->d_v,          max_rows * kv_dim, false);
        sok = sok && impl_->alloc_gpu(impl_->d_attn_out,   max_rows * q_dim, false);
        sok = sok && impl_->alloc_gpu(impl_->d_gate_up,    max_rows * (2u * I), false);
        sok = sok && impl_->alloc_gpu(impl_->d_mlp_act,    max_rows * I, false);
        sok = sok && impl_->alloc_gpu(impl_->d_pred_h,     max_pred_rows * H, false);
        sok = sok && impl_->alloc_gpu(impl_->d_h_sel,      max_pred_rows * cfg.selector_rank, false);

        sok = sok && impl_->alloc_gpu(impl_->d_stage_vals, static_cast<size_t>(num_draft) * kDf2TopkBlocks * cfg.selector_top_k, false);
        sok = sok && impl_->alloc_gpu(impl_->d_stage_ids,  static_cast<size_t>(num_draft) * kDf2TopkBlocks * cfg.selector_top_k, false);
        sok = sok && impl_->alloc_gpu(impl_->d_cand_ids,     max_pred_rows * cfg.selector_top_k, false);
        sok = sok && impl_->alloc_gpu(impl_->d_unary_logits, max_pred_rows * cfg.selector_top_k, false);

        sok = sok && impl_->alloc_gpu(impl_->d_block_ids,     max_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_anchor_tokens, max_batch, false);
        sok = sok && impl_->alloc_gpu(impl_->d_slot_ids,      max_batch, false);
        sok = sok && impl_->alloc_gpu(impl_->d_prefix_lens,   max_batch, false);
        sok = sok && impl_->alloc_gpu(impl_->d_draft_tokens,  max_pred_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_draft_probs,   max_pred_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_draft_dists,   max_pred_rows, false, /*zero_init=*/true);
        sok = sok && impl_->alloc_gpu(impl_->d_sampling,      max_batch, false);

        sok = sok && impl_->alloc_gpu(impl_->d_ver_accept,  max_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ver_bonus,   max_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ver_drafts,  max_pred_rows, false);
        sok = sok && impl_->alloc_gpu(impl_->d_eos_ids,     GLIMMER_DFLASH2_MAX_EOS, false);
        sok = sok && impl_->alloc_gpu(impl_->d_ver_results, max_batch, false);

        if (!sok) {
            err = "glimmer_dflash2: failed allocating GPU scratch buffers";
            ok  = false;
        }
    }

    if (!ok) {
        impl_->free_all();
        return false;
    }

    impl_->loaded = true;
    return true;
}

void GlimmerDFlash2Model::reset_session(uint32_t sess, cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || sess >= impl_->max_batch) return;
    cudaStream_t st = stream ? stream : impl_->stream;
    const size_t sess_bytes = impl_->session_ring_elems * sizeof(__nv_bfloat16);
    (void)cudaMemsetAsync(impl_->d_kv_ring_base + static_cast<size_t>(sess) * impl_->session_ring_elems,
                          0, sess_bytes, st);
}

void GlimmerDFlash2Model::reset_all(cudaStream_t stream) {
    if (!impl_ || !impl_->loaded) return;
    cudaStream_t st = stream ? stream : impl_->stream;
    (void)cudaMemsetAsync(impl_->d_kv_ring_base, 0, impl_->kv_ring_bytes, st);
}

bool GlimmerDFlash2Model::copy_session_kv_ring_to(uint32_t sess, void* dst_gpu, cudaStream_t stream) const {
    if (!impl_ || !impl_->loaded || !dst_gpu || sess >= impl_->max_batch) return false;
    cudaStream_t st = stream ? stream : impl_->stream;
    const size_t sess_bytes = impl_->session_ring_elems * sizeof(__nv_bfloat16);
    if (sess_bytes == 0u) return true;
    const __nv_bfloat16* src = impl_->d_kv_ring_base + static_cast<size_t>(sess) * impl_->session_ring_elems;
    return cudaMemcpyAsync(dst_gpu, src, sess_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
}

bool GlimmerDFlash2Model::copy_session_kv_ring_from(uint32_t sess, const void* src_gpu, cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || !src_gpu || sess >= impl_->max_batch) return false;
    cudaStream_t st = stream ? stream : impl_->stream;
    const size_t sess_bytes = impl_->session_ring_elems * sizeof(__nv_bfloat16);
    if (sess_bytes == 0u) return true;
    __nv_bfloat16* dst = impl_->d_kv_ring_base + static_cast<size_t>(sess) * impl_->session_ring_elems;
    return cudaMemcpyAsync(dst, src_gpu, sess_bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess;
}

void GlimmerDFlash2Model::capture_target_layer_tap(const __nv_bfloat16* d_layer_x,
                                                   __nv_bfloat16* d_taps,
                                                   uint32_t num_rows,
                                                   uint32_t hidden_size,
                                                   uint32_t num_taps,
                                                   uint32_t tap_slot,
                                                   cudaStream_t stream) {
    if (!d_layer_x || !d_taps || num_rows == 0u || hidden_size == 0u || tap_slot >= num_taps) return;
    const uint32_t units = ((hidden_size & 7u) == 0u) ? (hidden_size >> 3) : hidden_size;
    const dim3 grid((units + 255u) / 256u, num_rows);
    k_df2_capture_tap<<<grid, 256, 0, stream>>>(d_layer_x, d_taps, num_rows, hidden_size, num_taps, tap_slot);
}

bool GlimmerDFlash2Model::commit_target_taps(uint32_t sess,
                                             const __nv_bfloat16* d_taps,
                                             uint32_t num_rows,
                                             int64_t start_pos,
                                             cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || sess >= impl_->max_batch) return false;
    if (num_rows == 0u || !d_taps) return true;

    cudaStream_t st = stream ? stream : impl_->stream;
    const GlimmerDFlash2Config& cfg = impl_->cfg;
    const uint32_t H        = cfg.hidden_size;
    const uint32_t tap_cols = cfg.num_taps() * H;
    const size_t   sess_off = static_cast<size_t>(sess) * impl_->session_ring_elems;

    uint32_t skip = 0u;
    if (num_rows > impl_->ring_slots) {
        skip = num_rows - impl_->ring_slots;
    }

    for (uint32_t off = skip; off < num_rows; off += kDf2CtxChunkRows) {
        const uint32_t n = std::min(kDf2CtxChunkRows, num_rows - off);
        const __nv_bfloat16* taps_chunk = d_taps + static_cast<uint64_t>(off) * tap_cols;

        if (!impl_->linear_forward_bf16(taps_chunk, impl_->fc, impl_->d_ctx_proj, n, st)) return false;
        k_df2_rmsnorm_bf16<<<n, 256, 0, st>>>(impl_->d_ctx_proj, impl_->hidden_norm, impl_->d_ctx_h,
                                              n, H, cfg.rms_norm_eps);

        for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
            const Df2LayerWeights& ly = impl_->layers[l];
            if (!impl_->linear_forward_bf16(impl_->d_ctx_h, ly.kv_proj, impl_->d_ctx_kv, n, st)) return false;
            k_df2_commit_ctx_kv_ring_d128<<<dim3(n, cfg.num_key_value_heads), 64, 0, st>>>(
                impl_->d_ctx_kv, ly.k_norm, impl_->d_inv_freq_f64,
                ly.k_ring + sess_off, ly.v_ring + sess_off,
                start_pos + static_cast<int64_t>(off), n,
                cfg.num_key_value_heads, impl_->ring_slots, cfg.rms_norm_eps);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}

bool GlimmerDFlash2Model::draft_block_batch(uint32_t B,
                                            const uint32_t* h_slot_ids,
                                            const int32_t* h_anchor_tokens,
                                            const int64_t* h_prefix_lens,
                                            const GlimmerDFlash2TargetRef& target,
                                            const GlimmerSamplingParams* h_sampling,
                                            const uint32_t* d_seen_masks,
                                            uint32_t mask_words,
                                            int32_t* h_out_draft_tokens,
                                            float* h_out_draft_probs,
                                            GlimmerDFlash2DraftDist* d_out_dists,
                                            cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || B == 0u || B > impl_->max_batch) return false;
    if (!h_anchor_tokens || !h_prefix_lens || !target.lm_head.data) return false;

    cudaStream_t st = stream ? stream : impl_->stream;
    const GlimmerDFlash2Config& cfg = impl_->cfg;
    const uint32_t blk          = cfg.block_size;
    const uint32_t num_draft    = cfg.num_draft();
    const uint32_t T            = B * blk;
    const uint32_t M_pred       = B * num_draft;
    const uint32_t V            = (target.vocab_size > 0u) ? target.vocab_size : cfg.vocab_size;
    const float    out_mult     = cfg.has_output_multiplier ? cfg.output_multiplier : target.output_multiplier;
    const float    softcap      = cfg.has_logit_softcapping ? cfg.final_logit_softcapping : target.final_logit_softcapping;

    /* 1. Prepare block IDs [anchor, mask, ..., mask], slot_ids, prefix_lens, sampling */
    std::vector<int32_t>  h_block_ids(T, cfg.mask_token_id);
    std::vector<uint32_t> h_slots(B, 0u);
    for (uint32_t b = 0u; b < B; ++b) {
        h_block_ids[b * blk] = h_anchor_tokens[b];
        h_slots[b]           = h_slot_ids ? h_slot_ids[b] : b;
        if (h_slots[b] >= impl_->max_batch) return false;
    }
    if (cudaMemcpyAsync(impl_->d_block_ids, h_block_ids.data(), T * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_anchor_tokens, h_anchor_tokens, B * sizeof(int32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_slot_ids, h_slots.data(), B * sizeof(uint32_t), cudaMemcpyHostToDevice, st) != cudaSuccess ||
        cudaMemcpyAsync(impl_->d_prefix_lens, h_prefix_lens, B * sizeof(int64_t), cudaMemcpyHostToDevice, st) != cudaSuccess) {
        return false;
    }

    const GlimmerSamplingParams* d_sp = nullptr;
    if (h_sampling != nullptr) {
        if (cudaMemcpyAsync(impl_->d_sampling, h_sampling, B * sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_sp = impl_->d_sampling;
    }

    GlimmerDFlash2DraftDist* dist_dst = d_out_dists ? d_out_dists : impl_->d_draft_dists;

    /* 2-6. Execute full B==1 block forward + lm_head Top-K + selector walk via cached CUDA Graph
     *      when blk <= 16 (zero cuBLAS calls -> 100% capturable!), with clean eager fallback. */
    bool launched_graph = false;
    if (B == 1u && blk <= 16u && !impl_->draft_graph_failed) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        const bool stream_free =
            (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess) &&
            (cap_status == cudaStreamCaptureStatusNone);
        if (stream_free) {
            Impl::DraftGraphKey key{};
            key.embed_format = target.embed_format;
            key.embed_w      = (target.embed_format == GLIMMER_WEIGHT_NVFP4)
                                   ? static_cast<const void*>(target.d_embed_nvfp4_w)
                                   : static_cast<const void*>(target.d_embed_bf16);
            key.embed_s      = target.d_embed_nvfp4_s;
            key.embed_s2     = target.embed_nvfp4_s2;
            key.lm_format    = target.lm_head.format;
            key.lm_w         = target.lm_head.data;
            key.lm_s         = target.lm_head.scale;
            key.lm_row_s2    = target.lm_head.scale_f32;
            key.lm_s2        = target.lm_head.scale2;
            key.out_mult     = out_mult;
            key.softcap      = softcap;
            key.seen_masks   = d_seen_masks;
            key.mask_words   = mask_words;
            key.vocab_size   = V;
            key.has_sampling = (d_sp != nullptr);
            key.dist_dst     = dist_dst;

            if (!impl_->draft_graph_exec || !(impl_->draft_graph_key == key)) {
                impl_->invalidate_draft_graph();
                if (!impl_->graph_capture_stream) {
                    (void)cudaStreamCreateWithFlags(&impl_->graph_capture_stream, cudaStreamNonBlocking);
                }
                if (impl_->graph_capture_stream) {
                    cudaStream_t cap_st = impl_->graph_capture_stream;
                    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                        const bool enq_ok = impl_->enqueue_draft_body(
                            1u, target, d_sp, d_seen_masks, mask_words, dist_dst, out_mult, softcap, V, cap_st);
                        const cudaError_t ce = cudaStreamEndCapture(cap_st, &impl_->draft_graph);
                        if (enq_ok && ce == cudaSuccess && impl_->draft_graph &&
                            cudaGraphInstantiate(&impl_->draft_graph_exec, impl_->draft_graph, 0) == cudaSuccess &&
                            impl_->draft_graph_exec) {
                            (void)cudaGraphUpload(impl_->draft_graph_exec, st);
                            impl_->draft_graph_key = key;
                        } else {
                            impl_->invalidate_draft_graph();
                            cudaGetLastError();
                            impl_->draft_graph_failed = true;
                        }
                    } else {
                        cudaGetLastError();
                        impl_->draft_graph_failed = true;
                    }
                } else {
                    impl_->draft_graph_failed = true;
                }
            }

            if (impl_->draft_graph_exec) {
                if (cudaGraphLaunch(impl_->draft_graph_exec, st) != cudaSuccess) {
                    return false;
                }
                launched_graph = true;
            }
        }
    }

    if (!launched_graph) {
        if (!impl_->enqueue_draft_body(B, target, d_sp, d_seen_masks, mask_words, dist_dst, out_mult, softcap, V, st)) {
            return false;
        }
    }

    if (h_out_draft_tokens != nullptr) {
        if (cudaMemcpyAsync(h_out_draft_tokens, impl_->d_draft_tokens, M_pred * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
    }
    if (h_out_draft_probs != nullptr) {
        if (cudaMemcpyAsync(h_out_draft_probs, impl_->d_draft_probs, M_pred * sizeof(float),
                            cudaMemcpyDeviceToHost, st) != cudaSuccess) {
            return false;
        }
    }
    if (h_out_draft_tokens != nullptr || h_out_draft_probs != nullptr) {
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool GlimmerDFlash2Model::draft_block(uint32_t sess,
                                      int32_t anchor_token,
                                      int64_t prefix_len,
                                      const __nv_bfloat16* d_new_taps,
                                      uint32_t num_new_taps,
                                      int64_t taps_start_pos,
                                      const GlimmerDFlash2TargetRef& target,
                                      const GlimmerSamplingParams* sampling,
                                      const uint32_t* d_seen_mask,
                                      uint32_t mask_words,
                                      int32_t* h_out_draft_tokens,
                                      float* h_out_draft_probs,
                                      uint32_t* out_num_draft,
                                      GlimmerDFlash2DraftDist* d_out_dists,
                                      cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || sess >= impl_->max_batch) return false;
    cudaStream_t st = stream ? stream : impl_->stream;
    if (d_new_taps != nullptr && num_new_taps > 0u) {
        if (!commit_target_taps(sess, d_new_taps, num_new_taps, taps_start_pos, st)) return false;
    }
    if (out_num_draft != nullptr) *out_num_draft = impl_->cfg.num_draft();
    return draft_block_batch(1u, &sess, &anchor_token, &prefix_len, target,
                             sampling, d_seen_mask, mask_words,
                             h_out_draft_tokens, h_out_draft_probs, d_out_dists, st);
}

bool GlimmerDFlash2Model::verify_and_accept_device(uint32_t B,
                                                   uint32_t num_draft,
                                                   const float* d_target_logits,
                                                   const int32_t* d_draft_tokens,
                                                   const GlimmerDFlash2DraftDist* d_draft_dists,
                                                   const GlimmerSamplingParams* d_sampling,
                                                   uint32_t* d_seen_masks,
                                                   const uint32_t* d_slot_ids,
                                                   uint32_t mask_words,
                                                   const int32_t* d_eos_ids,
                                                   uint32_t num_eos,
                                                   GlimmerDFlash2VerifyResult* d_results,
                                                   cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || B == 0u || B > impl_->max_batch) return false;
    if (num_draft == 0u || num_draft > GLIMMER_DFLASH2_MAX_DRAFT || !d_target_logits || !d_draft_tokens || !d_results) {
        return false;
    }

    cudaStream_t st = stream ? stream : impl_->stream;
    const uint32_t W = num_draft + 1u;
    const uint32_t V = impl_->cfg.vocab_size;

    const GlimmerDFlash2DraftDist* dists = d_draft_dists ? d_draft_dists : impl_->d_draft_dists;

    k_df2_verify_step_dist<<<dim3(W, B), 256, 0, st>>>(
        d_target_logits, d_draft_tokens, dists, d_sampling,
        d_seen_masks, d_slot_ids, mask_words,
        num_draft, V, impl_->d_ver_accept, impl_->d_ver_bonus);

    k_df2_verify_accept<<<B, 32, 0, st>>>(
        impl_->d_ver_accept, impl_->d_ver_bonus, d_draft_tokens,
        d_seen_masks, d_slot_ids, mask_words,
        d_eos_ids, num_eos, num_draft, V, d_results);

    return cudaGetLastError() == cudaSuccess;
}

bool GlimmerDFlash2Model::verify_and_accept(uint32_t B,
                                            uint32_t num_draft,
                                            const float* d_target_logits,
                                            const int32_t* h_draft_tokens,
                                            const GlimmerDFlash2DraftDist* d_draft_dists,
                                            const GlimmerSamplingParams* h_sampling,
                                            uint32_t* d_seen_masks,
                                            const uint32_t* h_slot_ids,
                                            uint32_t mask_words,
                                            const int32_t* eos_ids,
                                            uint32_t num_eos,
                                            GlimmerDFlash2VerifyResult* h_results,
                                            cudaStream_t stream) {
    if (!impl_ || !impl_->loaded || B == 0u || B > impl_->max_batch || !h_results) return false;
    if (num_draft == 0u || num_draft > GLIMMER_DFLASH2_MAX_DRAFT || !d_target_logits) return false;

    cudaStream_t st = stream ? stream : impl_->stream;
    const int32_t* d_drafts = impl_->d_draft_tokens;
    if (h_draft_tokens != nullptr) {
        if (cudaMemcpyAsync(impl_->d_ver_drafts, h_draft_tokens,
                            static_cast<size_t>(B) * num_draft * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_drafts = impl_->d_ver_drafts;
    }

    const GlimmerSamplingParams* d_sp = nullptr;
    if (h_sampling != nullptr) {
        if (cudaMemcpyAsync(impl_->d_sampling, h_sampling, B * sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_sp = impl_->d_sampling;
    }

    const uint32_t* d_slots = nullptr;
    if (h_slot_ids != nullptr) {
        if (cudaMemcpyAsync(impl_->d_slot_ids, h_slot_ids, B * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
        d_slots = impl_->d_slot_ids;
    }

    int32_t h_eos_buf[GLIMMER_DFLASH2_MAX_EOS]{};
    uint32_t n_eos = 0u;
    if (eos_ids != nullptr && num_eos > 0u) {
        n_eos = std::min(num_eos, GLIMMER_DFLASH2_MAX_EOS);
        for (uint32_t i = 0u; i < n_eos; ++i) h_eos_buf[i] = eos_ids[i];
    } else if (eos_ids == nullptr) {
        n_eos = static_cast<uint32_t>(std::min<size_t>(impl_->cfg.eos_token_ids.size(), GLIMMER_DFLASH2_MAX_EOS));
        for (uint32_t i = 0u; i < n_eos; ++i) h_eos_buf[i] = impl_->cfg.eos_token_ids[i];
    }
    if (n_eos > 0u) {
        if (cudaMemcpyAsync(impl_->d_eos_ids, h_eos_buf, n_eos * sizeof(int32_t),
                            cudaMemcpyHostToDevice, st) != cudaSuccess) {
            return false;
        }
    }

    if (!verify_and_accept_device(B, num_draft, d_target_logits, d_drafts, d_draft_dists, d_sp,
                                  d_seen_masks, d_slots, mask_words,
                                  (n_eos > 0u) ? impl_->d_eos_ids : nullptr, n_eos,
                                  impl_->d_ver_results, st)) {
        return false;
    }

    if (cudaMemcpyAsync(h_results, impl_->d_ver_results, B * sizeof(GlimmerDFlash2VerifyResult),
                        cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return false;
    }
    return cudaStreamSynchronize(st) == cudaSuccess;
}

} /* namespace glimmer */
} /* namespace sparkles */
