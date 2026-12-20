/*
 * Inkling-2-Mini Exact 2-Stage Greedy Target lm_head (Q2 Screening + Exact Target Rescore)
 * with SM121 INT8 blk-128 exact-rescore/builder extension and zero-sync CUDA-Graph-safe
 * GPU conditional exact fallback.
 */

#include "inkling2_lm_head_q2.h"
#include "core/lm_head_q2.cuh"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace sparkles {
namespace sm121 {
namespace lm_head_q2 {

/* Symmetric Block-128 INT8 exact target unembed weight view for Inkling-2-Mini (--dense-int8):
 *   W_hat[r, 128*b + j] = int8(data[r, 128*b + j]) * scales[r, b] */
struct Int8Blk128WeightView {
    const int8_t* data;   /* [V, H] symmetric int8 row-major, 16-byte aligned */
    const float*  scales; /* [V, H / 128] FP32 per-block-128 scales */
    uint32_t      V;
    uint32_t      H;      /* Must be a multiple of 128 */
};

namespace detail {

__device__ __forceinline__ uint32_t ld_cs_u32_ink2(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float int8_quad_dot_f4(uint32_t qw, const float4& xv) {
    const float q0 = (float)(int32_t)(int8_t)(qw & 0xFFu);
    const float q1 = (float)(int32_t)(int8_t)((qw >> 8) & 0xFFu);
    const float q2 = (float)(int32_t)(int8_t)((qw >> 16) & 0xFFu);
    const float q3 = (float)(int32_t)(int8_t)(qw >> 24);
    return fmaf(q0, xv.x, fmaf(q1, xv.y, fmaf(q2, xv.z, q3 * xv.w)));
}

/* 32 lanes x 4 int8/lane = 1 exact block-128 per warp iteration:
 * 100% coalesced 128B warp burst, 1 broadcast scale read, zero intra-loop shuffles. */
template <typename ActT>
__device__ __forceinline__ float exact_row_dot_int8_blk128(
    const Int8Blk128WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint32_t n_blk128 = w.H >> 7;
    const int8_t*  wp       = w.data   + (uint64_t)row * w.H;
    const float*   sp       = w.scales + (uint64_t)row * n_blk128;
    float acc = 0.0f;
    for (uint32_t blk = 0u; blk < n_blk128; ++blk) {
        const uint32_t k  = (blk << 7) + (lane << 2);
        const uint32_t qw = ld_cs_u32_ink2(wp + k);
        const float4   xv = load_act_f4<ActT>(x_row + k);
        const float    sc = __ldg(sp + blk);
        acc = fmaf(int8_quad_dot_f4(qw, xv), sc, acc);
    }
    return warp_sum(acc);
}

template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Int8Blk128WeightView, __nv_bfloat16>(
    const Int8Blk128WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_int8_blk128(w, x_row, row, lane);
}

/* On-GPU packed warp-coalesced Q2 screening table builder for symmetric blk-128 INT8.
 * Layout matches k_build_q2_table in src/core/lm_head_q2.cuh identically. */
__global__ void __launch_bounds__(256) k_build_q2_from_int8_blk128(
    const int8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    uint32_t* __restrict__ dst_codes,
    __half2* __restrict__ dst_meta,
    uint32_t V,
    uint32_t H)
{
    const uint32_t n_blocks      = H >> 5;
    const uint32_t n_blk128      = H >> 7;
    const uint32_t num_row_tiles = (V + 15u) >> 4;
    const uint32_t tid           = threadIdx.x;
    const uint32_t warp          = tid >> 5; /* 0..7 */
    const uint32_t lane          = tid & 31u;

    __shared__ uint32_t s_codes[256]; /* 1024 B */
    __shared__ __half2  s_meta[128];  /*  512 B */

    auto quant_block32 = [&](uint32_t row, uint32_t blk,
                             uint32_t& out_bits, __half2& out_meta) {
        if (row >= V) {
            out_bits = 0u;
            out_meta = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
            return;
        }
        const uint64_t gb       = (uint64_t)row * (uint64_t)n_blocks + (uint64_t)blk;
        const uint64_t elem_idx = (gb << 5) + lane;
        const float    sc128    = w_scales[(uint64_t)row * (uint64_t)n_blk128 + (uint64_t)(blk >> 2)];
        float v = (float)w_data[elem_idx] * sc128;

        v = fminf(fmaxf(v, -65000.0f), 65000.0f);
        const float w_min   = warp_min(v);
        const float w_max   = warp_max(v);
        const float scale_f = (w_max - w_min) * (1.0f / 3.0f);

        const __half scale_h = __float2half_rn(scale_f);
        const __half min_h   = __float2half_rn(w_min);
        const float  scale_q = __half2float(scale_h);
        const float  min_q   = __half2float(min_h);

        uint32_t q = 0u;
        if (scale_q > 0.0f) {
            const float qf = fminf(fmaxf((v - min_q) * fast_rcp_f32(scale_q), 0.0f), 3.0f);
            q = (uint32_t)__float2int_rn(qf);
        }

        const uint32_t jj    = lane & 15u;
        const uint32_t shift = ((jj & 1u) << 4) | ((jj >> 1) << 1);
        uint32_t bits = q << shift;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            bits |= __shfl_xor_sync(0xffffffffu, bits, off);
        }
        out_bits = bits;
        out_meta = __halves2half2(scale_h, min_h);
    };

    for (uint32_t rt = blockIdx.x; rt < num_row_tiles; rt += gridDim.x) {
        const uint32_t r_base     = rt << 4;
        uint32_t*      tile_codes = dst_codes + (uint64_t)rt * (uint64_t)H;
        __half2*       tile_meta  = dst_meta  + (uint64_t)rt * (uint64_t)(H >> 1);

        /* Main K_TILE = 256 loop */
        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            const uint32_t b_base = k0 >> 5;
            const uint32_t t_dst  = warp >> 1; /* 0..3 */
            const uint32_t sub    = warp & 1u; /* 0..1 */

            for (uint32_t r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint32_t row = r_base + r_loc;
                uint32_t bits = 0u;
                __half2  mh2{};
                quant_block32(row, b_base + warp, bits, mh2);

                const uint32_t g_dst    = r_loc & 7u;
                const uint32_t half_dst = r_loc >> 3;
                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_slot   = (lane_dst << 3) + (half_dst << 2) + (sub << 1);
                if (lane == 0u) {
                    s_codes[c_slot + 0u] = bits;
                    s_meta[(lane_dst << 2) + (half_dst << 1) + sub] = mh2;
                } else if (lane == 16u) {
                    s_codes[c_slot + 1u] = bits;
                }
            }
            __syncthreads();

            tile_codes[k0 + tid] = s_codes[tid];
            if (tid < 128u) {
                tile_meta[(k0 >> 1) + tid] = s_meta[tid];
            }
            __syncthreads();
        }

        /* Optional K_TAIL = 128 tile when H % 256 == 128 */
        if (k0 < H) {
            const uint32_t b_base = k0 >> 5;
            const uint32_t r_pair = warp >> 2; /* 0..1 */
            const uint32_t t_dst  = warp & 3u; /* 0..3 */

            for (uint32_t r_step = 0u; r_step < 16u; r_step += 2u) {
                const uint32_t r_loc = r_step + r_pair;
                const uint32_t row   = r_base + r_loc;
                uint32_t bits = 0u;
                __half2  mh2{};
                quant_block32(row, b_base + t_dst, bits, mh2);

                const uint32_t g_dst    = r_loc & 7u;
                const uint32_t half_dst = r_loc >> 3;
                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_slot   = (lane_dst << 2) + (half_dst << 1);
                if (lane == 0u) {
                    s_codes[c_slot + 0u] = bits;
                    s_meta[(lane_dst << 1) + half_dst] = mh2;
                } else if (lane == 16u) {
                    s_codes[c_slot + 1u] = bits;
                }
            }
            __syncthreads();

            if (tid < 128u) {
                tile_codes[k0 + tid] = s_codes[tid];
            }
            if (tid < 64u) {
                tile_meta[(k0 >> 1) + tid] = s_meta[tid];
            }
            __syncthreads();
        }
    }
}

/* GPU-side conditional exact fallback (Stage 1: 48 CTAs x 256 th per token).
 * Exits immediately on CTA entry with ZERO weight DRAM reads when fallback_flags[t] == 0.
 * When fallback_flags[t] != 0, scans all V rows using exact_row_dot_dispatch so d_tok_out[t]
 * is 100% exact inside captured CUDA Graphs with zero host syncs and zero rollback hazards. */
template <typename WeightViewT>
__global__ void __launch_bounds__(256) k_q2_fallback_exact_stage1(
    WeightViewT w,
    const __nv_bfloat16* __restrict__ x,
    const uint32_t* __restrict__ fallback_flags,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    uint32_t T)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    if (fallback_flags[t] == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* x_row = x + (uint64_t)t * w.H;

    float   best_v = -FLT_MAX;
    int32_t best_i = INT32_MAX;

    const uint32_t r_start = blockIdx.x * 8u + warp;
    const uint32_t r_step  = gridDim.x * 8u;
    for (uint32_t r = r_start; r < w.V; r += r_step) {
        const float v = exact_row_dot_dispatch<WeightViewT, __nv_bfloat16>(w, x_row, r, lane);
        if (lane == 0u && !isnan(v)) {
            if (best_i == INT32_MAX || v > best_v || (v == best_v && (int32_t)r < best_i)) {
                best_v = v;
                best_i = (int32_t)r;
            }
        }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float   bv = (lane < 8u) ? s_v[lane] : -FLT_MAX;
        int32_t bi = (lane < 8u) ? s_i[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (oi != INT32_MAX && (bi == INT32_MAX || ov > bv || (ov == bv && oi < bi))) {
                bv = ov;
                bi = oi;
            }
        }
        if (lane == 0u) {
            const uint32_t out_off = t * gridDim.x + blockIdx.x;
            part_val[out_off] = bv;
            part_idx[out_off] = bi;
        }
    }
}

/* GPU-side conditional exact fallback (Stage 2: 1 CTA x 64 th per token).
 * Reduces the 48 partials, overwrites tok_out[t] (and optional top1_logit_out[t]),
 * and atomically increments d_fallback_count for /health telemetry. */
__global__ void __launch_bounds__(64) k_q2_fallback_exact_stage2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    const uint32_t* __restrict__ fallback_flags,
    int32_t* __restrict__ tok_out,
    float* __restrict__ top1_logit_out,
    unsigned long long* __restrict__ d_fallback_count,
    uint32_t T,
    uint32_t n_parts,
    float softcap)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    if (fallback_flags[t] == 0u) return;

    const uint32_t tid = threadIdx.x;
    float   bv = -FLT_MAX;
    int32_t bi = INT32_MAX;
    if (tid < n_parts) {
        const uint32_t off = t * n_parts + tid;
        bv = part_val[off];
        bi = part_idx[off];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (oi != INT32_MAX && (bi == INT32_MAX || ov > bv || (ov == bv && oi < bi))) {
            bv = ov;
            bi = oi;
        }
    }

    __shared__ float   s_v[2];
    __shared__ int32_t s_i[2];
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        if (s_i[1] != INT32_MAX && (fi == INT32_MAX || s_v[1] > fv || (s_v[1] == fv && s_i[1] < fi))) {
            fv = s_v[1];
            fi = s_i[1];
        }
        tok_out[t] = (fi != INT32_MAX) ? fi : 0;
        if (top1_logit_out) {
            top1_logit_out[t] = (fi != INT32_MAX) ? apply_softcap_f32(fv, softcap) : -FLT_MAX;
        }
        if (d_fallback_count) {
            atomicAdd(d_fallback_count, 1ull);
        }
    }
}

} /* namespace detail */

inline cudaError_t build_q2_from_int8_blk128(
    const Int8Blk128WeightView& w,
    const Q2ScreenWeights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !w.scales || !dst.codes || !dst.meta) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q2_from_int8_blk128<<<grid, 256, 0, stream>>>(
        w.data, w.scales, dst.codes, dst.meta, w.V, w.H);
    return cudaGetLastError();
}

} /* namespace lm_head_q2 */
} /* namespace sm121 */
} /* namespace sparkles */

namespace sparkles {
namespace ink2 {

namespace q2core = sparkles::sm121::lm_head_q2;

bool ink2_q2_lm_head_env_enabled() {
    const char* env = std::getenv("SPARKLES_DISABLE_Q2_LM_HEAD");
    if (!env || env[0] == '\0') return true;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 || std::strcmp(env, "FALSE") == 0) {
        return true;
    }
    return false;
}

bool ink2_q2_can_use_greedy_screen(float temperature,
                                   bool need_logprobs,
                                   bool echo,
                                   bool has_logit_bias,
                                   bool has_penalties) {
    return q2core::can_use_q2_greedy_screen(temperature, need_logprobs, echo, has_logit_bias, has_penalties);
}

static bool ink2_q2_alloc_common(Ink2Q2LmHead* q2,
                                 uint32_t V, uint32_t H,
                                 uint32_t max_T, uint32_t max_candidates,
                                 cudaStream_t stream) {
    if (!q2 || V == 0u || H == 0u || (H & 127u) != 0u || max_T == 0u || max_candidates == 0u) {
        return false;
    }
    ink2_q2_lm_head_free(q2);

    const size_t codes_bytes = q2core::q2_codes_bytes(V, H);
    const size_t meta_bytes  = q2core::q2_meta_bytes(V, H);
    const size_t ws_bytes    = q2core::workspace_bytes((int)max_T, (int)max_candidates, V, H);
    const size_t fb_val_b    = (size_t)max_T * INK2_Q2_FALLBACK_PARTS * sizeof(float);
    const size_t fb_idx_b    = (size_t)max_T * INK2_Q2_FALLBACK_PARTS * sizeof(int32_t);
    const size_t fb_cnt_b    = sizeof(unsigned long long);

    if (cudaMalloc(&q2->d_codes, codes_bytes) != cudaSuccess ||
        cudaMalloc(&q2->d_meta, meta_bytes) != cudaSuccess ||
        cudaMalloc(&q2->d_workspace, ws_bytes) != cudaSuccess ||
        cudaMalloc(&q2->d_fb_part_val, fb_val_b) != cudaSuccess ||
        cudaMalloc(&q2->d_fb_part_idx, fb_idx_b) != cudaSuccess ||
        cudaMalloc(&q2->d_fallback_count, fb_cnt_b) != cudaSuccess) {
        ink2_q2_lm_head_free(q2);
        return false;
    }

    if (cudaMemsetAsync(q2->d_fb_part_val, 0, fb_val_b, stream) != cudaSuccess ||
        cudaMemsetAsync(q2->d_fb_part_idx, 0, fb_idx_b, stream) != cudaSuccess ||
        cudaMemsetAsync(q2->d_fallback_count, 0, fb_cnt_b, stream) != cudaSuccess) {
        ink2_q2_lm_head_free(q2);
        return false;
    }

    q2->V               = V;
    q2->H               = H;
    q2->max_T           = max_T;
    q2->max_candidates  = max_candidates;
    q2->workspace_bytes = ws_bytes;
    q2->vram_bytes      = codes_bytes + meta_bytes + ws_bytes + fb_val_b + fb_idx_b + fb_cnt_b;
    q2->margin_lo       = 3.5f;
    q2->margin_hi       = 7.5f;
    q2->ambiguity_guard = 1.0f;
    q2->logit_softcap   = 0.0f;
    return true;
}

bool ink2_q2_lm_head_init_bf16(Ink2Q2LmHead* q2,
                               const __nv_bfloat16* d_unembed,
                               uint32_t V, uint32_t H,
                               uint32_t max_T, uint32_t max_candidates,
                               cudaStream_t stream) {
    if (!q2 || !d_unembed) return false;
    if (!ink2_q2_alloc_common(q2, V, H, max_T, max_candidates, stream)) return false;

    q2core::Q2ScreenWeights dst{q2->d_codes, reinterpret_cast<__half2*>(q2->d_meta), V, H};
    q2core::Bf16WeightView  src{d_unembed, V, H};
    if (q2core::build_q2_from_bf16(src, dst, stream) != cudaSuccess) {
        ink2_q2_lm_head_free(q2);
        return false;
    }
    q2->w_bf16  = d_unembed;
    q2->mode    = INK2_Q2_MODE_BF16;
    q2->enabled = true;
    return true;
}

bool ink2_q2_lm_head_init_fp8(Ink2Q2LmHead* q2,
                              const uint8_t* d_data,
                              const float* d_row_scales,
                              uint32_t V, uint32_t H,
                              uint32_t max_T, uint32_t max_candidates,
                              cudaStream_t stream) {
    if (!q2 || !d_data || !d_row_scales) return false;
    if (!ink2_q2_alloc_common(q2, V, H, max_T, max_candidates, stream)) return false;

    q2core::Q2ScreenWeights  dst{q2->d_codes, reinterpret_cast<__half2*>(q2->d_meta), V, H};
    q2core::Fp8RowWeightView src{d_data, d_row_scales, V, H, 1.0f};
    if (q2core::build_q2_from_fp8_rowscale(src, dst, stream) != cudaSuccess) {
        ink2_q2_lm_head_free(q2);
        return false;
    }
    q2->w_fp8_data  = d_data;
    q2->w_fp8_scale = d_row_scales;
    q2->mode        = INK2_Q2_MODE_FP8;
    q2->enabled     = true;
    return true;
}

bool ink2_q2_lm_head_init_int8(Ink2Q2LmHead* q2,
                               const int8_t* d_data,
                               const float* d_blk128_scales,
                               uint32_t V, uint32_t H,
                               uint32_t max_T, uint32_t max_candidates,
                               cudaStream_t stream) {
    if (!q2 || !d_data || !d_blk128_scales) return false;
    if (!ink2_q2_alloc_common(q2, V, H, max_T, max_candidates, stream)) return false;

    q2core::Q2ScreenWeights      dst{q2->d_codes, reinterpret_cast<__half2*>(q2->d_meta), V, H};
    q2core::Int8Blk128WeightView src{d_data, d_blk128_scales, V, H};
    if (q2core::build_q2_from_int8_blk128(src, dst, stream) != cudaSuccess) {
        ink2_q2_lm_head_free(q2);
        return false;
    }
    q2->w_int8_data  = d_data;
    q2->w_int8_scale = d_blk128_scales;
    q2->mode         = INK2_Q2_MODE_INT8;
    q2->enabled      = true;
    return true;
}

void ink2_q2_lm_head_free(Ink2Q2LmHead* q2) {
    if (!q2) return;
    if (q2->d_codes)          cudaFree(q2->d_codes);
    if (q2->d_meta)           cudaFree(q2->d_meta);
    if (q2->d_workspace)      cudaFree(q2->d_workspace);
    if (q2->d_fb_part_val)    cudaFree(q2->d_fb_part_val);
    if (q2->d_fb_part_idx)    cudaFree(q2->d_fb_part_idx);
    if (q2->d_fallback_count) cudaFree(q2->d_fallback_count);
    *q2 = Ink2Q2LmHead{};
}

template <typename WeightViewT>
static bool run_q2_with_gpu_fallback(const Ink2Q2LmHead* q2,
                                     const WeightViewT& exact_w,
                                     const __nv_bfloat16* d_x,
                                     int32_t* d_tok_out,
                                     uint32_t M,
                                     cudaStream_t stream,
                                     float* d_top1_logit_out,
                                     uint32_t* d_fallback_flags_out) {
    q2core::Q2ScreenWeights tbl{q2->d_codes, reinterpret_cast<__half2*>(q2->d_meta), q2->V, q2->H};
    q2core::Q2ScreenWorkspace ws{};
    if (!ws.bind(q2->d_workspace, q2->workspace_bytes,
                 (int)q2->max_T, (int)q2->max_candidates, q2->V, q2->H)) {
        return false;
    }

    q2core::Q2ScreenParams params{};
    params.margin_lo               = q2->margin_lo;
    params.margin_hi               = q2->margin_hi;
    params.ambiguity_guard         = q2->ambiguity_guard;
    params.output_multiplier       = 1.0f;
    params.final_logit_softcapping = q2->logit_softcap;

    q2core::Q2ScreenOutput out{};
    out.token_id       = d_tok_out;
    out.top1_logit     = d_top1_logit_out;
    out.fallback_flags = d_fallback_flags_out;

    if (q2core::launch_lm_head_q2_greedy<WeightViewT, __nv_bfloat16>(
            tbl, exact_w, d_x, M, ws, params, out, stream) != cudaSuccess) {
        return false;
    }

    /* Conditional GPU exact fallback: exits in <2 us with zero weight reads when fallback_flags[t] == 0. */
    q2core::detail::k_q2_fallback_exact_stage1<WeightViewT>
        <<<dim3(INK2_Q2_FALLBACK_PARTS, M), 256, 0, stream>>>(
            exact_w, d_x, ws.fallback_flags,
            q2->d_fb_part_val, q2->d_fb_part_idx, M);
    if (cudaGetLastError() != cudaSuccess) return false;

    q2core::detail::k_q2_fallback_exact_stage2<<<M, 64, 0, stream>>>(
        q2->d_fb_part_val, q2->d_fb_part_idx, ws.fallback_flags,
        d_tok_out, d_top1_logit_out, q2->d_fallback_count,
        M, INK2_Q2_FALLBACK_PARTS, q2->logit_softcap);
    return cudaGetLastError() == cudaSuccess;
}

bool ink2_q2_lm_head_argmax(const Ink2Q2LmHead* q2,
                            const __nv_bfloat16* d_x,
                            int32_t* d_tok_out,
                            uint32_t M,
                            cudaStream_t stream,
                            float* d_top1_logit_out,
                            uint32_t* d_fallback_flags_out) {
    if (!q2 || !q2->enabled || !d_x || !d_tok_out || M == 0u || M > q2->max_T) {
        return false;
    }
    if (q2->mode == INK2_Q2_MODE_INT8) {
        q2core::Int8Blk128WeightView w{q2->w_int8_data, q2->w_int8_scale, q2->V, q2->H};
        return run_q2_with_gpu_fallback(q2, w, d_x, d_tok_out, M, stream,
                                        d_top1_logit_out, d_fallback_flags_out);
    }
    if (q2->mode == INK2_Q2_MODE_FP8) {
        q2core::Fp8RowWeightView w{q2->w_fp8_data, q2->w_fp8_scale, q2->V, q2->H, 1.0f};
        return run_q2_with_gpu_fallback(q2, w, d_x, d_tok_out, M, stream,
                                        d_top1_logit_out, d_fallback_flags_out);
    }
    if (q2->mode == INK2_Q2_MODE_BF16) {
        q2core::Bf16WeightView w{q2->w_bf16, q2->V, q2->H};
        return run_q2_with_gpu_fallback(q2, w, d_x, d_tok_out, M, stream,
                                        d_top1_logit_out, d_fallback_flags_out);
    }
    return false;
}

uint64_t ink2_q2_lm_head_fallback_count(const Ink2Q2LmHead* q2) {
    if (!q2 || !q2->enabled || !q2->d_fallback_count) return 0ull;
    unsigned long long cnt = 0ull;
    if (cudaMemcpy(&cnt, q2->d_fallback_count, sizeof(cnt), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return 0ull;
    }
    return (uint64_t)cnt;
}

} /* namespace ink2 */
} /* namespace sparkles */
