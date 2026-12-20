/*
 * SM121 Attention & KV Cache CUDA Kernels for Muse-Glimmer-1.5-30B:
 *   - Fused Split(Q,K,V,Gate) + Weightless QK-Norm (q *= qk_scale_factor) + RoPE/NoPE
 *   - Demand-paged Full-Attention KV writes (13 NoPE layers)
 *   - Per-session SWA ring-buffer KV writes (39 RoPE layers, W=2048)
 *   - Fast D=128 GQA 8-head KV-sharing tiled online-softmax attention (Prefill & Batched Decode,
 *     Full-Paged & SWA-Ring, Split-KV decode) with fused * sigmoid(gate) output epilogue
 *   - Generic arbitrary-D fallback for small synthetic checkpoints
 *
 * Guarantees: STACK:0, LOCAL:0, CALL.REL == 0 across all kernels.
 */

#include "glimmer_common.cuh"
#include "glimmer_kernels.h"

#include <cstdlib>
#include <cstring>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {
namespace {

/* ============================================================================
 * 1. Fused Split(Q, K, V, Gate) + Weightless QK-Norm + Optional RoPE (or NoPE)
 * ============================================================================ */

__global__ void __launch_bounds__(128) k_split_qkvg_qknorm_rope(
    const __nv_bfloat16* __restrict__ qkvg,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    __nv_bfloat16* __restrict__ g_out,
    const uint32_t* __restrict__ d_positions,
    uint32_t start_pos,
    const double* __restrict__ inv_freq_f64,
    uint32_t T, uint32_t Hq, uint32_t Hkv, uint32_t D,
    float rms_eps, float qk_scale_factor)
{
    const uint32_t head_blk = blockIdx.x;
    const uint32_t t        = blockIdx.y;
    if (t >= T || head_blk >= (Hq + Hkv)) return;

    extern __shared__ float s_x[];
    __shared__ float s_red[4];

    const uint32_t q_dim  = Hq * D;
    const uint32_t kv_dim = Hkv * D;
    const uint32_t stride = 2u * q_dim + 2u * kv_dim;
    const __nv_bfloat16* row = qkvg + (uint64_t)t * stride;
    const uint32_t pos = d_positions ? d_positions[t] : (start_pos + t);

    const bool is_q = (head_blk < Hq);
    const uint32_t h = is_q ? head_blk : (head_blk - Hq);

    const __nv_bfloat16* src_qk   = is_q ? (row + (uint64_t)h * D)
                                         : (row + q_dim + (uint64_t)h * D);
    const __nv_bfloat16* src_vg   = is_q ? (row + q_dim + 2u * kv_dim + (uint64_t)h * D)
                                         : (row + q_dim + kv_dim + (uint64_t)h * D);
    __nv_bfloat16* dst_qk         = is_q ? (q_out + ((uint64_t)t * Hq + h) * D)
                                         : (k_out + ((uint64_t)t * Hkv + h) * D);
    __nv_bfloat16* dst_vg         = is_q ? (g_out + ((uint64_t)t * Hq + h) * D)
                                         : (v_out + ((uint64_t)t * Hkv + h) * D);

    /* Copy V or Gate straight through & load Q or K into SMEM for RMSNorm */
    float sq = 0.0f;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        dst_vg[d] = src_vg[d];
        const float v = bf16_to_f32(src_qk[d]);
        s_x[d] = v;
        sq = fmaf(v, v, sq);
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)D) + rms_eps);
    const float scale   = is_q ? qk_scale_factor : 1.0f;

    /* Weightless QK-Norm (+ qk_scale_factor on Q only) with BF16 rounding matching HF */
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        s_x[d] = round_to_bf16_f32((s_x[d] * inv_rms) * scale);
    }
    __syncthreads();

    if (inv_freq_f64 != nullptr) {
        const uint32_t half = D >> 1;
        for (uint32_t j = threadIdx.x; j < half; j += blockDim.x) {
            const float x0 = s_x[j];
            const float x1 = s_x[j + half];
            float s = 0.0f, c = 1.0f;
            glimmer_rope_sincos(pos, inv_freq_f64[j], s, c);
            dst_qk[j]        = f32_to_bf16(fmaf(x0, c, -x1 * s));
            dst_qk[j + half] = f32_to_bf16(fmaf(x1, c,  x0 * s));
        }
    } else {
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dst_qk[d] = f32_to_bf16(s_x[d]);
        }
    }
}

/* ============================================================================
 * 2. KV Cache Write Helpers & Kernels (Full Paged + SWA Ring)
 * ============================================================================ */

__device__ __forceinline__ void copy_bf16_vec(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t n)
{
    if (((n & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t vn = n >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vn; i += blockDim.x) {
            dv[i] = sv[i];
        }
    } else {
        for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(128) k_full_kv_write_prefill(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const int32_t* __restrict__ page_table,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t kv_dim)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos = start_pos + t;
    const int32_t  pp  = page_table[pos / page_tokens];
    if (pp < 0) return;
    const uint32_t off = pos % page_tokens;
    const uint64_t dst_off =
        (((uint64_t)pp * num_full_layers + full_layer_idx) * page_tokens + off) * kv_dim;
    const uint64_t src_off = (uint64_t)t * kv_dim;
    copy_bf16_vec(k_in + src_off, k_pool + dst_off, kv_dim);
    copy_bf16_vec(v_in + src_off, v_pool + dst_off, kv_dim);
}

__global__ void __launch_bounds__(128) k_full_kv_write_decode(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t kv_dim)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const uint32_t pos  = d_positions[b];
    const int32_t  pp   = page_tables[(uint64_t)slot * max_pages_per_seq + (pos / page_tokens)];
    if (pp < 0) return;
    const uint32_t off = pos % page_tokens;
    const uint64_t dst_off =
        (((uint64_t)pp * num_full_layers + full_layer_idx) * page_tokens + off) * kv_dim;
    const uint64_t src_off = (uint64_t)b * kv_dim;
    copy_bf16_vec(k_in + src_off, k_pool + dst_off, kv_dim);
    copy_bf16_vec(v_in + src_off, v_pool + dst_off, kv_dim);
}

/* QAD Unit-Scale NVFP4 Full-Attention Paged KV Write (D == 128, 72 B/head = 64B E2M1 + 8B E4M3FN). */
__device__ __forceinline__ void quant_store_kv_token_nvfp4_d128(
    const __nv_bfloat16* __restrict__ k_row,
    const __nv_bfloat16* __restrict__ v_row,
    uint8_t* __restrict__ k_layer_base,
    uint8_t* __restrict__ v_layer_base,
    uint64_t layer_data_bytes,
    uint32_t off, uint32_t Hkv)
{
    const uint32_t n_blk16_tot = Hkv * 8u;
    for (uint32_t idx = threadIdx.x; idx < n_blk16_tot; idx += blockDim.x) {
        const uint32_t hkv = idx >> 3;
        const uint32_t blk = idx & 7u;
        const uint64_t tok_head = (uint64_t)off * Hkv + hkv;
        const uint64_t src_off  = (uint64_t)hkv * 128u + (uint64_t)blk * 16u;

        const uint4* ks = reinterpret_cast<const uint4*>(k_row + src_off);
        uint2   qk{};
        uint8_t sk = 1u;
        glimmer_quant_kv_block16_unit_nvfp4(ks[0], ks[1], qk, sk);
        reinterpret_cast<uint2*>(k_layer_base + tok_head * 64ull)[blk] = qk;
        k_layer_base[layer_data_bytes + tok_head * 8ull + blk] = sk;

        const uint4* vs = reinterpret_cast<const uint4*>(v_row + src_off);
        uint2   qv{};
        uint8_t sv = 1u;
        glimmer_quant_kv_block16_unit_nvfp4(vs[0], vs[1], qv, sv);
        reinterpret_cast<uint2*>(v_layer_base + tok_head * 64ull)[blk] = qv;
        v_layer_base[layer_data_bytes + tok_head * 8ull + blk] = sv;
    }
}

__global__ void __launch_bounds__(128) k_full_kv_write_prefill_nvfp4_d128(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ page_table,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hkv)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t pos = start_pos + t;
    const int32_t  pp  = page_table[pos / page_tokens];
    if (pp < 0) return;
    const uint32_t off               = pos % page_tokens;
    const uint64_t layer_data_bytes  = (uint64_t)page_tokens * Hkv * 64ull;
    const uint64_t layer_total_bytes = (uint64_t)page_tokens * Hkv * 72ull;
    const uint64_t layer_base =
        ((uint64_t)pp * num_full_layers + full_layer_idx) * layer_total_bytes;
    const uint64_t src_tok_off = (uint64_t)t * Hkv * 128u;
    quant_store_kv_token_nvfp4_d128(
        k_in + src_tok_off, v_in + src_tok_off,
        k_pool + layer_base, v_pool + layer_base,
        layer_data_bytes, off, Hkv);
}

__global__ void __launch_bounds__(128) k_full_kv_write_decode_nvfp4_d128(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    uint8_t* __restrict__ k_pool,
    uint8_t* __restrict__ v_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hkv)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const uint32_t pos  = d_positions[b];
    const int32_t  pp   = page_tables[(uint64_t)slot * max_pages_per_seq + (pos / page_tokens)];
    if (pp < 0) return;
    const uint32_t off               = pos % page_tokens;
    const uint64_t layer_data_bytes  = (uint64_t)page_tokens * Hkv * 64ull;
    const uint64_t layer_total_bytes = (uint64_t)page_tokens * Hkv * 72ull;
    const uint64_t layer_base =
        ((uint64_t)pp * num_full_layers + full_layer_idx) * layer_total_bytes;
    const uint64_t src_tok_off = (uint64_t)b * Hkv * 128u;
    quant_store_kv_token_nvfp4_d128(
        k_in + src_tok_off, v_in + src_tok_off,
        k_pool + layer_base, v_pool + layer_base,
        layer_data_bytes, off, Hkv);
}

__global__ void __launch_bounds__(128) k_swa_kv_write_prefill(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ swa_k_pool,
    __nv_bfloat16* __restrict__ swa_v_pool,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t t_begin, uint32_t t_cnt,
    uint32_t window, uint32_t kv_dim)
{
    const uint32_t idx = blockIdx.x;
    if (idx >= t_cnt) return;
    const uint32_t t = t_begin + idx;
    const uint32_t ring = (start_pos + t) % window;
    const uint64_t dst_off =
        (((uint64_t)sess * num_swa_layers + swa_layer_idx) * window + ring) * kv_dim;
    const uint64_t src_off = (uint64_t)t * kv_dim;
    copy_bf16_vec(k_in + src_off, swa_k_pool + dst_off, kv_dim);
    copy_bf16_vec(v_in + src_off, swa_v_pool + dst_off, kv_dim);
}

__global__ void __launch_bounds__(128) k_swa_kv_write_decode(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    __nv_bfloat16* __restrict__ swa_k_pool,
    __nv_bfloat16* __restrict__ swa_v_pool,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t B, uint32_t window, uint32_t kv_dim)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const uint32_t pos  = d_positions[b];
    const uint32_t ring = pos % window;
    const uint64_t dst_off =
        (((uint64_t)slot * num_swa_layers + swa_layer_idx) * window + ring) * kv_dim;
    const uint64_t src_off = (uint64_t)b * kv_dim;
    copy_bf16_vec(k_in + src_off, swa_k_pool + dst_off, kv_dim);
    copy_bf16_vec(v_in + src_off, swa_v_pool + dst_off, kv_dim);
}

/* ============================================================================
 * 3. Fast D == 128 GQA 8-Head KV-Sharing Tiled Online-Softmax Attention
 *    - 256 threads (8 warps) per CTA, 8 KiB SMEM (16 keys x 128 BF16 for K & V)
 *    - Each warp handles 1 Q head sharing the same KV head (8x DRAM reuse)
 *    - Fused * sigmoid(gate) output epilogue when HAS_SPLITS == false
 * ============================================================================ */

static constexpr float kInvSqrt128      = 0.08838834764831845f;
static constexpr float kLog2e           = 1.44269504088896340736f;
static constexpr float kInvSqrt128Log2e = kInvSqrt128 * kLog2e;

/* ============================================================================
 * 3a. Native SM121 HMMA.16816 FlashAttention-2 Prefill Kernel (D == 128)
 *     - Covers Full Paged BF16, Full Paged Unit-Scale NVFP4, and SWA Ring BF16
 *     - BR = 64 (4 warps x 16 Q rows), BC = 32, D = 128, 128 threads/CTA
 *     - XOR-swizzled 32 KiB SMEM (s_q 16 KiB + s_k 8 KiB + s_v 8 KiB) -> >= 2 CTAs/SM
 *     - Software-pipelined cp.async.cg.16 K/V overlap + fast unmasked interior tiles
 *     - Exact fused round_to_bf16_f32(o * inv_l) * glimmer_sigmoid_f32(g) epilogue
 *     - Guarantees: STACK:0, LOCAL:0, CALL.REL == 0
 * ============================================================================ */

__device__ __forceinline__ void fa2_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

__device__ __forceinline__ void fa2_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(saddr));
}

__device__ __forceinline__ float fa2_fast_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void fa2_pack_bf16x2_2term(
    float a, float b, uint32_t& hi_out, uint32_t& lo_out)
{
    const __nv_bfloat162 v_hi = __floats2bfloat162_rn(a, b);
    const float2 f_hi = __bfloat1622float2(v_hi);
    const __nv_bfloat162 v_lo = __floats2bfloat162_rn(a - f_hi.x, b - f_hi.y);
    memcpy(&hi_out, &v_hi, sizeof(hi_out));
    memcpy(&lo_out, &v_lo, sizeof(lo_out));
}

__device__ __forceinline__ float fa2_quad_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float fa2_quad_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t fa2_pack_bf16x2_rn(float a, float b) {
    const __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    uint32_t out;
    memcpy(&out, &v, sizeof(out));
    return out;
}

template <bool IS_SWA, bool KV_NVFP4>
__global__ void __launch_bounds__(128, 2) k_attn_prefill_fa2_hmma_d128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const int32_t* __restrict__ page_table,
    __nv_bfloat16* __restrict__ out,
    uint32_t sess_prefill,
    uint32_t layer_idx, uint32_t num_kind_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens_or_window,
    uint32_t Hq, uint32_t Hkv)
{
    constexpr uint32_t BR = 64u;
    constexpr uint32_t BC = 32u;

    const uint32_t h  = blockIdx.x;
    const uint32_t q0 = blockIdx.y * BR;
    if (h >= Hq || q0 >= T) return;

    const uint32_t q_end = (q0 + BR < T) ? (q0 + BR) : T;
    const uint32_t gqa   = Hq / Hkv;
    const uint32_t hkv   = h / gqa;

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t group_id   = lane >> 2;
    const uint32_t tid_in_grp = lane & 3u;

    /* 32 KiB static SMEM: XOR-swizzled [BR, 128] Q + [BC, 128] K + [BC, 128] V (0-way bank conflicts) */
    __shared__ uint4 s_q[BR * 16u];
    __shared__ uint4 s_k[BC * 16u];
    __shared__ uint4 s_v[BC * 16u];

    /* CTA-level KV bounds */
    const uint32_t cta_qpos_min = start_pos + q0;
    const uint32_t cta_qpos_max = start_pos + (q_end - 1u);
    const uint32_t k_cta_begin  = IS_SWA
        ? ((cta_qpos_min + 1u > page_tokens_or_window) ? (cta_qpos_min + 1u - page_tokens_or_window) : 0u)
        : 0u;
    const uint32_t k_cta_end    = cta_qpos_max + 1u;

    /* Helper lambda to load a [BC, 128] K or V tile into XOR-swizzled SMEM */
    auto load_kv_tile = [&](uint4* s_dst,
                            const __nv_bfloat16* cur_ptr,
                            const void* pool_raw,
                            uint32_t kb,
                            uint32_t tile_len) {
        if constexpr (IS_SWA) {
            const __nv_bfloat16* swa_base =
                static_cast<const __nv_bfloat16*>(pool_raw) +
                ((uint64_t)sess_prefill * num_kind_layers + layer_idx) *
                page_tokens_or_window * ((uint64_t)Hkv * 128u);
            const uint32_t c      = tid & 15u;
            const uint32_t r_base = tid >> 4;
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t r = r_base + step * 8u;
                uint4* dst = &s_dst[r * 16u + (c ^ (r & 7u))];
                if (r < tile_len) {
                    const uint32_t k_pos = kb + r;
                    const __nv_bfloat16* src_row;
                    if (k_pos >= start_pos) {
                        src_row = cur_ptr + ((uint64_t)(k_pos - start_pos) * Hkv + hkv) * 128u;
                    } else {
                        const uint32_t ring = k_pos % page_tokens_or_window;
                        src_row = swa_base + ((uint64_t)ring * Hkv + hkv) * 128u;
                    }
                    cp_async_cg_16(dst, src_row + (c << 3), 16);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        } else if constexpr (KV_NVFP4) {
            const uint8_t* pool_u8           = static_cast<const uint8_t*>(pool_raw);
            const uint64_t layer_data_bytes  = (uint64_t)page_tokens_or_window * Hkv * 64ull;
            const uint64_t layer_total_bytes = (uint64_t)page_tokens_or_window * Hkv * 72ull;
            const uint32_t blk               = tid & 7u;
            const uint32_t r_base            = tid >> 3;
            #pragma unroll 1
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t r   = r_base + step * 16u;
                const uint32_t sw0 = (blk * 2u) ^ (r & 7u);
                const uint32_t sw1 = (blk * 2u + 1u) ^ (r & 7u);
                if (r < tile_len) {
                    const uint32_t k_pos = kb + r;
                    const int32_t  pp    = __ldg(&page_table[k_pos / page_tokens_or_window]);
                    const uint32_t off   = k_pos % page_tokens_or_window;
                    const uint64_t layer_base =
                        ((uint64_t)pp * num_kind_layers + layer_idx) * layer_total_bytes;
                    const uint64_t tok_head  = (uint64_t)off * Hkv + hkv;
                    const uint8_t* layer_ptr = pool_u8 + layer_base;
                    const uint2    pk16      = reinterpret_cast<const uint2*>(layer_ptr + tok_head * 64ull)[blk];
                    const uint8_t  sc        = layer_ptr[layer_data_bytes + tok_head * 8ull + blk];
                    const uint32_t sc_bf16x2 = e4m3_to_bf16x2_sm121(sc);
                    uint32_t w0, w1, w2, w3;
                    e2m1x8_scaled_to_bf16x2x4_sm121(pk16.x, sc_bf16x2, w0, w1, w2, w3);
                    s_dst[r * 16u + sw0] = make_uint4(w0, w1, w2, w3);
                    e2m1x8_scaled_to_bf16x2x4_sm121(pk16.y, sc_bf16x2, w0, w1, w2, w3);
                    s_dst[r * 16u + sw1] = make_uint4(w0, w1, w2, w3);
                } else {
                    s_dst[r * 16u + sw0] = make_uint4(0u, 0u, 0u, 0u);
                    s_dst[r * 16u + sw1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        } else {
            const __nv_bfloat16* pool_bf16 = static_cast<const __nv_bfloat16*>(pool_raw);
            const uint32_t c               = tid & 15u;
            const uint32_t r_base          = tid >> 4;
            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t r = r_base + step * 8u;
                uint4* dst = &s_dst[r * 16u + (c ^ (r & 7u))];
                if (r < tile_len) {
                    const uint32_t k_pos = kb + r;
                    const int32_t  pp    = __ldg(&page_table[k_pos / page_tokens_or_window]);
                    const uint32_t off   = k_pos % page_tokens_or_window;
                    const uint64_t base  =
                        (((uint64_t)pp * num_kind_layers + layer_idx) * page_tokens_or_window + off) *
                        ((uint64_t)Hkv * 128u) + (uint64_t)hkv * 128u;
                    cp_async_cg_16(dst, pool_bf16 + base + (c << 3), 16);
                } else {
                    *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
        }
    };

    /* 1. Cooperative async load of Q[64, 128] into XOR-swizzled s_q + prime s_k[0] */
    {
        const uint32_t c      = tid & 15u;
        const uint32_t r_base = tid >> 4;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t r     = r_base + step * 8u;
            const uint32_t q_tok = q0 + r;
            uint4* dst = &s_q[r * 16u + (c ^ (r & 7u))];
            if (q_tok < T) {
                const __nv_bfloat16* qp = q + ((uint64_t)q_tok * Hq + h) * 128u + (c << 3);
                cp_async_cg_16(dst, qp, 16);
            } else {
                *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if constexpr (KV_NVFP4) {
            cp_async_commit();
        }
    }
    const uint32_t tile0_len = (k_cta_end - k_cta_begin < BC) ? (k_cta_end - k_cta_begin) : BC;
    load_kv_tile(s_k, k_cur, k_pool_raw, k_cta_begin, tile0_len);
    cp_async_wait_all();
    __syncthreads();

    /* Per-warp Q row coordinates & causal/SWA bounds (minimal live set) */
    const uint32_t w_q0        = q0 + warp_id * 16u;
    const bool     w_has_valid = (w_q0 < T);
    const uint32_t w_k_hi      = w_has_valid ? (start_pos + ((w_q0 + 15u < T) ? (w_q0 + 15u) : (T - 1u))) : 0u;
    const uint32_t w_k_lo      = (IS_SWA && w_has_valid && (start_pos + w_q0 + 1u > page_tokens_or_window))
        ? (start_pos + w_q0 + 1u - page_tokens_or_window)
        : 0u;

    /* FP32 O accumulators: 16 rows x D=128 (16 N-tiles of 8 cols) = 64 regs/thread */
    float o[16][4];
    #pragma unroll
    for (uint32_t dt = 0u; dt < 16u; ++dt) {
        o[dt][0] = 0.0f;
        o[dt][1] = 0.0f;
        o[dt][2] = 0.0f;
        o[dt][3] = 0.0f;
    }
    float m0 = -FLT_MAX, m1 = -FLT_MAX;
    float l0 = 0.0f,     l1 = 0.0f;

    /* 2. Main pipelined KV tile loop */
    for (uint32_t kb = k_cta_begin; kb < k_cta_end; kb += BC) {
        const uint32_t tile_len = (k_cta_end - kb < BC) ? (k_cta_end - kb) : BC;

        /* Overlap V[t] load with Q @ K[t]^T + softmax */
        load_kv_tile(s_v, v_cur, v_pool_raw, kb, tile_len);

        const bool warp_active = w_has_valid && (kb <= w_k_hi) && (kb + tile_len - 1u >= w_k_lo);
        uint32_t p_hi[2][4];
        uint32_t p_lo[2][4];

        if (warp_active) {
            const uint32_t q_ld_r = warp_id * 16u + (lane & 15u);
            /* 2a. S[16, 32] = Q[16, 128] @ K[32, 128]^T */
            float s[4][4];
            #pragma unroll
            for (uint32_t nt = 0u; nt < 4u; ++nt) {
                s[nt][0] = 0.0f;
                s[nt][1] = 0.0f;
                s[nt][2] = 0.0f;
                s[nt][3] = 0.0f;
            }
            #pragma unroll
            for (uint32_t k_step = 0u; k_step < 8u; ++k_step) {
                uint32_t qa0, qa1, qa2, qa3;
                const uint32_t q_ld_c = k_step * 2u + (lane >> 4);
                fa2_ldmatrix_x4(qa0, qa1, qa2, qa3, &s_q[q_ld_r * 16u + (q_ld_c ^ (q_ld_r & 7u))]);

                #pragma unroll
                for (uint32_t np = 0u; np < 2u; ++np) {
                    const uint32_t k_ld_r = np * 16u + ((lane >> 4) << 3) + (lane & 7u);
                    const uint32_t k_ld_c = k_step * 2u + ((lane >> 3) & 1u);
                    uint32_t kb0, kb1, kb2, kb3;
                    fa2_ldmatrix_x4(kb0, kb1, kb2, kb3, &s_k[k_ld_r * 16u + (k_ld_c ^ (k_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(
                        s[np * 2u][0], s[np * 2u][1], s[np * 2u][2], s[np * 2u][3],
                        qa0, qa1, qa2, qa3, kb0, kb1);
                    mma_m16n8k16_bf16_f32(
                        s[np * 2u + 1u][0], s[np * 2u + 1u][1], s[np * 2u + 1u][2], s[np * 2u + 1u][3],
                        qa0, qa1, qa2, qa3, kb2, kb3);
                }
            }

            /* 2b. Scale + Causal/SWA Mask + Online Softmax + BF16 P Pack */
            const bool full_inside =
                (tile_len == BC) &&
                (kb + BC - 1u <= start_pos + w_q0) &&
                (!IS_SWA || (w_k_hi + 1u <= page_tokens_or_window) ||
                 (kb >= w_k_hi + 1u - page_tokens_or_window));

            if (full_inside) {
                float r0_max = -FLT_MAX;
                float r1_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    s[nt][0] *= kInvSqrt128Log2e;
                    s[nt][1] *= kInvSqrt128Log2e;
                    s[nt][2] *= kInvSqrt128Log2e;
                    s[nt][3] *= kInvSqrt128Log2e;
                    r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                    r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
                }
                r0_max = fa2_quad_max(r0_max);
                r1_max = fa2_quad_max(r1_max);

                const float new_m0 = (l0 > 0.0f) ? fmaxf(m0, r0_max) : r0_max;
                const float new_m1 = (l1 > 0.0f) ? fmaxf(m1, r1_max) : r1_max;
                const float alpha0 = (l0 > 0.0f) ? fa2_fast_exp2_f32(m0 - new_m0) : 0.0f;
                const float alpha1 = (l1 > 0.0f) ? fa2_fast_exp2_f32(m1 - new_m1) : 0.0f;

                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    o[dt][0] *= alpha0;
                    o[dt][1] *= alpha0;
                    o[dt][2] *= alpha1;
                    o[dt][3] *= alpha1;
                }

                float p0_sum = 0.0f;
                float p1_sum = 0.0f;
                #pragma unroll
                for (uint32_t kt = 0u; kt < 2u; ++kt) {
                    const uint32_t nt0 = kt * 2u;
                    const uint32_t nt1 = kt * 2u + 1u;
                    const float p00 = fa2_fast_exp2_f32(s[nt0][0] - new_m0);
                    const float p01 = fa2_fast_exp2_f32(s[nt0][1] - new_m0);
                    const float p02 = fa2_fast_exp2_f32(s[nt0][2] - new_m1);
                    const float p03 = fa2_fast_exp2_f32(s[nt0][3] - new_m1);
                    const float p10 = fa2_fast_exp2_f32(s[nt1][0] - new_m0);
                    const float p11 = fa2_fast_exp2_f32(s[nt1][1] - new_m0);
                    const float p12 = fa2_fast_exp2_f32(s[nt1][2] - new_m1);
                    const float p13 = fa2_fast_exp2_f32(s[nt1][3] - new_m1);
                    p0_sum += (p00 + p01) + (p10 + p11);
                    p1_sum += (p02 + p03) + (p12 + p13);
                    fa2_pack_bf16x2_2term(p00, p01, p_hi[kt][0], p_lo[kt][0]);
                    fa2_pack_bf16x2_2term(p02, p03, p_hi[kt][1], p_lo[kt][1]);
                    fa2_pack_bf16x2_2term(p10, p11, p_hi[kt][2], p_lo[kt][2]);
                    fa2_pack_bf16x2_2term(p12, p13, p_hi[kt][3], p_lo[kt][3]);
                }

                l0 = fmaf(l0, alpha0, fa2_quad_sum(p0_sum));
                l1 = fmaf(l1, alpha1, fa2_quad_sum(p1_sum));
                m0 = new_m0;
                m1 = new_m1;
            } else {
                const uint32_t r0     = w_q0 + group_id;
                const uint32_t r1     = r0 + 8u;
                const bool     valid0 = (r0 < T);
                const bool     valid1 = (r1 < T);
                const uint32_t q_pos0 = start_pos + r0;
                const uint32_t q_pos1 = q_pos0 + 8u;
                float r0_max = -FLT_MAX;
                float r1_max = -FLT_MAX;
                #pragma unroll
                for (uint32_t nt = 0u; nt < 4u; ++nt) {
                    const uint32_t c0  = nt * 8u + tid_in_grp * 2u;
                    const uint32_t c1  = c0 + 1u;
                    const uint32_t kp0 = kb + c0;
                    const uint32_t kp1 = kb + c1;
                    const bool ok00 = valid0 && (c0 < tile_len) && (kp0 <= q_pos0) &&
                                      (!IS_SWA || (q_pos0 - kp0 < page_tokens_or_window));
                    const bool ok01 = valid0 && (c1 < tile_len) && (kp1 <= q_pos0) &&
                                      (!IS_SWA || (q_pos0 - kp1 < page_tokens_or_window));
                    const bool ok10 = valid1 && (c0 < tile_len) && (kp0 <= q_pos1) &&
                                      (!IS_SWA || (q_pos1 - kp0 < page_tokens_or_window));
                    const bool ok11 = valid1 && (c1 < tile_len) && (kp1 <= q_pos1) &&
                                      (!IS_SWA || (q_pos1 - kp1 < page_tokens_or_window));
                    s[nt][0] = ok00 ? (s[nt][0] * kInvSqrt128Log2e) : -FLT_MAX;
                    s[nt][1] = ok01 ? (s[nt][1] * kInvSqrt128Log2e) : -FLT_MAX;
                    s[nt][2] = ok10 ? (s[nt][2] * kInvSqrt128Log2e) : -FLT_MAX;
                    s[nt][3] = ok11 ? (s[nt][3] * kInvSqrt128Log2e) : -FLT_MAX;
                    r0_max = fmaxf(r0_max, fmaxf(s[nt][0], s[nt][1]));
                    r1_max = fmaxf(r1_max, fmaxf(s[nt][2], s[nt][3]));
                }
                r0_max = fa2_quad_max(r0_max);
                r1_max = fa2_quad_max(r1_max);

                const bool  has0   = (r0_max > -1.0e30f);
                const bool  has1   = (r1_max > -1.0e30f);
                const float new_m0 = has0 ? ((l0 > 0.0f) ? fmaxf(m0, r0_max) : r0_max) : m0;
                const float new_m1 = has1 ? ((l1 > 0.0f) ? fmaxf(m1, r1_max) : r1_max) : m1;
                const float alpha0 = has0 ? ((l0 > 0.0f) ? fa2_fast_exp2_f32(m0 - new_m0) : 0.0f) : 1.0f;
                const float alpha1 = has1 ? ((l1 > 0.0f) ? fa2_fast_exp2_f32(m1 - new_m1) : 0.0f) : 1.0f;

                #pragma unroll
                for (uint32_t dt = 0u; dt < 16u; ++dt) {
                    o[dt][0] *= alpha0;
                    o[dt][1] *= alpha0;
                    o[dt][2] *= alpha1;
                    o[dt][3] *= alpha1;
                }

                float p0_sum = 0.0f;
                float p1_sum = 0.0f;
                #pragma unroll
                for (uint32_t kt = 0u; kt < 2u; ++kt) {
                    const uint32_t nt0 = kt * 2u;
                    const uint32_t nt1 = kt * 2u + 1u;
                    const float p00 = (s[nt0][0] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt0][0] - new_m0) : 0.0f;
                    const float p01 = (s[nt0][1] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt0][1] - new_m0) : 0.0f;
                    const float p02 = (s[nt0][2] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt0][2] - new_m1) : 0.0f;
                    const float p03 = (s[nt0][3] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt0][3] - new_m1) : 0.0f;
                    const float p10 = (s[nt1][0] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt1][0] - new_m0) : 0.0f;
                    const float p11 = (s[nt1][1] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt1][1] - new_m0) : 0.0f;
                    const float p12 = (s[nt1][2] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt1][2] - new_m1) : 0.0f;
                    const float p13 = (s[nt1][3] > -1.0e30f) ? fa2_fast_exp2_f32(s[nt1][3] - new_m1) : 0.0f;
                    p0_sum += (p00 + p01) + (p10 + p11);
                    p1_sum += (p02 + p03) + (p12 + p13);
                    fa2_pack_bf16x2_2term(p00, p01, p_hi[kt][0], p_lo[kt][0]);
                    fa2_pack_bf16x2_2term(p02, p03, p_hi[kt][1], p_lo[kt][1]);
                    fa2_pack_bf16x2_2term(p10, p11, p_hi[kt][2], p_lo[kt][2]);
                    fa2_pack_bf16x2_2term(p12, p13, p_hi[kt][3], p_lo[kt][3]);
                }

                l0 = fmaf(l0, alpha0, fa2_quad_sum(p0_sum));
                l1 = fmaf(l1, alpha1, fa2_quad_sum(p1_sum));
                m0 = new_m0;
                m1 = new_m1;
            }
        }

        if constexpr (!KV_NVFP4) {
            cp_async_wait_all();
        }
        __syncthreads();

        /* Overlap K[t+1] load with O += P @ V[t] */
        const uint32_t next_kb = kb + BC;
        if (next_kb < k_cta_end) {
            const uint32_t next_len = (k_cta_end - next_kb < BC) ? (k_cta_end - next_kb) : BC;
            load_kv_tile(s_k, k_cur, k_pool_raw, next_kb, next_len);
        }

        if (warp_active) {
            /* 2c. O[16, 128] += P[16, 32] @ V[32, 128] */
            #pragma unroll
            for (uint32_t kt = 0u; kt < 2u; ++kt) {
                const uint32_t v_ld_r = kt * 16u + (lane & 15u);
                #pragma unroll
                for (uint32_t dp = 0u; dp < 8u; ++dp) {
                    const uint32_t v_ld_c = dp * 2u + (lane >> 4);
                    uint32_t vb0, vb1, vb2, vb3;
                    fa2_ldmatrix_x4_trans(vb0, vb1, vb2, vb3, &s_v[v_ld_r * 16u + (v_ld_c ^ (v_ld_r & 7u))]);
                    mma_m16n8k16_bf16_f32(
                        o[dp * 2u][0], o[dp * 2u][1], o[dp * 2u][2], o[dp * 2u][3],
                        p_hi[kt][0], p_hi[kt][1], p_hi[kt][2], p_hi[kt][3], vb0, vb1);
                    mma_m16n8k16_bf16_f32(
                        o[dp * 2u][0], o[dp * 2u][1], o[dp * 2u][2], o[dp * 2u][3],
                        p_lo[kt][0], p_lo[kt][1], p_lo[kt][2], p_lo[kt][3], vb0, vb1);
                    mma_m16n8k16_bf16_f32(
                        o[dp * 2u + 1u][0], o[dp * 2u + 1u][1], o[dp * 2u + 1u][2], o[dp * 2u + 1u][3],
                        p_hi[kt][0], p_hi[kt][1], p_hi[kt][2], p_hi[kt][3], vb2, vb3);
                    mma_m16n8k16_bf16_f32(
                        o[dp * 2u + 1u][0], o[dp * 2u + 1u][1], o[dp * 2u + 1u][2], o[dp * 2u + 1u][3],
                        p_lo[kt][0], p_lo[kt][1], p_lo[kt][2], p_lo[kt][3], vb2, vb3);
                }
            }
        }

        if (next_kb < k_cta_end) {
            if constexpr (!KV_NVFP4) {
                cp_async_wait_all();
            }
            __syncthreads();
        }
    }

    /* 3. Epilogue: exact round_to_bf16_f32(o * inv_l) * glimmer_sigmoid_f32(bf16_to_f32(g)) */
    const uint32_t r0 = w_q0 + group_id;
    const uint32_t r1 = r0 + 8u;
    if (r0 < T) {
        const float    inv_l0 = (l0 > 0.0f) ? fast_rcp_f32(l0) : 0.0f;
        const uint64_t base0  = ((uint64_t)r0 * Hq + h) * 128u + tid_in_grp * 2u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint64_t off  = base0 + dt * 8u;
            const uint32_t graw = *reinterpret_cast<const uint32_t*>(g + off);
            const float y0 = round_to_bf16_f32(o[dt][0] * inv_l0) * glimmer_sigmoid_f32(bf16x2_lo_f32(graw));
            const float y1 = round_to_bf16_f32(o[dt][1] * inv_l0) * glimmer_sigmoid_f32(bf16x2_hi_f32(graw));
            *reinterpret_cast<uint32_t*>(out + off) = fa2_pack_bf16x2_rn(y0, y1);
        }
    }
    if (r1 < T) {
        const float    inv_l1 = (l1 > 0.0f) ? fast_rcp_f32(l1) : 0.0f;
        const uint64_t base1  = ((uint64_t)r1 * Hq + h) * 128u + tid_in_grp * 2u;
        #pragma unroll
        for (uint32_t dt = 0u; dt < 16u; ++dt) {
            const uint64_t off  = base1 + dt * 8u;
            const uint32_t graw = *reinterpret_cast<const uint32_t*>(g + off);
            const float y0 = round_to_bf16_f32(o[dt][2] * inv_l1) * glimmer_sigmoid_f32(bf16x2_lo_f32(graw));
            const float y1 = round_to_bf16_f32(o[dt][3] * inv_l1) * glimmer_sigmoid_f32(bf16x2_hi_f32(graw));
            *reinterpret_cast<uint32_t*>(out + off) = fa2_pack_bf16x2_rn(y0, y1);
        }
    }
}

bool glimmer_fa2_prefill_enabled() {
    static const bool no_fa2 = (std::getenv("SPARKLES_GLIMMER_NO_FA2") &&
                                std::atoi(std::getenv("SPARKLES_GLIMMER_NO_FA2")) != 0);
    return !no_fa2;
}

template <bool IS_SWA, bool IS_PREFILL, bool HAS_SPLITS, bool KV_NVFP4 = false>
__global__ void __launch_bounds__(256) k_attn_d128_tiled(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    const void* __restrict__ k_pool_raw,
    const void* __restrict__ v_pool_raw,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ split_o,
    float* __restrict__ split_m,
    float* __restrict__ split_l,
    uint32_t n_splits,
    uint32_t sess_prefill,
    uint32_t layer_idx, uint32_t num_kind_layers,
    uint32_t start_pos, uint32_t T_or_B,
    uint32_t max_pages_per_seq, uint32_t page_tokens_or_window,
    uint32_t Hq, uint32_t Hkv)
{
    const __nv_bfloat16* k_pool = static_cast<const __nv_bfloat16*>(k_pool_raw);
    const __nv_bfloat16* v_pool = static_cast<const __nv_bfloat16*>(v_pool_raw);
    const uint8_t*       k_u8   = static_cast<const uint8_t*>(k_pool_raw);
    const uint8_t*       v_u8   = static_cast<const uint8_t*>(v_pool_raw);
    const uint32_t gqa         = Hq / Hkv;
    const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
    const uint32_t hblk        = blockIdx.x;
    const uint32_t hkv         = hblk / ctas_per_kv;
    const uint32_t sub_grp     = hblk % ctas_per_kv;
    if (hkv >= Hkv) return;

    const uint32_t tok_idx  = (IS_PREFILL && !HAS_SPLITS) ? blockIdx.y : blockIdx.z;
    const uint32_t split_id = HAS_SPLITS ? blockIdx.y : 0u;
    if (tok_idx >= T_or_B) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    const uint32_t h_base      = hkv * gqa + sub_grp * 8u;
    const uint32_t h_group_end = (hkv + 1u) * gqa;
    const uint32_t h           = h_base + warp_id;
    const bool     active_head = (h < h_group_end);

    const uint32_t slot     = IS_PREFILL ? sess_prefill : d_slot_ids[tok_idx];
    const uint32_t base_pos = (IS_PREFILL && d_positions != nullptr) ? d_positions[0] : start_pos;
    const uint32_t q_pos    = IS_PREFILL ? (base_pos + tok_idx) : d_positions[tok_idx];

    const uint32_t k_begin = IS_SWA
        ? ((q_pos + 1u > page_tokens_or_window) ? (q_pos + 1u - page_tokens_or_window) : 0u)
        : 0u;
    const uint32_t k_end = q_pos + 1u;

    uint32_t s_begin = k_begin;
    uint32_t s_end   = k_end;
    if constexpr (HAS_SPLITS) {
        const uint32_t total_k = k_end - k_begin;
        const uint32_t chunk_k = (total_k + n_splits - 1u) / n_splits;
        s_begin = k_begin + split_id * chunk_k;
        s_end   = (s_begin + chunk_k < k_end) ? (s_begin + chunk_k) : k_end;
        if (s_begin > k_end) s_begin = k_end;
    }

    /* Load this warp's Q head into 4 FP32 registers (lane * 4 .. lane * 4 + 3) */
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    if (active_head) {
        const __nv_bfloat16* qp = q + ((uint64_t)tok_idx * Hq + h) * 128u;
        const uint2 qv = reinterpret_cast<const uint2*>(qp)[lane];
        q0 = bf16x2_lo_f32(qv.x);
        q1 = bf16x2_hi_f32(qv.x);
        q2 = bf16x2_lo_f32(qv.y);
        q3 = bf16x2_hi_f32(qv.y);
    }

    const int32_t* pt = IS_SWA ? nullptr
                               : (IS_PREFILL ? page_tables
                                             : (page_tables + (uint64_t)slot * max_pages_per_seq));
    const __nv_bfloat16* swa_k_base = IS_SWA
        ? (k_pool + ((uint64_t)slot * num_kind_layers + layer_idx) * page_tokens_or_window * (Hkv * 128u))
        : nullptr;
    const __nv_bfloat16* swa_v_base = IS_SWA
        ? (v_pool + ((uint64_t)slot * num_kind_layers + layer_idx) * page_tokens_or_window * (Hkv * 128u))
        : nullptr;

    __shared__ uint4 s_k[16][16];
    __shared__ uint4 s_v[16][16];

    float m  = -1.0e30f;
    float l  = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const uint32_t ti_load = tid >> 4;  /* 0..15 key within tile */
    const uint32_t vi_load = tid & 15u; /* 0..15 uint4 (8 BF16s) within D=128 */

    for (uint32_t kb = s_begin; kb < s_end; kb += 16u) {
        const uint32_t tile_len = (s_end - kb < 16u) ? (s_end - kb) : 16u;

        if (ti_load < tile_len) {
            const uint32_t k_pos = kb + ti_load;
            const __nv_bfloat16* kp = nullptr;
            const __nv_bfloat16* vp = nullptr;
            if constexpr (IS_SWA) {
                if constexpr (IS_PREFILL) {
                    if (k_pos >= base_pos) {
                        const uint64_t off = ((uint64_t)(k_pos - base_pos) * Hkv + hkv) * 128u;
                        kp = k_cur + off;
                        vp = v_cur + off;
                    } else {
                        const uint32_t ring = k_pos % page_tokens_or_window;
                        const uint64_t off  = ((uint64_t)ring * Hkv + hkv) * 128u;
                        kp = swa_k_base + off;
                        vp = swa_v_base + off;
                    }
                } else {
                    const uint32_t ring = k_pos % page_tokens_or_window;
                    const uint64_t off  = ((uint64_t)ring * Hkv + hkv) * 128u;
                    kp = swa_k_base + off;
                    vp = swa_v_base + off;
                }
            } else if constexpr (KV_NVFP4) {
                const int32_t  pp  = pt[k_pos / page_tokens_or_window];
                const uint32_t off = k_pos % page_tokens_or_window;
                const uint64_t layer_data_bytes  = (uint64_t)page_tokens_or_window * Hkv * 64ull;
                const uint64_t layer_total_bytes = (uint64_t)page_tokens_or_window * Hkv * 72ull;
                const uint64_t layer_base =
                    ((uint64_t)pp * num_kind_layers + layer_idx) * layer_total_bytes;
                const uint64_t tok_head = (uint64_t)off * Hkv + hkv;
                const uint8_t* kp_layer = k_u8 + layer_base;
                const uint8_t* vp_layer = v_u8 + layer_base;

                const uint32_t k_pk8 = reinterpret_cast<const uint32_t*>(kp_layer + tok_head * 64ull)[vi_load];
                const uint8_t  k_sc  = kp_layer[layer_data_bytes + tok_head * 8ull + (vi_load >> 1)];
                uint32_t kw0, kw1, kw2, kw3;
                e2m1x8_scaled_to_bf16x2x4_sm121(k_pk8, e4m3_to_bf16x2_sm121(k_sc), kw0, kw1, kw2, kw3);
                s_k[ti_load][vi_load] = make_uint4(kw0, kw1, kw2, kw3);

                const uint32_t v_pk8 = reinterpret_cast<const uint32_t*>(vp_layer + tok_head * 64ull)[vi_load];
                const uint8_t  v_sc  = vp_layer[layer_data_bytes + tok_head * 8ull + (vi_load >> 1)];
                uint32_t vw0, vw1, vw2, vw3;
                e2m1x8_scaled_to_bf16x2x4_sm121(v_pk8, e4m3_to_bf16x2_sm121(v_sc), vw0, vw1, vw2, vw3);
                s_v[ti_load][vi_load] = make_uint4(vw0, vw1, vw2, vw3);
            } else {
                const int32_t  pp  = pt[k_pos / page_tokens_or_window];
                const uint32_t off = k_pos % page_tokens_or_window;
                const uint64_t base =
                    (((uint64_t)pp * num_kind_layers + layer_idx) * page_tokens_or_window + off) *
                    (Hkv * 128u) + (uint64_t)hkv * 128u;
                kp = k_pool + base;
                vp = v_pool + base;
            }
            if constexpr (!KV_NVFP4 || IS_SWA) {
                s_k[ti_load][vi_load] = reinterpret_cast<const uint4*>(kp)[vi_load];
                s_v[ti_load][vi_load] = reinterpret_cast<const uint4*>(vp)[vi_load];
            }
        }
        __syncthreads();

        if (active_head) {
            for (uint32_t ti = 0u; ti < tile_len; ++ti) {
                const uint2 kv = reinterpret_cast<const uint2*>(&s_k[ti][0])[lane];
                float dot = fmaf(q0, bf16x2_lo_f32(kv.x),
                            fmaf(q1, bf16x2_hi_f32(kv.x),
                            fmaf(q2, bf16x2_lo_f32(kv.y),
                                 q3 * bf16x2_hi_f32(kv.y))));
                const float score = warp_sum(dot) * kInvSqrt128;
                const float m_new = (l > 0.0f) ? fmaxf(m, score) : score;
                const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
                const float p     = __expf(score - m_new);
                l = fmaf(l, alpha, p);
                m = m_new;

                const uint2 vv = reinterpret_cast<const uint2*>(&s_v[ti][0])[lane];
                o0 = fmaf(o0, alpha, p * bf16x2_lo_f32(vv.x));
                o1 = fmaf(o1, alpha, p * bf16x2_hi_f32(vv.x));
                o2 = fmaf(o2, alpha, p * bf16x2_lo_f32(vv.y));
                o3 = fmaf(o3, alpha, p * bf16x2_hi_f32(vv.y));
            }
        }
        __syncthreads();
    }

    if (!active_head) return;

    if constexpr (HAS_SPLITS) {
        const uint64_t ml_idx = ((uint64_t)tok_idx * Hq + h) * GLIMMER_ATTN_MAX_SPLITS + split_id;
        float* o_dst = split_o + ml_idx * 128u + lane * 4u;
        o_dst[0] = o0;
        o_dst[1] = o1;
        o_dst[2] = o2;
        o_dst[3] = o3;
        if (lane == 0u) {
            split_m[ml_idx] = m;
            split_l[ml_idx] = l;
        }
    } else {
        const float inv_l = (l > 0.0f) ? fast_rcp_f32(l) : 0.0f;
        const uint64_t out_base = ((uint64_t)tok_idx * Hq + h) * 128u;
        const uint2 gv = reinterpret_cast<const uint2*>(g + out_base)[lane];
        const float y0 = round_to_bf16_f32(o0 * inv_l) * glimmer_sigmoid_f32(bf16x2_lo_f32(gv.x));
        const float y1 = round_to_bf16_f32(o1 * inv_l) * glimmer_sigmoid_f32(bf16x2_hi_f32(gv.x));
        const float y2 = round_to_bf16_f32(o2 * inv_l) * glimmer_sigmoid_f32(bf16x2_lo_f32(gv.y));
        const float y3 = round_to_bf16_f32(o3 * inv_l) * glimmer_sigmoid_f32(bf16x2_hi_f32(gv.y));
        reinterpret_cast<uint2*>(out + out_base)[lane] = pack_bf16x4(make_float4(y0, y1, y2, y3));
    }
}

/* Split-KV Combine Kernel for D == 128 (with fused * sigmoid(g) output gate). */
__global__ void __launch_bounds__(128) k_attn_split_combine_d128(
    const float* __restrict__ split_o,
    const float* __restrict__ split_m,
    const float* __restrict__ split_l,
    const __nv_bfloat16* __restrict__ g,
    __nv_bfloat16* __restrict__ out,
    uint32_t n_splits,
    uint32_t B, uint32_t Hq)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t d = threadIdx.x;
    if (b >= B || h >= Hq || d >= 128u) return;

    const uint64_t ml_base = ((uint64_t)b * Hq + h) * GLIMMER_ATTN_MAX_SPLITS;
    float m_max = -1.0e30f;
    bool  any   = false;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        if (split_l[ml_base + s] > 0.0f) {
            const float ms = split_m[ml_base + s];
            m_max = any ? fmaxf(m_max, ms) : ms;
            any = true;
        }
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (uint32_t s = 0u; s < n_splits; ++s) {
        const float ls = split_l[ml_base + s];
        if (ls > 0.0f) {
            const float w = __expf(split_m[ml_base + s] - m_max);
            l_tot = fmaf(ls, w, l_tot);
            o_tot = fmaf(split_o[(ml_base + s) * 128u + d], w, o_tot);
        }
    }

    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    const uint64_t out_idx = ((uint64_t)b * Hq + h) * 128u + d;
    const float o_val = round_to_bf16_f32(o_tot * inv_l);
    const float g_val = glimmer_sigmoid_f32(bf16_to_f32(g[out_idx]));
    out[out_idx] = f32_to_bf16(o_val * g_val);
}

/* ============================================================================
 * 4. Generic Arbitrary-D Attention Kernel (supports any even D for synthetic tests)
 * ============================================================================ */

template <bool IS_SWA, bool IS_PREFILL>
__global__ void __launch_bounds__(128) k_attn_generic(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ k_cur,
    const __nv_bfloat16* __restrict__ v_cur,
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    const int32_t* __restrict__ page_tables,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_positions,
    __nv_bfloat16* __restrict__ out,
    uint32_t sess_prefill,
    uint32_t layer_idx, uint32_t num_kind_layers,
    uint32_t start_pos, uint32_t T_or_B,
    uint32_t max_pages_per_seq, uint32_t page_tokens_or_window,
    uint32_t Hq, uint32_t Hkv, uint32_t D)
{
    const uint32_t h       = blockIdx.x;
    const uint32_t tok_idx = blockIdx.y;
    if (h >= Hq || tok_idx >= T_or_B) return;

    extern __shared__ float s_buf[];
    float* s_q = s_buf;
    float* s_o = s_buf + D;
    __shared__ float s_red[4];

    const uint32_t gqa      = Hq / Hkv;
    const uint32_t hkv      = h / gqa;
    const uint32_t slot     = IS_PREFILL ? sess_prefill : d_slot_ids[tok_idx];
    const uint32_t base_pos = (IS_PREFILL && d_positions != nullptr) ? d_positions[0] : start_pos;
    const uint32_t q_pos    = IS_PREFILL ? (base_pos + tok_idx) : d_positions[tok_idx];

    const uint32_t k_begin = IS_SWA
        ? ((q_pos + 1u > page_tokens_or_window) ? (q_pos + 1u - page_tokens_or_window) : 0u)
        : 0u;
    const uint32_t k_end = q_pos + 1u;

    const __nv_bfloat16* qp = q + ((uint64_t)tok_idx * Hq + h) * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        s_q[d] = bf16_to_f32(qp[d]);
        s_o[d] = 0.0f;
    }
    __syncthreads();

    const float inv_sqrt_d = rsqrtf((float)D);
    const int32_t* pt = IS_SWA ? nullptr
                               : (IS_PREFILL ? page_tables
                                             : (page_tables + (uint64_t)slot * max_pages_per_seq));
    const __nv_bfloat16* swa_k_base = IS_SWA
        ? (k_pool + ((uint64_t)slot * num_kind_layers + layer_idx) * page_tokens_or_window * ((uint64_t)Hkv * D))
        : nullptr;
    const __nv_bfloat16* swa_v_base = IS_SWA
        ? (v_pool + ((uint64_t)slot * num_kind_layers + layer_idx) * page_tokens_or_window * ((uint64_t)Hkv * D))
        : nullptr;

    float m = -1.0e30f;
    float l = 0.0f;

    for (uint32_t k_pos = k_begin; k_pos < k_end; ++k_pos) {
        const __nv_bfloat16* kp = nullptr;
        const __nv_bfloat16* vp = nullptr;
        if constexpr (IS_SWA) {
            if constexpr (IS_PREFILL) {
                if (k_pos >= base_pos) {
                    const uint64_t off = ((uint64_t)(k_pos - base_pos) * Hkv + hkv) * D;
                    kp = k_cur + off;
                    vp = v_cur + off;
                } else {
                    const uint32_t ring = k_pos % page_tokens_or_window;
                    const uint64_t off  = ((uint64_t)ring * Hkv + hkv) * D;
                    kp = swa_k_base + off;
                    vp = swa_v_base + off;
                }
            } else {
                const uint32_t ring = k_pos % page_tokens_or_window;
                const uint64_t off  = ((uint64_t)ring * Hkv + hkv) * D;
                kp = swa_k_base + off;
                vp = swa_v_base + off;
            }
        } else {
            const int32_t  pp  = pt[k_pos / page_tokens_or_window];
            const uint32_t off = k_pos % page_tokens_or_window;
            const uint64_t base =
                (((uint64_t)pp * num_kind_layers + layer_idx) * page_tokens_or_window + off) *
                ((uint64_t)Hkv * D) + (uint64_t)hkv * D;
            kp = k_pool + base;
            vp = v_pool + base;
        }

        float dot = 0.0f;
        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            dot = fmaf(s_q[d], bf16_to_f32(kp[d]), dot);
        }
        const float score = block_sum(dot, s_red) * inv_sqrt_d;
        const float m_new = (l > 0.0f) ? fmaxf(m, score) : score;
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p     = __expf(score - m_new);
        l = fmaf(l, alpha, p);
        m = m_new;

        for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
            s_o[d] = fmaf(s_o[d], alpha, p * bf16_to_f32(vp[d]));
        }
        __syncthreads();
    }

    const float inv_l = (l > 0.0f) ? fast_rcp_f32(l) : 0.0f;
    const uint64_t out_base = ((uint64_t)tok_idx * Hq + h) * D;
    for (uint32_t d = threadIdx.x; d < D; d += blockDim.x) {
        const float o_val = round_to_bf16_f32(s_o[d] * inv_l);
        const float g_val = glimmer_sigmoid_f32(bf16_to_f32(g[out_base + d]));
        out[out_base + d] = f32_to_bf16(o_val * g_val);
    }
}

/* ============================================================================
 * 5. Device-Parameterized Verify Graph Helpers & Fused SWA KV Commit
 * ============================================================================ */

__global__ void __launch_bounds__(32) k_fill_verify_positions(
    const uint32_t* __restrict__ d_pos0,
    uint32_t* __restrict__ d_pos_out,
    uint32_t W)
{
    const uint32_t t = threadIdx.x;
    if (t < W) {
        d_pos_out[t] = d_pos0[0] + t;
    }
}

__global__ void __launch_bounds__(128) k_swa_kv_commit_all_layers(
    const __nv_bfloat16* __restrict__ d_defer_k,
    const __nv_bfloat16* __restrict__ d_defer_v,
    __nv_bfloat16* __restrict__ swa_k_pool,
    __nv_bfloat16* __restrict__ swa_v_pool,
    uint32_t sess, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t row_offset, uint32_t n_emit,
    uint32_t defer_layer_stride,
    uint32_t window, uint32_t kv_dim)
{
    const uint32_t t  = blockIdx.x;
    const uint32_t sl = blockIdx.y;
    if (t >= n_emit || sl >= num_swa_layers) return;

    const uint32_t ring = (start_pos + t) % window;
    const uint64_t dst_off =
        (((uint64_t)sess * num_swa_layers + sl) * window + ring) * kv_dim;
    const uint64_t src_off =
        (uint64_t)sl * defer_layer_stride + (uint64_t)(row_offset + t) * kv_dim;
    copy_bf16_vec(d_defer_k + src_off, swa_k_pool + dst_off, kv_dim);
    copy_bf16_vec(d_defer_v + src_off, swa_v_pool + dst_off, kv_dim);
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_split_qkvg_qknorm_rope(
    const __nv_bfloat16* qkvg,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_out,
    __nv_bfloat16* v_out,
    __nv_bfloat16* g_out,
    const uint32_t* d_positions,
    uint32_t start_pos,
    const double* inv_freq_f64,
    uint32_t T, uint32_t Hq, uint32_t Hkv, uint32_t D,
    float rms_eps, float qk_scale_factor,
    cudaStream_t stream)
{
    if (T == 0u || D == 0u) return;
    const dim3 grid(Hq + Hkv, T);
    const size_t smem = (size_t)D * sizeof(float);
    k_split_qkvg_qknorm_rope<<<grid, 128u, smem, stream>>>(
        qkvg, q_out, k_out, v_out, g_out,
        d_positions, start_pos, inv_freq_f64,
        T, Hq, Hkv, D, rms_eps, qk_scale_factor);
}

void launch_full_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_pool,
    __nv_bfloat16* v_pool,
    const int32_t* page_table,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u || num_full_layers == 0u) return;
    k_full_kv_write_prefill<<<T, 128u, 0, stream>>>(
        k_in, v_in, k_pool, v_pool, page_table,
        full_layer_idx, num_full_layers, start_pos, T, page_tokens, Hkv * D);
}

void launch_full_kv_write_decode(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* k_pool,
    __nv_bfloat16* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u || num_full_layers == 0u) return;
    k_full_kv_write_decode<<<B, 128u, 0, stream>>>(
        k_in, v_in, k_pool, v_pool, page_tables, d_slot_ids, d_positions,
        full_layer_idx, num_full_layers, B, max_pages_per_seq, page_tokens, Hkv * D);
}

void launch_full_kv_write_prefill_nvfp4(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* k_pool,
    uint8_t* v_pool,
    const int32_t* page_table,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u || num_full_layers == 0u || D != 128u) return;
    k_full_kv_write_prefill_nvfp4_d128<<<T, 128u, 0, stream>>>(
        k_in, v_in, k_pool, v_pool, page_table,
        full_layer_idx, num_full_layers, start_pos, T, page_tokens, Hkv);
}

void launch_full_kv_write_decode_nvfp4(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    uint8_t* k_pool,
    uint8_t* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u || num_full_layers == 0u || D != 128u) return;
    k_full_kv_write_decode_nvfp4_d128<<<B, 128u, 0, stream>>>(
        k_in, v_in, k_pool, v_pool, page_tables, d_slot_ids, d_positions,
        full_layer_idx, num_full_layers, B, max_pages_per_seq, page_tokens, Hkv);
}

void launch_swa_kv_write_prefill(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* swa_k_pool,
    __nv_bfloat16* swa_v_pool,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t window, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u || num_swa_layers == 0u || window == 0u) return;
    const uint32_t t_begin = (T > window) ? (T - window) : 0u;
    const uint32_t t_cnt   = T - t_begin;
    k_swa_kv_write_prefill<<<t_cnt, 128u, 0, stream>>>(
        k_in, v_in, swa_k_pool, swa_v_pool,
        sess, swa_layer_idx, num_swa_layers,
        start_pos, t_begin, t_cnt, window, Hkv * D);
}

void launch_swa_kv_write_decode(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    __nv_bfloat16* swa_k_pool,
    __nv_bfloat16* swa_v_pool,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t B, uint32_t window, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u || num_swa_layers == 0u || window == 0u) return;
    k_swa_kv_write_decode<<<B, 128u, 0, stream>>>(
        k_in, v_in, swa_k_pool, swa_v_pool,
        d_slot_ids, d_positions, swa_layer_idx, num_swa_layers, B, window, Hkv * D);
}

void launch_attn_prefill_full(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_pool,
    const __nv_bfloat16* v_pool,
    const int32_t* page_table,
    __nv_bfloat16* out,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (D == 128u && T >= 16u && glimmer_fa2_prefill_enabled()) {
        const dim3 grid(Hq, (T + 63u) / 64u, 1u);
        k_attn_prefill_fa2_hmma_d128<false, false><<<grid, 128u, 0, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool, page_table, out,
            0u, full_layer_idx, num_full_layers,
            start_pos, T, page_tokens, Hq, Hkv);
    } else if (D == 128u) {
        const uint32_t gqa         = Hq / Hkv;
        const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
        const dim3 grid(Hkv * ctas_per_kv, T, 1u);
        k_attn_d128_tiled<false, true, false><<<grid, 256u, 0, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool,
            page_table, nullptr, nullptr, out,
            nullptr, nullptr, nullptr, 1u,
            0u, full_layer_idx, num_full_layers,
            start_pos, T, 0u, page_tokens, Hq, Hkv);
    } else {
        const dim3 grid(Hq, T);
        const size_t smem = (size_t)2u * D * sizeof(float);
        k_attn_generic<false, true><<<grid, 128u, smem, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool,
            page_table, nullptr, nullptr, out,
            0u, full_layer_idx, num_full_layers,
            start_pos, T, 0u, page_tokens, Hq, Hkv, D);
    }
}

void launch_attn_prefill_full_nvfp4(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const int32_t* page_table,
    __nv_bfloat16* out,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u || D != 128u) return;
    if (T >= 16u && glimmer_fa2_prefill_enabled()) {
        const dim3 grid(Hq, (T + 63u) / 64u, 1u);
        k_attn_prefill_fa2_hmma_d128<false, true><<<grid, 128u, 0, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool, page_table, out,
            0u, full_layer_idx, num_full_layers,
            start_pos, T, page_tokens, Hq, Hkv);
        return;
    }
    const uint32_t gqa         = Hq / Hkv;
    const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
    const dim3 grid(Hkv * ctas_per_kv, T, 1u);
    k_attn_d128_tiled<false, true, false, true><<<grid, 256u, 0, stream>>>(
        q, g, nullptr, nullptr, k_pool, v_pool,
        page_table, nullptr, nullptr, out,
        nullptr, nullptr, nullptr, 1u,
        0u, full_layer_idx, num_full_layers,
        start_pos, T, 0u, page_tokens, Hq, Hkv);
}

void launch_attn_prefill_swa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    const __nv_bfloat16* swa_k_pool,
    const __nv_bfloat16* swa_v_pool,
    __nv_bfloat16* out,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t T,
    uint32_t window, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (D == 128u && T >= 16u && window > 0u && glimmer_fa2_prefill_enabled()) {
        const dim3 grid(Hq, (T + 63u) / 64u, 1u);
        k_attn_prefill_fa2_hmma_d128<true, false><<<grid, 128u, 0, stream>>>(
            q, g, k_cur, v_cur, swa_k_pool, swa_v_pool, nullptr, out,
            sess, swa_layer_idx, num_swa_layers,
            start_pos, T, window, Hq, Hkv);
    } else if (D == 128u) {
        const uint32_t gqa         = Hq / Hkv;
        const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
        const dim3 grid(Hkv * ctas_per_kv, T, 1u);
        k_attn_d128_tiled<true, true, false><<<grid, 256u, 0, stream>>>(
            q, g, k_cur, v_cur, swa_k_pool, swa_v_pool,
            nullptr, nullptr, nullptr, out,
            nullptr, nullptr, nullptr, 1u,
            sess, swa_layer_idx, num_swa_layers,
            start_pos, T, 0u, window, Hq, Hkv);
    } else {
        const dim3 grid(Hq, T);
        const size_t smem = (size_t)2u * D * sizeof(float);
        k_attn_generic<true, true><<<grid, 128u, smem, stream>>>(
            q, g, k_cur, v_cur, swa_k_pool, swa_v_pool,
            nullptr, nullptr, nullptr, out,
            sess, swa_layer_idx, num_swa_layers,
            start_pos, T, 0u, window, Hq, Hkv, D);
    }
}

void launch_attn_decode_full(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_pool,
    const __nv_bfloat16* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    __nv_bfloat16* out,
    float* split_o,
    float* split_m,
    float* split_l,
    uint32_t n_splits,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u) return;
    if (D == 128u) {
        const uint32_t gqa         = Hq / Hkv;
        const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
        const uint32_t eff_splits  = (split_o && split_m && split_l && n_splits > 1u)
            ? (n_splits <= GLIMMER_ATTN_MAX_SPLITS ? n_splits : GLIMMER_ATTN_MAX_SPLITS)
            : 1u;
        if (eff_splits > 1u) {
            const dim3 grid(Hkv * ctas_per_kv, eff_splits, B);
            k_attn_d128_tiled<false, false, true><<<grid, 256u, 0, stream>>>(
                q, g, nullptr, nullptr, k_pool, v_pool,
                page_tables, d_slot_ids, d_positions, out,
                split_o, split_m, split_l, eff_splits,
                0u, full_layer_idx, num_full_layers,
                0u, B, max_pages_per_seq, page_tokens, Hq, Hkv);
            k_attn_split_combine_d128<<<dim3(Hq, B), 128u, 0, stream>>>(
                split_o, split_m, split_l, g, out, eff_splits, B, Hq);
        } else {
            const dim3 grid(Hkv * ctas_per_kv, 1u, B);
            k_attn_d128_tiled<false, false, false><<<grid, 256u, 0, stream>>>(
                q, g, nullptr, nullptr, k_pool, v_pool,
                page_tables, d_slot_ids, d_positions, out,
                nullptr, nullptr, nullptr, 1u,
                0u, full_layer_idx, num_full_layers,
                0u, B, max_pages_per_seq, page_tokens, Hq, Hkv);
        }
    } else {
        const dim3 grid(Hq, B);
        const size_t smem = (size_t)2u * D * sizeof(float);
        k_attn_generic<false, false><<<grid, 128u, smem, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool,
            page_tables, d_slot_ids, d_positions, out,
            0u, full_layer_idx, num_full_layers,
            0u, B, max_pages_per_seq, page_tokens, Hq, Hkv, D);
    }
}

void launch_attn_decode_full_nvfp4(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const uint8_t* k_pool,
    const uint8_t* v_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    __nv_bfloat16* out,
    float* split_o,
    float* split_m,
    float* split_l,
    uint32_t n_splits,
    uint32_t full_layer_idx, uint32_t num_full_layers,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u || D != 128u) return;
    const uint32_t gqa         = Hq / Hkv;
    const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
    const uint32_t eff_splits  = (split_o && split_m && split_l && n_splits > 1u)
        ? (n_splits <= GLIMMER_ATTN_MAX_SPLITS ? n_splits : GLIMMER_ATTN_MAX_SPLITS)
        : 1u;
    if (eff_splits > 1u) {
        const dim3 grid(Hkv * ctas_per_kv, eff_splits, B);
        k_attn_d128_tiled<false, false, true, true><<<grid, 256u, 0, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool,
            page_tables, d_slot_ids, d_positions, out,
            split_o, split_m, split_l, eff_splits,
            0u, full_layer_idx, num_full_layers,
            0u, B, max_pages_per_seq, page_tokens, Hq, Hkv);
        k_attn_split_combine_d128<<<dim3(Hq, B), 128u, 0, stream>>>(
            split_o, split_m, split_l, g, out, eff_splits, B, Hq);
    } else {
        const dim3 grid(Hkv * ctas_per_kv, 1u, B);
        k_attn_d128_tiled<false, false, false, true><<<grid, 256u, 0, stream>>>(
            q, g, nullptr, nullptr, k_pool, v_pool,
            page_tables, d_slot_ids, d_positions, out,
            nullptr, nullptr, nullptr, 1u,
            0u, full_layer_idx, num_full_layers,
            0u, B, max_pages_per_seq, page_tokens, Hq, Hkv);
    }
}

void launch_attn_decode_swa(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* swa_k_pool,
    const __nv_bfloat16* swa_v_pool,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    __nv_bfloat16* out,
    float* split_o,
    float* split_m,
    float* split_l,
    uint32_t n_splits,
    uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t B, uint32_t window, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (B == 0u) return;
    if (D == 128u) {
        const uint32_t gqa         = Hq / Hkv;
        const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
        const uint32_t eff_splits  = (split_o && split_m && split_l && n_splits > 1u)
            ? (n_splits <= GLIMMER_ATTN_MAX_SPLITS ? n_splits : GLIMMER_ATTN_MAX_SPLITS)
            : 1u;
        if (eff_splits > 1u) {
            const dim3 grid(Hkv * ctas_per_kv, eff_splits, B);
            k_attn_d128_tiled<true, false, true><<<grid, 256u, 0, stream>>>(
                q, g, nullptr, nullptr, swa_k_pool, swa_v_pool,
                nullptr, d_slot_ids, d_positions, out,
                split_o, split_m, split_l, eff_splits,
                0u, swa_layer_idx, num_swa_layers,
                0u, B, 0u, window, Hq, Hkv);
            k_attn_split_combine_d128<<<dim3(Hq, B), 128u, 0, stream>>>(
                split_o, split_m, split_l, g, out, eff_splits, B, Hq);
        } else {
            const dim3 grid(Hkv * ctas_per_kv, 1u, B);
            k_attn_d128_tiled<true, false, false><<<grid, 256u, 0, stream>>>(
                q, g, nullptr, nullptr, swa_k_pool, swa_v_pool,
                nullptr, d_slot_ids, d_positions, out,
                nullptr, nullptr, nullptr, 1u,
                0u, swa_layer_idx, num_swa_layers,
                0u, B, 0u, window, Hq, Hkv);
        }
    } else {
        const dim3 grid(Hq, B);
        const size_t smem = (size_t)2u * D * sizeof(float);
        k_attn_generic<true, false><<<grid, 128u, smem, stream>>>(
            q, g, nullptr, nullptr, swa_k_pool, swa_v_pool,
            nullptr, d_slot_ids, d_positions, out,
            0u, swa_layer_idx, num_swa_layers,
            0u, B, 0u, window, Hq, Hkv, D);
    }
}

void launch_fill_verify_positions(
    const uint32_t* d_pos0,
    uint32_t* d_pos_out,
    uint32_t W,
    cudaStream_t stream)
{
    if (W == 0u || !d_pos0 || !d_pos_out) return;
    k_fill_verify_positions<<<1u, 32u, 0, stream>>>(d_pos0, d_pos_out, W);
}

void launch_attn_verify_swa_device(
    const __nv_bfloat16* q,
    const __nv_bfloat16* g,
    const __nv_bfloat16* k_cur,
    const __nv_bfloat16* v_cur,
    const __nv_bfloat16* swa_k_pool,
    const __nv_bfloat16* swa_v_pool,
    const uint32_t* d_pos0,
    __nv_bfloat16* out,
    float* split_o,
    float* split_m,
    float* split_l,
    uint32_t n_splits,
    uint32_t sess, uint32_t swa_layer_idx, uint32_t num_swa_layers,
    uint32_t W, uint32_t window, uint32_t Hq, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (W == 0u) return;
    if (D == 128u) {
        const uint32_t gqa         = Hq / Hkv;
        const uint32_t ctas_per_kv = (gqa + 7u) >> 3;
        const uint32_t eff_splits  = (split_o && split_m && split_l && n_splits > 1u)
            ? (n_splits <= GLIMMER_ATTN_MAX_SPLITS ? n_splits : GLIMMER_ATTN_MAX_SPLITS)
            : 1u;
        if (eff_splits > 1u) {
            const dim3 grid(Hkv * ctas_per_kv, eff_splits, W);
            k_attn_d128_tiled<true, true, true><<<grid, 256u, 0, stream>>>(
                q, g, k_cur, v_cur, swa_k_pool, swa_v_pool,
                nullptr, nullptr, d_pos0, out,
                split_o, split_m, split_l, eff_splits,
                sess, swa_layer_idx, num_swa_layers,
                0u, W, 0u, window, Hq, Hkv);
            k_attn_split_combine_d128<<<dim3(Hq, W), 128u, 0, stream>>>(
                split_o, split_m, split_l, g, out, eff_splits, W, Hq);
        } else {
            const dim3 grid(Hkv * ctas_per_kv, W, 1u);
            k_attn_d128_tiled<true, true, false><<<grid, 256u, 0, stream>>>(
                q, g, k_cur, v_cur, swa_k_pool, swa_v_pool,
                nullptr, nullptr, d_pos0, out,
                nullptr, nullptr, nullptr, 1u,
                sess, swa_layer_idx, num_swa_layers,
                0u, W, 0u, window, Hq, Hkv);
        }
    } else {
        const dim3 grid(Hq, W);
        const size_t smem = (size_t)2u * D * sizeof(float);
        k_attn_generic<true, true><<<grid, 128u, smem, stream>>>(
            q, g, k_cur, v_cur, swa_k_pool, swa_v_pool,
            nullptr, nullptr, d_pos0, out,
            sess, swa_layer_idx, num_swa_layers,
            0u, W, 0u, window, Hq, Hkv, D);
    }
}

void launch_swa_kv_commit_all_layers(
    const __nv_bfloat16* d_defer_k,
    const __nv_bfloat16* d_defer_v,
    __nv_bfloat16* swa_k_pool,
    __nv_bfloat16* swa_v_pool,
    uint32_t sess, uint32_t num_swa_layers,
    uint32_t start_pos, uint32_t row_offset, uint32_t n_emit,
    uint32_t defer_layer_stride,
    uint32_t window, uint32_t Hkv, uint32_t D,
    cudaStream_t stream)
{
    if (n_emit == 0u || num_swa_layers == 0u || window == 0u) return;
    const dim3 grid(n_emit, num_swa_layers);
    k_swa_kv_commit_all_layers<<<grid, 128u, 0, stream>>>(
        d_defer_k, d_defer_v, swa_k_pool, swa_v_pool,
        sess, num_swa_layers, start_pos, row_offset, n_emit,
        defer_layer_stride, window, Hkv * D);
}

} /* namespace glimmer */
} /* namespace sparkles */
